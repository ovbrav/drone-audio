"""Train DroneNet on the cached windows.

    python scripts/train.py --epochs 30 --out models/v2
Picks the epoch with the best validation score (mean of balanced accuracy and
recall on drones mixed into other sounds at 0 dB), then sets the alarm
threshold on validation so that at most --max-far of non-drone windows alarm.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from droneaudio.dataset import AugmentedWindows, features, load_cache
from droneaudio.features import mix_at_snr
from droneaudio.model import DroneNet, count_params


def seed_worker(_):
    """Each DataLoader worker gets its own random stream (module-level so macOS spawn can pickle it)."""
    torch.set_num_threads(1)
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(torch.initial_seed() % 2**32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--out", default="models/v2")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--width", type=int, default=24)
    ap.add_argument("--max-far", type=float, default=0.02, help="target false-alarm rate on validation negatives")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: use only this many training windows")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--split-col", default="split", help="split (interval-disjoint) or split_temporal")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    W, meta = load_cache(a.cache)
    split = meta[a.split_col].fillna(meta.split) if a.split_col in meta else meta.split   # ESC-50 rows use official folds
    tr = np.flatnonzero(split == "train")
    va = np.flatnonzero(split == "val")
    if a.limit:
        rng = np.random.default_rng(a.seed)
        tr, va = rng.permutation(tr)[:a.limit], rng.permutation(va)[:a.limit // 2]
    ytr, yva = meta.label.values[tr], meta.label.values[va]
    print(f"train {len(tr)} windows ({ytr.sum()} drone), val {len(va)} ({yva.sum()} drone), device {a.device}")

    # Mean/std of log-mel from un-augmented training audio; stored inside the model.
    sample = features(W[np.random.default_rng(0).choice(tr, min(2000, len(tr)), replace=False)])
    model = DroneNet(a.width, float(sample.mean()), float(sample.std())).to(a.device)
    print(f"DroneNet width {a.width}: {count_params(model):,} parameters")

    # Balance classes by sampling, not by loss weights.
    w = np.where(ytr == 1, 0.5 / max(ytr.sum(), 1), 0.5 / max((ytr == 0).sum(), 1))
    sampler = torch.utils.data.WeightedRandomSampler(w, num_samples=len(tr), replacement=True)
    ds = AugmentedWindows(W[tr], ytr, seed=a.seed)




    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, sampler=sampler, num_workers=a.workers,
                                     worker_init_fn=seed_worker, persistent_workers=a.workers > 0)
    Xva = torch.from_numpy(features(W[va]))
    # Clean validation saturates fast, so model selection also uses a *noisy* copy: validation drone
    # windows buried under validation-only negatives at 0 dB. Fixed seed, so every epoch sees the same set.
    _rng = np.random.default_rng(1234)
    _vneg = va[yva == 0]
    Xva_noisy = torch.from_numpy(features(np.stack(
        [mix_at_snr(W[i], W[_rng.choice(_vneg)], 0.0) for i in va[yva == 1]]))) if yva.sum() else None

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(dl))
    lossf = torch.nn.BCEWithLogitsLoss()


    @torch.no_grad()
    def predict(X):
        model.eval()
        return np.concatenate([torch.sigmoid(model(X[i:i + 1024].to(a.device))).cpu().numpy()
                               for i in range(0, len(X), 1024)])


    best, history = -1.0, []
    for ep in range(1, a.epochs + 1):
        model.train()
        t0, tot = time.time(), 0.0
        for x, y in dl:
            x, y = x.to(a.device), y.to(a.device)
            loss = lossf(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(y)
        p = predict(Xva)
        bacc = balanced_accuracy_score(yva, p > 0.5)
        auc = roc_auc_score(yva, p) if 0 < yva.sum() < len(yva) else float("nan")
        noisy = float((predict(Xva_noisy) > 0.5).mean()) if Xva_noisy is not None else 0.0
        score = (bacc + noisy) / 2
        history.append({"epoch": ep, "loss": tot / len(tr), "val_bacc": bacc, "val_auc": auc,
                        "val_recall_0db": noisy, "score": score, "sec": time.time() - t0})
        print(f"epoch {ep:2d} loss {tot / len(tr):.4f} val bacc {bacc:.4f} auc {auc:.4f} "
              f"recall@0dB {noisy:.3f} ({time.time() - t0:.0f}s)", flush=True)
        if score > best:
            best = score
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out / "best.pt")

    model.load_state_dict(torch.load(out / "best.pt", map_location=a.device))
    p = predict(Xva)
    neg = np.sort(p[yva == 0])
    thr = float(max(0.5, neg[int(np.ceil((1 - a.max_far) * len(neg))) - 1])) if len(neg) else 0.5
    cfg = {"width": a.width, "features": "rms-normalised log-mel (v2)", "threshold": thr, "max_far_target": a.max_far, "best_val_score": best,
           "val_recall_at_threshold": float((p[yva == 1] >= thr).mean()) if yva.sum() else None,
           "val_far_at_threshold": float((p[yva == 0] >= thr).mean()), "history": history, "args": vars(a)}
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"saved {out}/best.pt  threshold {thr:.3f}")


if __name__ == "__main__":
    main()
