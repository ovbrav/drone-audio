"""Build the in-browser demo in web/ (static files, free to host as a Hugging Face Space).

    python scripts/build_web.py --run models/v1

1. Exports the model to ONNX (web/model/droneaudio.onnx).
2. Writes the mel filterbank (web/mel.json) so the browser computes the exact same features.
3. Downloads a pinned ONNX Runtime Web from npm into web/vendor/ort/.
4. Writes web/config.js (threshold, headline numbers, example clips, credits).

Serve locally with `python -m http.server -d web 8000`.
"""
import argparse
import base64
import io
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
sys.path.insert(0, str(ROOT))
from droneaudio.export import export
from droneaudio.features import N_MELS, mel_matrix

ORT_VERSION = "1.31.1"
ORT_FILES = {"ort.wasm.min.js", "ort-wasm-simd-threaded.wasm", "ort-wasm-simd-threaded.mjs"}

EXAMPLES = [
    {"title": "🚁 Drone flight", "file": "examples/drone_flight.wav"},
    {"title": "Helicopter", "file": "examples/helicopter.wav"},
    {"title": "Chainsaw", "file": "examples/chainsaw.wav"},
    {"title": "Mixed scene (30 s)", "file": "examples/scene.wav"},
]


def write_mel():
    m = mel_matrix().astype("<f4")
    (WEB / "mel.json").write_text(json.dumps({"n_mels": N_MELS, "data_b64": base64.b64encode(m.tobytes()).decode()}))


def fetch_ort():
    dest = WEB / "vendor" / "ort"
    marker = dest / f".version-{ORT_VERSION}"
    if marker.exists():
        return
    meta = json.load(urllib.request.urlopen(f"https://registry.npmjs.org/onnxruntime-web/{ORT_VERSION}"))
    data = urllib.request.urlopen(meta["dist"]["tarball"]).read()
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for member in tar.getmembers():
            name = Path(member.name).name
            if member.name.startswith("package/dist/") and name in ORT_FILES:
                (dest / name).write_bytes(tar.extractfile(member).read())
    marker.write_text("")


def write_config(run: Path, results: Path):
    cfg = json.loads((run / "config.json").read_text())
    headline = None
    if (results / "metrics.json").exists():
        m = json.loads((results / "metrics.json").read_text())
        headline = {"recall": m["window"]["recall"], "far_esc50": m["window"]["false_alarm_rate_esc50"],
                    "far_site": m["window"]["false_alarm_rate_itu_background"]}
    credits_file = WEB / "examples" / "CREDITS.txt"
    credits = ("Model trained on the <a href='https://doi.org/10.5281/zenodo.22682338'>ITU ARIS Lab. Acoustic Drone "
               "Dataset</a> (Muhacıroğlu &amp; Akgül 2026, CC BY 4.0) and <a href='https://github.com/karolpiczak/ESC-50'>"
               "ESC-50</a> (Piczak 2015, CC BY-NC). Example clips: "
               + (credits_file.read_text().strip() if credits_file.exists() else "none"))
    js = {"threshold": cfg["threshold"], "headline": headline, "examples": EXAMPLES, "credits": credits}
    (WEB / "config.js").write_text("window.DRONE_CONFIG = " + json.dumps(js, indent=2, ensure_ascii=False) + ";\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="models/v1")
    ap.add_argument("--results", default=None, help="defaults to results/<run name>")
    a = ap.parse_args(argv)
    run = ROOT / a.run
    print("onnx ->", export(run, WEB / "model" / "droneaudio.onnx"))
    write_mel()
    fetch_ort()
    write_config(run, ROOT / (a.results or f"results/{run.name}"))
    print("built web/")


if __name__ == "__main__":
    main()
