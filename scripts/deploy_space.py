"""Publish the in-browser demo (web/) as a free static Hugging Face Space.

    python scripts/build_web.py          # export the model, fetch the runtime
    hf auth login                        # once, with a token that has "write" access
    python scripts/deploy_space.py       # creates/updates ovbrav/drone-audio (private)

The model runs in the visitor's browser with ONNX Runtime Web (WebAssembly),
so the Space is plain static files: no server, and free to host.
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"

# Cross-origin isolation lets ONNX Runtime use several CPU threads (SharedArrayBuffer).
SPACE_README = """---
title: Acoustic Drone Detector
emoji: 🎧
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Hears drones in audio, runs in your browser
custom_headers:
  cross-origin-embedder-policy: require-corp
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

Live demo for [{repo}](https://github.com/{repo}). Use your microphone, upload a recording, or
play an example clip: a small CNN listens for drone rotors one second at a time. It runs entirely
in your browser with ONNX Runtime Web, so no audio leaves your device.

Training data: ITU ARIS Lab. Acoustic Drone Dataset (CC BY 4.0) and ESC-50 (CC BY-NC 3.0).
Example clips: ITU ARIS (CC BY 4.0) and ESC-10 (CC BY).
"""

SKIP = {"node_harness.js"}
REQUIRED = [
    "index.html",
    "app.js",
    "dsp.js",
    "style.css",
    "config.js",
    "mel.json",
    "model/droneaudio.onnx",
    "vendor/ort/ort.wasm.min.js",
    "examples/scene.wav",
]


def stage(dest: Path, github_repo: str, web: Path = WEB) -> list[str]:
    for rel in REQUIRED:
        if not (web / rel).exists():
            raise SystemExit(f"missing web/{rel}: run `python scripts/build_web.py` first")
    files = []
    for src in sorted(web.rglob("*")):
        rel = src.relative_to(web)
        if src.is_dir() or rel.parts[0] in SKIP or src.name.startswith("."):
            continue
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest / rel)
        files.append(str(rel))
    (dest / "README.md").write_text(SPACE_README.format(repo=github_repo), encoding="utf-8")
    return files


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--space", default="ovbrav/drone-audio")
    ap.add_argument("--github", default="ovbrav/drone-audio")
    ap.add_argument("--public", action="store_true", help="make the Space public (default: private)")
    args = ap.parse_args(argv)

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(args.space, repo_type="space", space_sdk="static", private=not args.public, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        files = stage(Path(tmp), args.github)
        api.upload_folder(
            folder_path=tmp,
            repo_id=args.space,
            repo_type="space",
            commit_message="Update demo",
        )
    print(f"uploaded {len(files) + 1} files -> https://huggingface.co/spaces/{args.space}")


if __name__ == "__main__":
    main()
