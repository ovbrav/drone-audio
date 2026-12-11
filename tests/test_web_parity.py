"""The browser computes log-mel in JavaScript; it must match the Python features."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from droneaudio import features as F
from droneaudio.synth import fake_drone

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_logmel_matches_python(tmp_path):
    import base64

    mel = F.mel_matrix().astype("<f4")
    (tmp_path / "mel.json").write_text(json.dumps({"n_mels": F.N_MELS, "data_b64": base64.b64encode(mel.tobytes()).decode()}))
    x = fake_drone(np.random.default_rng(3))
    x.astype("<f4").tofile(tmp_path / "in.f32")
    subprocess.run(["node", str(ROOT / "web" / "node_harness.js"), str(tmp_path / "mel.json"),
                    str(tmp_path / "in.f32"), str(tmp_path / "out.f32")], check=True)
    js = np.fromfile(tmp_path / "out.f32", dtype="<f4").reshape(F.N_MELS, F.N_FRAMES)
    np.testing.assert_allclose(js, F.logmel(x), atol=2e-3)
