import json

import numpy as np
import torch

from droneaudio.model import DroneNet, count_params


def test_forward_shape_and_size():
    m = DroneNet().eval()
    assert m(torch.zeros(5, 1, 64, 97)).shape == (5,)
    assert count_params(m) < 200_000


def test_normalisation_stored_in_state_dict(tmp_path):
    m = DroneNet(mean=-7.0, std=3.0)
    torch.save(m.state_dict(), tmp_path / "best.pt")
    m2 = DroneNet()
    m2.load_state_dict(torch.load(tmp_path / "best.pt"))
    assert float(m2.mean) == -7.0 and float(m2.std) == 3.0


def test_onnx_export_matches_torch(tmp_path):
    ort = __import__("pytest").importorskip("onnxruntime")
    from droneaudio.export import export

    torch.manual_seed(0)
    m = DroneNet(mean=-6.0, std=4.0).eval()
    torch.save(m.state_dict(), tmp_path / "best.pt")
    (tmp_path / "config.json").write_text(json.dumps({"width": 24, "threshold": 0.5}))
    onnx = export(tmp_path, tmp_path / "m.onnx")
    x = np.random.default_rng(0).standard_normal((2, 1, 64, 97)).astype(np.float32) * 3 - 6
    got = ort.InferenceSession(str(onnx)).run(None, {"logmel": x})[0]
    want = torch.sigmoid(m(torch.from_numpy(x))).detach().numpy()
    np.testing.assert_allclose(got, want, atol=1e-5)
