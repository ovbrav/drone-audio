import numpy as np
import pytest

from droneaudio import features as F
from droneaudio.synth import fake_drone


def test_shape_and_librosa_match():
    librosa = pytest.importorskip("librosa")
    x = np.random.default_rng(0).standard_normal(F.WIN).astype(np.float32) * 0.1
    ours = F.logmel(x)
    assert ours.shape == (F.N_MELS, F.N_FRAMES) == (64, 97)
    ref = librosa.feature.melspectrogram(y=F.normalise_loudness(x), sr=F.SR, n_fft=F.N_FFT, hop_length=F.HOP, center=False,
                                         n_mels=F.N_MELS, fmin=F.FMIN, fmax=F.FMAX, power=2.0)
    np.testing.assert_allclose(ours, np.log(ref + F.EPS), atol=1e-4)


def test_batch_matches_single():
    rng = np.random.default_rng(1)
    xs = np.stack([fake_drone(rng) for _ in range(3)])
    np.testing.assert_allclose(F.logmel(xs)[1], F.logmel(xs[1]), atol=1e-5)


def test_wrong_length_rejected():
    with pytest.raises(ValueError):
        F.logmel(np.zeros(100))


@pytest.mark.parametrize("snr", [-10, 0, 10])
def test_mix_at_snr_hits_target(snr):
    rng = np.random.default_rng(2)
    s = fake_drone(rng) * 0.3
    n = rng.standard_normal(F.WIN).astype(np.float32) * 0.05
    mixed = F.mix_at_snr(s, n, snr)
    assert np.max(np.abs(mixed)) <= 1.0
    # recover the noise part: before any peak normalisation, mixed - s is the scaled noise
    if np.max(np.abs(s + (mixed - s))) < 0.9:
        got = F.rms_db(s) - F.rms_db(mixed - s)
        assert abs(got - snr) < 0.1


def test_windows_pad_and_hop():
    w = F.windows(np.ones(int(2.5 * F.SR), dtype=np.float32))
    assert w.shape == (4, F.WIN)                       # starts at 0, .5, 1, 1.5 s
    assert F.windows(np.ones(100, dtype=np.float32)).shape == (1, F.WIN)


@pytest.mark.parametrize("gain_db", [-30, -10, 10])
def test_features_ignore_overall_loudness(gain_db):
    x = fake_drone(np.random.default_rng(4)) * 0.1
    louder = np.clip(x * 10 ** (gain_db / 20), -1, 1)
    np.testing.assert_allclose(F.logmel(louder), F.logmel(x), atol=1e-3)


def test_silence_is_not_blown_up():
    quiet = np.full(F.WIN, 1e-6, dtype=np.float32)
    assert F.rms_db(F.normalise_loudness(quiet)) < F.TARGET_DB - 10
