"""Log-mel features, written in plain numpy so the browser demo can match them exactly.

Every model input is one second of mono audio at 16 kHz. The browser port in
web/app.js uses the same constants and the same mel matrix (exported to
web/mel.json), and tests/test_web_parity.py checks that the two agree.
"""
from __future__ import annotations

import functools

import numpy as np

SR = 16_000          # sample rate the model sees
WIN = SR             # one-second windows
N_FFT = 512          # 32 ms frames
HOP = 160            # 10 ms hop
N_MELS = 64
FMIN, FMAX = 50.0, 8_000.0
N_FRAMES = 1 + (WIN - N_FFT) // HOP   # 97
EPS = 1e-6
# Every window is scaled to the same loudness before features are taken, so the
# model cannot use "loud = drone" as a shortcut. (v1 had no such step and a quiet
# field turned up by 20 dB set it off 77% of the time.) Gain is capped so digital
# silence is not blown up into noise.
TARGET_DB = -20.0
MAX_GAIN_DB = 50.0


@functools.lru_cache(maxsize=1)
def mel_matrix() -> np.ndarray:
    """(N_MELS, N_FFT//2+1) Slaney-style mel filterbank, float32."""
    import librosa
    return librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=FMIN, fmax=FMAX).astype(np.float32)


@functools.lru_cache(maxsize=1)
def hann() -> np.ndarray:
    n = np.arange(N_FFT)
    return (0.5 - 0.5 * np.cos(2 * np.pi * n / N_FFT)).astype(np.float32)  # periodic Hann


def normalise_loudness(wave: np.ndarray) -> np.ndarray:
    """Scale each window to TARGET_DB RMS (gain capped at MAX_GAIN_DB)."""
    gain_db = np.minimum(TARGET_DB - rms_db(wave), MAX_GAIN_DB)
    return (wave * (10 ** (gain_db / 20))[..., None]).astype(np.float32)


def logmel(wave: np.ndarray) -> np.ndarray:
    """wave: (..., WIN) float in [-1, 1] -> (..., N_MELS, N_FRAMES) float32."""
    wave = np.asarray(wave, dtype=np.float32)
    if wave.shape[-1] != WIN:
        raise ValueError(f"expected {WIN} samples, got {wave.shape[-1]}")
    wave = normalise_loudness(wave)
    idx = np.arange(N_FRAMES)[:, None] * HOP + np.arange(N_FFT)[None, :]
    frames = wave[..., idx] * hann()                     # (..., T, N_FFT)
    power = np.abs(np.fft.rfft(frames, axis=-1)) ** 2    # (..., T, F)
    mel = power @ mel_matrix().T                         # (..., T, M)
    return np.log(mel + EPS).swapaxes(-1, -2).astype(np.float32)


def load_audio(path: str, sr: int = SR) -> np.ndarray:
    """Read any file soundfile/librosa can open, as mono float32 at `sr`."""
    import librosa
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y.astype(np.float32)


def windows(y: np.ndarray, hop: int = WIN // 2) -> np.ndarray:
    """Cut a signal into one-second windows (zero-pads a short tail)."""
    if len(y) < WIN:
        y = np.pad(y, (0, WIN - len(y)))
    starts = range(0, len(y) - WIN + 1, hop)
    return np.stack([y[s:s + WIN] for s in starts])


def rms_db(x: np.ndarray) -> np.ndarray:
    return 10 * np.log10(np.mean(np.square(x, dtype=np.float64), axis=-1) + 1e-12)


def mix_at_snr(signal: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Scale `noise` so that signal-to-noise ratio is `snr_db`, then add.

    SNR is measured on the whole window, so a quiet drone at -10 dB is far
    harder than the same drone at +10 dB.
    """
    gain = 10 ** ((rms_db(signal) - rms_db(noise) - snr_db) / 20)
    out = signal + gain * noise
    peak = np.max(np.abs(out))
    return (out / peak * 0.9 if peak > 1 else out).astype(np.float32)
