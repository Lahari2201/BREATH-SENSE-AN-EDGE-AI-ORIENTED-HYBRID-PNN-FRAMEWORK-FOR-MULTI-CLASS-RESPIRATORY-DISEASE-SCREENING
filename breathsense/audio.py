"""Audio acquisition + preprocessing: load, denoise, normalise, VAD."""
from math import gcd
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly, stft, istft
from . import SR


def load_audio(path, sr=SR):
    rate, x = wavfile.read(path)
    if x.dtype.kind == "u":
        x = (x.astype(np.float32) - 128.0) / 128.0
    elif x.dtype.kind == "i":
        x = x.astype(np.float32) / np.iinfo(x.dtype).max
    else:
        x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if rate != sr:
        g = gcd(int(rate), sr)
        x = resample_poly(x, sr // g, int(rate) // g).astype(np.float32)
    return x


def spectral_gate(x, sr=SR, nperseg=512, strength=1.5):
    """Noise reduction: noise profile = quietest 10% of STFT frames."""
    _, _, Z = stft(x, sr, nperseg=nperseg)
    mag = np.abs(Z)
    order = np.argsort(mag.mean(axis=0))
    noise = mag[:, order[: max(1, len(order) // 10)]].mean(axis=1, keepdims=True)
    gain = np.clip((mag - strength * noise) / (mag + 1e-8), 0.05, 1.0)
    _, y = istft(Z * gain, sr, nperseg=nperseg)
    y = y[: len(x)]
    if len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)))
    return y.astype(np.float32)


def normalise(x):
    x = x - np.mean(x)
    peak = np.max(np.abs(x)) + 1e-9
    return (x / peak).astype(np.float32)


def vad(x, sr=SR, frame_ms=25, hop_ms=10, pad_ms=50, rel_thresh=0.04):
    """Energy-threshold Voice Activity Detection. Returns active samples."""
    fl, hop = int(sr * frame_ms / 1000), int(sr * hop_ms / 1000)
    if len(x) < fl:
        return x
    n = 1 + (len(x) - fl) // hop
    idx = np.arange(fl)[None, :] + hop * np.arange(n)[:, None]
    energy = (x[idx] ** 2).mean(axis=1)
    active = energy > rel_thresh * energy.max()
    k = max(1, int(pad_ms / hop_ms))
    active = np.convolve(active.astype(float), np.ones(2 * k + 1), "same") > 0
    mask = np.zeros(len(x), bool)
    for i in np.where(active)[0]:
        mask[i * hop : i * hop + fl] = True
    out = x[mask]
    return out if len(out) else x


def preprocess(x, sr=SR):
    return vad(normalise(spectral_gate(x, sr)), sr)


def is_valid(x, sr=SR, min_dur=0.2, min_rms=1e-3):
    """Workflow check 'Valid Audio?' -> otherwise request re-recording."""
    return len(x) / sr >= min_dur and float(np.sqrt(np.mean(x ** 2))) > min_rms
