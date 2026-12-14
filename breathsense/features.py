"""Acoustic features (pure NumPy/SciPy): MFCC + delta + delta-delta, ZCR,
RMS, spectral centroid/bandwidth/rolloff. Hamming-windowed framing."""
import numpy as np
from scipy.fft import dct
from . import SR

N_FFT, N_MELS, N_MFCC = 512, 40, 13
FLEN, HOP = 400, 160  # 25 ms / 10 ms at 16 kHz
N_FEAT = 3 * N_MFCC + 5
MAX_FRAMES = 200  # ~2 s sequence for the deep model


def _hz2mel(f): return 2595 * np.log10(1 + f / 700)
def _mel2hz(m): return 700 * (10 ** (m / 2595) - 1)


def mel_filterbank(sr=SR, n_fft=N_FFT, n_mels=N_MELS):
    pts = _mel2hz(np.linspace(_hz2mel(20), _hz2mel(sr / 2), n_mels + 2))
    bins = np.floor((n_fft + 1) * pts / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for i in range(1, n_mels + 1):
        l, c, r = bins[i - 1], bins[i], bins[i + 1]
        for k in range(l, c): fb[i - 1, k] = (k - l) / max(c - l, 1)
        for k in range(c, r): fb[i - 1, k] = (r - k) / max(r - c, 1)
    return fb


_FB = mel_filterbank()
_WIN = np.hamming(FLEN)
_FREQS = np.linspace(0, SR / 2, N_FFT // 2 + 1)


def frame_signal(x, flen=FLEN, hop=HOP):
    if len(x) < flen:
        x = np.pad(x, (0, flen - len(x)))
    n = 1 + (len(x) - flen) // hop
    return x[np.arange(flen)[None, :] + hop * np.arange(n)[:, None]]


def delta(feat, width=2):
    pad = np.pad(feat, ((width, width), (0, 0)), mode="edge")
    num = sum(k * (pad[width + k : len(feat) + width + k] - pad[width - k : len(feat) + width - k])
              for k in range(1, width + 1))
    return num / (2 * sum(k * k for k in range(1, width + 1)))


def frame_features(x):
    """Return (T, 44) matrix: 13 MFCC, 13 delta, 13 delta-delta, ZCR, RMS, centroid, bandwidth, rolloff."""
    x = np.append(x[0], x[1:] - 0.97 * x[:-1])  # pre-emphasis
    fr = frame_signal(x)
    zcr = (np.abs(np.diff(np.sign(fr), axis=1)) > 0).mean(axis=1)
    rms = np.sqrt((fr ** 2).mean(axis=1))
    P = np.abs(np.fft.rfft(fr * _WIN, N_FFT)) ** 2
    mfcc = dct(np.log(P @ _FB.T + 1e-10), type=2, axis=1, norm="ortho")[:, :N_MFCC]
    d1, d2 = delta(mfcc), delta(delta(mfcc))
    w = P / (P.sum(axis=1, keepdims=True) + 1e-10)
    cen = w @ _FREQS
    bw = np.sqrt((w * (_FREQS[None, :] - cen[:, None]) ** 2).sum(axis=1))
    roll = _FREQS[np.minimum((np.cumsum(w, axis=1) < 0.85).sum(axis=1), len(_FREQS) - 1)]
    return np.column_stack([mfcc, d1, d2, zcr, rms, cen / 1000, bw / 1000, roll / 1000])


def summary_vector(F, dur):
    """Utterance-level descriptor: mean/std/min/max per feature + duration + burst count."""
    rms = F[:, 3 * N_MFCC + 1]
    on = rms > 0.25 * rms.max()
    bursts = int(((on[1:] & ~on[:-1]).sum()) + on[0])
    return np.concatenate([F.mean(0), F.std(0), F.min(0), F.max(0), [dur, bursts]])


def pad_sequence(F, T=MAX_FRAMES):
    return F[:T] if len(F) >= T else np.pad(F, ((0, T - len(F)), (0, 0)))


def extract(x):
    """Preprocessed waveform -> (summary_vector, padded_sequence)."""
    F = frame_features(x)
    return summary_vector(F, len(x) / SR), pad_sequence(F)
