"""Synthetic cough generator so the pipeline runs end-to-end without a dataset.
NOT clinical data -- class differences are simulated for software testing only."""
import os
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, lfilter
from . import CLASSES, SR

# n_bursts, burst_dur(s), band(Hz), decay(s), wheeze_amp, crackle_amp, rumble_amp
PROFILES = {
    "Tuberculosis": ((2, 5), (.25, .5), (150, 3500), .12, 0.0, 0.1, 0.3),
    "Asthma":       ((2, 4), (.20, .4), (300, 4500), .10, 0.5, 0.0, 0.1),
    "COPD":         ((3, 6), (.30, .6), (100, 2500), .18, 0.1, 0.1, 0.6),
    "Pneumonia":    ((2, 4), (.25, .5), (200, 3000), .12, 0.0, 0.5, 0.2),
    "COVID-19":     ((1, 3), (.15, .35), (250, 5000), .06, 0.0, 0.0, 0.0),
}


def _band(rng, n, lo, hi):
    b, a = butter(2, [lo / (SR / 2), min(hi, SR / 2 - 100) / (SR / 2)], "band")
    return lfilter(b, a, rng.standard_normal(n))


def make_cough(label, rng):
    (nb, bd, band, decay, wheeze, crackle, rumble) = PROFILES[label]
    jit = lambda v: v * rng.uniform(0.6, 1.4)  # large jitter -> class overlap
    n_bursts = rng.integers(nb[0], nb[1] + 1)
    sig = np.zeros(int(SR * 0.3))
    for _ in range(n_bursts):
        n = int(SR * jit(rng.uniform(*bd)))
        t = np.arange(n)
        env = np.exp(-t / (jit(decay) * SR)) * (1 - np.exp(-t / (0.005 * SR)))
        y = _band(rng, n, jit(band[0]), jit(band[1])) * env
        y /= np.abs(y).max() + 1e-9
        if wheeze:
            f = rng.uniform(500, 1200)
            y += wheeze * jit(1) * 0.5 * np.sin(2 * np.pi * f * t / SR) * env
        if crackle:
            imp = (rng.random(n) < 0.002 * jit(1)) * rng.standard_normal(n) * crackle * 3
            y += imp * env
        if rumble:
            y += rumble * jit(1) * 0.6 * _band(rng, n, 40, 200) / 3 * env
        sig = np.concatenate([sig, y, np.zeros(int(SR * rng.uniform(0.15, 0.5)))])
    sig /= np.abs(sig).max() + 1e-9
    snr_db = rng.uniform(5, 25)
    noise = rng.standard_normal(len(sig)) * np.sqrt(np.mean(sig ** 2) / 10 ** (snr_db / 10))
    out = sig + noise
    return (out / (np.abs(out).max() + 1e-9) * 0.8).astype(np.float32)


def generate_dataset(out_dir, per_class=100, seed=0):
    rng = np.random.default_rng(seed)
    for c in CLASSES:
        os.makedirs(os.path.join(out_dir, c), exist_ok=True)
        for i in range(per_class):
            wavfile.write(os.path.join(out_dir, c, f"{c}_{i:04d}.wav"), SR, make_cough(c, rng))
    return out_dir
