"""
data.py -- a procedural generator of pen-stroke training sequences.

The full Graves model is trained on the IAM On-Line Handwriting Database.  That
dataset is large and must be downloaded and licensed, so to keep this project
**self-contained and dependency-free** we instead synthesise handwriting-like
pen motion mathematically: left-to-right cursive loops with periodic pen-lifts.

This is enough for the network to learn realistic pen *dynamics* (smooth,
correlated motion with stroke breaks) and to demonstrate the whole pipeline end
to end on a CPU in under a minute.  See README.md for how to swap in real IAM
data to get legible, text-conditioned handwriting.

Each sequence is a list of (dx, dy, eos) triples; offsets are scaled to unit
standard deviation (we keep the scale so generation can rescale back).
"""

import numpy as np


def _one_sequence(T, rng):
    """One synthetic cursive-like trace of length T as absolute (x, y, eos)."""
    advance = rng.uniform(0.6, 1.1)          # rightward drift per step
    amp = rng.uniform(0.8, 1.6)              # loop height
    freq = rng.uniform(0.25, 0.45)           # loop frequency
    slant = rng.uniform(-0.25, 0.25)         # forward slant
    phase = rng.uniform(0, 2 * np.pi)
    stroke_len = rng.integers(8, 16)         # points per stroke before a lift

    xs = np.empty(T); ys = np.empty(T); eos = np.zeros(T)
    x = 0.0
    for k in range(T):
        x += advance
        y = amp * np.sin(freq * k + phase) + slant * x
        xs[k] = x + rng.normal(0, 0.05)
        ys[k] = y + rng.normal(0, 0.05)
        if (k + 1) % stroke_len == 0:        # lift the pen at stroke boundaries
            eos[k] = 1.0
            x += rng.uniform(1.0, 2.0)       # small gap to the next stroke
    return xs, ys, eos


def make_dataset(n_seq=256, T=64, seed=0):
    """Return X of shape (T-?, n_seq, 3) of normalised (dx,dy,eos) and the scale.

    We return offsets, so the time dimension is T (first offset is zero).
    """
    rng = np.random.default_rng(seed)
    data = np.zeros((T, n_seq, 3))
    for s in range(n_seq):
        xs, ys, eos = _one_sequence(T + 1, rng)          # +1 so diff gives T
        dx = np.diff(xs); dy = np.diff(ys)
        data[:, s, 0] = dx
        data[:, s, 1] = dy
        data[:, s, 2] = eos[1:]
    # scale offsets to unit std (do NOT centre them -- direction matters)
    scale = data[:, :, :2].std()
    data[:, :, :2] /= scale
    return data.astype(np.float64), float(scale)
