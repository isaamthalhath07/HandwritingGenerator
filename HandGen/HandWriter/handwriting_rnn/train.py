"""
train.py -- train the from-scratch handwriting RNN and save its weights.

Run:  python -m HandWriter.handwriting_rnn.train

Trains on procedurally-generated strokes (data.py) with Adam + gradient
clipping, prints the falling loss, then saves weights + the offset scale to
weights.npz next to this file.  CPU-only; finishes in well under a minute with
the default settings.
"""

import os
import time
import numpy as np
from .model import HandwritingRNN
from .data import make_dataset

HERE = os.path.dirname(__file__)
WEIGHTS = os.path.join(HERE, "weights.npz")


def train(hidden=100, M=20, T=64, n_seq=256, batch=32,
          steps=600, lr=2e-3, seed=0, verbose=True):
    rng = np.random.default_rng(seed)
    X, scale = make_dataset(n_seq=n_seq, T=T, seed=seed)
    model = HandwritingRNN(hidden=hidden, M=M, seed=seed)

    t0 = time.time()
    for step in range(1, steps + 1):
        idx = rng.choice(n_seq, size=batch, replace=False)
        Xb = X[:, idx, :]                         # (T, batch, 3)
        loss = model.loss(Xb)
        model.backward()
        # decay the learning rate a little over training
        cur_lr = lr * (0.5 ** (step / steps))
        model.step(lr=cur_lr)
        if verbose and (step % 50 == 0 or step == 1):
            print(f"step {step:4d}/{steps}   loss = {loss:8.4f}   "
                  f"({time.time()-t0:5.1f}s)")

    np.savez(WEIGHTS, Wy=model.Wy, by=model.by,
             lstm_Wx=model.lstm.Wx, lstm_Wh=model.lstm.Wh, lstm_b=model.lstm.b,
             H=hidden, M=M, scale=scale)
    if verbose:
        print(f"\nSaved weights to {WEIGHTS}  (offset scale = {scale:.3f})")
    return model, scale


if __name__ == "__main__":
    train()
