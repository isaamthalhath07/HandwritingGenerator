"""
model.py -- the Graves handwriting *prediction* network, from scratch.

Architecture:  inputs (dx,dy,eos) -> one LSTM layer -> linear -> MDN params.
At each step the network predicts a distribution over the *next* point; training
minimises the mixture-density negative log-likelihood (see mdn.py).  Optimisation
is Adam (implemented here) with Graves-style gradient clipping.

This is the unconditional model (it learns the *dynamics* of a pen).  The
text-conditioned synthesis network adds an attention window on top; see
README.md, section "Extending to text-conditioned synthesis".
"""

import numpy as np
from .lstm import LSTM
from . import mdn


class HandwritingRNN:
    def __init__(self, hidden=100, M=20, seed=0):
        self.rng = np.random.default_rng(seed)
        self.H, self.M = hidden, M
        self.lstm = LSTM(3, hidden, self.rng)
        out = 1 + 6 * M
        self.Wy = self.rng.standard_normal((hidden, out)) / np.sqrt(hidden)
        self.by = np.zeros(out)
        self._init_adam()

    # ---------- Adam optimiser state ----------
    def _init_adam(self):
        self.t = 0
        self.m = {}
        self.v = {}
        for name, P in self._named_params():
            self.m[name] = np.zeros_like(P)
            self.v[name] = np.zeros_like(P)

    def _named_params(self):
        yield "Wy", self.Wy
        yield "by", self.by
        for k, P in self.lstm.params().items():
            yield "lstm_" + k, P

    def _named_grads(self):
        yield "Wy", self._dWy
        yield "by", self._dby
        for k, g in self.lstm.grads.items():
            yield "lstm_" + k, g

    # ---------- forward + loss over a batch of sequences ----------
    def loss(self, X):
        """X: (T, B, 3).  Predict X[t+1] from X[t].  Returns scalar mean NLL."""
        inputs = X[:-1]                      # (T-1, B, 3)
        targets = X[1:]                      # (T-1, B, 3)
        Tm1 = inputs.shape[0]
        h_seq, _ = self.lstm.forward(inputs)
        self._h_seq = h_seq
        self._Tm1 = Tm1
        total = 0.0
        self._dY = np.empty((Tm1,) + (X.shape[1], 1 + 6 * self.M))
        for t in range(Tm1):
            y = h_seq[t] @ self.Wy + self.by
            l, dy, _ = mdn.loss_and_grad(y, targets[t], self.M)
            total += l / Tm1
            self._dY[t] = dy / Tm1
        return total

    def backward(self):
        Tm1 = self._Tm1
        h_seq = self._h_seq
        self._dWy = np.zeros_like(self.Wy)
        self._dby = np.zeros_like(self.by)
        dh_seq = np.empty_like(h_seq)
        for t in range(Tm1):
            self._dWy += h_seq[t].T @ self._dY[t]
            self._dby += self._dY[t].sum(axis=0)
            dh_seq[t] = self._dY[t] @ self.Wy.T
        self.lstm.backward(dh_seq)

    # ---------- one optimisation step ----------
    def step(self, lr=1e-3, clip_lstm=10.0, clip_out=100.0,
             b1=0.9, b2=0.999, eps=1e-8):
        # Graves-style gradient clipping (by value): output vs. recurrent grads
        np.clip(self._dWy, -clip_out, clip_out, out=self._dWy)
        np.clip(self._dby, -clip_out, clip_out, out=self._dby)
        for g in self.lstm.grads.values():
            np.clip(g, -clip_lstm, clip_lstm, out=g)

        self.t += 1
        grads = dict(self._named_grads())
        for name, P in self._named_params():
            g = grads[name]
            self.m[name] = b1 * self.m[name] + (1 - b1) * g
            self.v[name] = b2 * self.v[name] + (1 - b2) * (g * g)
            mhat = self.m[name] / (1 - b1 ** self.t)
            vhat = self.v[name] / (1 - b2 ** self.t)
            P -= lr * mhat / (np.sqrt(vhat) + eps)

    # ---------- autoregressive generation ----------
    def sample(self, n_steps=700, bias=0.0, primer=None, seed=None):
        """Generate a stroke sequence (list of [dx,dy,eos]).
        primer: optional (P,3) real sequence to warm up the hidden state."""
        rng = np.random.default_rng(seed)
        h = np.zeros((1, self.H))
        c = np.zeros((1, self.H))
        x = np.zeros((1, 1, 3))
        out = []

        # warm up on the primer (teacher forcing) to set the style/state
        if primer is not None:
            for p in primer:
                _, (h, c) = self.lstm.forward(x, h[0:1] if h.ndim == 2 else h, c)
                x = p.reshape(1, 1, 3)
            # note: we discard primer outputs, we only want the state

        for _ in range(n_steps):
            h_seq, (h, c) = self.lstm.forward(x, h, c)      # one step
            y = h_seq[0] @ self.Wy + self.by                # (1, 1+6M)
            pt = mdn.sample(y, self.M, bias=bias, rng=rng)
            out.append(pt.tolist())
            x = pt.reshape(1, 1, 3)
        return out

    # ---------- save / load ----------
    def save(self, path):
        np.savez(path, Wy=self.Wy, by=self.by,
                 lstm_Wx=self.lstm.Wx, lstm_Wh=self.lstm.Wh, lstm_b=self.lstm.b,
                 H=self.H, M=self.M)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        m = cls(hidden=int(d["H"]), M=int(d["M"]))
        m.Wy = d["Wy"]; m.by = d["by"]
        m.lstm.Wx = d["lstm_Wx"]; m.lstm.Wh = d["lstm_Wh"]; m.lstm.b = d["lstm_b"]
        return m
