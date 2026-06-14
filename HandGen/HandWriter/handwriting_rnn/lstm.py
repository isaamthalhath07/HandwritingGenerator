"""
lstm.py -- one LSTM layer, implemented from scratch in NumPy.

This is the standard LSTM (no peephole connections, to keep the backward pass
clean; Graves' peephole variant is described in the README). We expose the
forward pass over a whole sequence and the exact gradient (backprop through
time). Everything here is verified by gradient checking in tests/gradcheck.py.

Shapes
------
T = sequence length, B = batch size, D = input size, H = hidden size.
x : (T, B, D)        the inputs
h : (B, H)           hidden state ; c : (B, H) cell state
"""

import numpy as np


def sigmoid(z):
    # numerically-stable logistic sigmoid
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


class LSTM:
    """A single LSTM layer with its own weights and gradient buffers."""

    def __init__(self, input_size, hidden_size, rng):
        D, H = input_size, hidden_size
        self.D, self.H = D, H
        # One combined weight matrix for the four gates (input, forget, output,
        # candidate g). Columns are laid out [i | f | o | g], each of width H.
        scale = 1.0 / np.sqrt(D + H)
        self.Wx = rng.standard_normal((D, 4 * H)).astype(np.float64) * scale
        self.Wh = rng.standard_normal((H, 4 * H)).astype(np.float64) * scale
        self.b = np.zeros(4 * H, dtype=np.float64)
        # Graves' trick: bias the forget gate positive so the cell remembers by
        # default at the start of training (helps learn long dependencies).
        self.b[H:2 * H] = 1.0

    def params(self):
        return {"Wx": self.Wx, "Wh": self.Wh, "b": self.b}

    def zero_state(self, B):
        return np.zeros((B, self.H)), np.zeros((B, self.H))

    # ---- forward over a full sequence -------------------------------------
    def forward(self, x, h0=None, c0=None):
        T, B, D = x.shape
        H = self.H
        if h0 is None:
            h0, c0 = self.zero_state(B)
        h_prev, c_prev = h0, c0
        cache = {"x": x, "h0": h0, "c0": c0,
                 "i": np.empty((T, B, H)), "f": np.empty((T, B, H)),
                 "o": np.empty((T, B, H)), "g": np.empty((T, B, H)),
                 "c": np.empty((T, B, H)), "tc": np.empty((T, B, H)),
                 "h": np.empty((T, B, H)), "hp": np.empty((T, B, H)),
                 "cp": np.empty((T, B, H))}
        for t in range(T):
            z = x[t] @ self.Wx + h_prev @ self.Wh + self.b      # (B, 4H)
            i = sigmoid(z[:, 0:H])
            f = sigmoid(z[:, H:2 * H])
            o = sigmoid(z[:, 2 * H:3 * H])
            g = np.tanh(z[:, 3 * H:4 * H])
            c = f * c_prev + i * g
            tc = np.tanh(c)
            h = o * tc
            for k, v in (("i", i), ("f", f), ("o", o), ("g", g),
                         ("c", c), ("tc", tc), ("h", h),
                         ("hp", h_prev), ("cp", c_prev)):
                cache[k][t] = v
            h_prev, c_prev = h, c
        self.cache = cache
        return cache["h"], (h_prev, c_prev)

    # ---- backprop through time --------------------------------------------
    def backward(self, dh_seq, dh_last=None, dc_last=None):
        """dh_seq: (T,B,H) gradient of loss w.r.t. every hidden output.
        Returns dx (T,B,D) and accumulates dWx,dWh,db in self.grads."""
        c = self.cache
        x = c["x"]
        T, B, D = x.shape
        H = self.H
        dWx = np.zeros_like(self.Wx)
        dWh = np.zeros_like(self.Wh)
        db = np.zeros_like(self.b)
        dx = np.zeros_like(x)
        dh_next = np.zeros((B, H)) if dh_last is None else dh_last
        dc_next = np.zeros((B, H)) if dc_last is None else dc_last
        for t in reversed(range(T)):
            i, f, o, g = c["i"][t], c["f"][t], c["o"][t], c["g"][t]
            tc, cp, hp = c["tc"][t], c["cp"][t], c["hp"][t]
            dh = dh_seq[t] + dh_next
            do = dh * tc
            dc = dh * o * (1.0 - tc * tc) + dc_next
            di = dc * g
            dg = dc * i
            df = dc * cp
            dc_prev = dc * f
            # through the gate nonlinearities
            dai = di * i * (1.0 - i)
            daf = df * f * (1.0 - f)
            dao = do * o * (1.0 - o)
            dag = dg * (1.0 - g * g)
            dz = np.concatenate([dai, daf, dao, dag], axis=1)   # (B,4H)
            dWx += x[t].T @ dz
            dWh += hp.T @ dz
            db += dz.sum(axis=0)
            dx[t] = dz @ self.Wx.T
            dh_next = dz @ self.Wh.T
            dc_next = dc_prev
        self.grads = {"Wx": dWx, "Wh": dWh, "b": db}
        return dx, dh_next, dc_next
