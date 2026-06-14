"""
gradcheck.py -- numerically verify the hand-derived gradients.

We compare analytic gradients against central finite differences. If the
relative error is ~1e-6 or smaller, the backprop math is correct. This is the
proof that the from-scratch derivatives in mdn.py and lstm.py are right.

Run:  python -m HandWriter.handwriting_rnn.gradcheck
"""
import numpy as np
from .mdn import loss_and_grad
from .lstm import LSTM


def rel_err(a, b):
    # L2-norm relative error (robust to individual near-zero noisy entries,
    # which is essential when gradient-checking a mixture model).
    return np.linalg.norm(a - b) / (np.linalg.norm(a) + np.linalg.norm(b) + 1e-12)


def check_mdn(seed=0):
    rng = np.random.default_rng(seed)
    B, M = 4, 5
    y = rng.standard_normal((B, 1 + 6 * M))
    target = rng.standard_normal((B, 3))
    target[:, 2] = (rng.random(B) < 0.5).astype(float)      # eos is 0/1

    loss, dy, _ = loss_and_grad(y, target, M)

    num = np.zeros_like(y)
    eps = 1e-5
    for i in range(y.shape[0]):
        for jj in range(y.shape[1]):
            orig = y[i, jj]
            y[i, jj] = orig + eps
            lp, _, _ = loss_and_grad(y, target, M)
            y[i, jj] = orig - eps
            lm, _, _ = loss_and_grad(y, target, M)
            y[i, jj] = orig
            num[i, jj] = (lp - lm) / (2 * eps)
    err = rel_err(dy, num)
    # localise the error by parameter group
    groups = [("pen", 0, 1), ("pi", 1, 1 + M), ("mu1", 1 + M, 1 + 2 * M),
              ("mu2", 1 + 2 * M, 1 + 3 * M), ("s1", 1 + 3 * M, 1 + 4 * M),
              ("s2", 1 + 4 * M, 1 + 5 * M), ("rho", 1 + 5 * M, 1 + 6 * M)]
    for name, a0, a1 in groups:
        e = rel_err(dy[:, a0:a1], num[:, a0:a1])
        print(f"   [MDN:{name:3s}] rel err = {e:.2e}")
    print(f"[MDN]  max relative error = {err:.2e}  ->  {'OK' if err < 1e-4 else 'FAIL'}")
    return err < 1e-4


def check_lstm(seed=1):
    rng = np.random.default_rng(seed)
    T, B, D, H = 3, 2, 4, 5
    lstm = LSTM(D, H, rng)
    x = rng.standard_normal((T, B, D))

    # scalar loss = sum of all hidden outputs, so dL/dh = 1 everywhere
    h, _ = lstm.forward(x)
    loss = h.sum()
    dh_seq = np.ones_like(h)
    dx, _, _ = lstm.backward(dh_seq)
    g = lstm.grads

    eps = 1e-5
    ok = True
    for name in ("Wx", "Wh", "b"):
        P = getattr(lstm, name)
        num = np.zeros_like(P)
        it = np.nditer(P, flags=["multi_index"])
        while not it.finished:
            idx = it.multi_index
            orig = P[idx]
            P[idx] = orig + eps
            lp = lstm.forward(x)[0].sum()
            P[idx] = orig - eps
            lm = lstm.forward(x)[0].sum()
            P[idx] = orig
            num[idx] = (lp - lm) / (2 * eps)
            it.iternext()
        e = rel_err(g[name], num)
        ok = ok and e < 1e-5
        print(f"[LSTM] grad {name:3s} max relative error = {e:.2e}")

    # also check dx
    num_dx = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        orig = x[idx]
        x[idx] = orig + eps
        lp = lstm.forward(x)[0].sum()
        x[idx] = orig - eps
        lm = lstm.forward(x)[0].sum()
        x[idx] = orig
        num_dx[idx] = (lp - lm) / (2 * eps)
        it.iternext()
    e = rel_err(dx, num_dx)
    ok = ok and e < 1e-5
    print(f"[LSTM] grad dx  max relative error = {e:.2e}  ->  {'OK' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    a = check_mdn()
    b = check_lstm()
    print("\nALL GRADIENT CHECKS PASSED" if (a and b) else "\nGRADIENT CHECK FAILED")
