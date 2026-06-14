"""
mdn.py -- the Mixture Density output layer, from scratch.

At each timestep the network emits a raw vector of length 1 + 6M.  We turn it
into the parameters of a distribution over the next pen move:

  * e        : P(pen lifts)                       <- sigmoid
  * pi_j     : weight of mixture component j       <- softmax over the M comps
  * mu1,mu2  : per-component means                 <- identity
  * s1,s2    : per-component std devs (>0)         <- exp
  * rho      : per-component correlation in (-1,1) <- tanh

The loss of one point is the negative log-likelihood under this distribution.
All gradients below were derived by hand (see README, section "MDN gradients")
and are verified numerically in tests/gradcheck.py.
"""

import numpy as np
from .lstm import sigmoid

LOG_2PI = np.log(2.0 * np.pi)


def split_params(y, M):
    """Slice and activate the raw (B, 1+6M) output into distribution params."""
    e = sigmoid(y[:, 0:1])                                  # (B,1)
    pi_hat = y[:, 1 + 0 * M:1 + 1 * M]
    mu1 = y[:, 1 + 1 * M:1 + 2 * M]
    mu2 = y[:, 1 + 2 * M:1 + 3 * M]
    s1 = np.exp(y[:, 1 + 3 * M:1 + 4 * M])
    s2 = np.exp(y[:, 1 + 4 * M:1 + 5 * M])
    rho = np.tanh(y[:, 1 + 5 * M:1 + 6 * M])
    # numerical guards
    s1 = np.maximum(s1, 1e-4)
    s2 = np.maximum(s2, 1e-4)
    rho = np.clip(rho, -0.999, 0.999)
    # stable softmax for the mixture weights
    pi_hat = pi_hat - pi_hat.max(axis=1, keepdims=True)
    pi = np.exp(pi_hat)
    pi /= pi.sum(axis=1, keepdims=True)
    return e, pi, mu1, mu2, s1, s2, rho


def _component_logpdf(target, mu1, mu2, s1, s2, rho):
    """log N_j for every component. target: (B,3) -> returns (B,M) and pieces."""
    x1 = target[:, 0:1]
    x2 = target[:, 1:2]
    d1 = (x1 - mu1) / s1
    d2 = (x2 - mu2) / s2
    one_m_r2 = 1.0 - rho * rho
    Z = d1 * d1 + d2 * d2 - 2.0 * rho * d1 * d2
    logN = (-LOG_2PI - np.log(s1) - np.log(s2) - 0.5 * np.log(one_m_r2)
            - Z / (2.0 * one_m_r2))
    return logN, d1, d2, Z, one_m_r2


def loss_and_grad(y, target, M):
    """Mean NLL over the batch and dL/dy (same shape as y).

    target columns: (dx, dy, eos).  Returns (loss, dy_grad, responsibilities).
    """
    B = y.shape[0]
    e, pi, mu1, mu2, s1, s2, rho = split_params(y, M)
    logN, d1, d2, Z, A = _component_logpdf(target, mu1, mu2, s1, s2, rho)

    # ---- position loss via log-sum-exp ----
    log_pi = np.log(pi + 1e-12)
    a = log_pi + logN                                      # (B,M)
    amax = a.max(axis=1, keepdims=True)
    lse = amax[:, 0] + np.log(np.exp(a - amax).sum(axis=1))  # (B,)
    loss_pos = -lse
    gamma = np.exp(a - lse[:, None])                       # responsibilities (B,M)

    # ---- pen (Bernoulli) loss ----
    eos = target[:, 2:3]
    e_c = np.clip(e, 1e-7, 1 - 1e-7)
    loss_pen = -(eos * np.log(e_c) + (1 - eos) * np.log(1 - e_c))[:, 0]

    loss = (loss_pos + loss_pen).mean()

    # ---- gradients w.r.t. the raw output y (per derivation in README) ----
    dy = np.zeros_like(y)
    C = 1.0 / A

    # pen logit:  dL/d(y0) = e - eos
    dy[:, 0:1] = (e - eos)

    # mixture logits: dL/d(pi_hat_j) = pi_j - gamma_j
    dy[:, 1 + 0 * M:1 + 1 * M] = pi - gamma

    # means
    dmu1 = -gamma * C * (d1 - rho * d2) / s1
    dmu2 = -gamma * C * (d2 - rho * d1) / s2
    dy[:, 1 + 1 * M:1 + 2 * M] = dmu1
    dy[:, 1 + 2 * M:1 + 3 * M] = dmu2

    # log-std-devs (chain rule through s = exp(.) already folded in below)
    dy[:, 1 + 3 * M:1 + 4 * M] = gamma * (1.0 - C * d1 * (d1 - rho * d2))
    dy[:, 1 + 4 * M:1 + 5 * M] = gamma * (1.0 - C * d2 * (d2 - rho * d1))

    # correlation (chain rule through rho = tanh(.) already folded in)
    drho = -gamma * (rho + d1 * d2 - rho * Z * C)
    dy[:, 1 + 5 * M:1 + 6 * M] = drho

    dy /= B                                                # because loss is a mean
    return loss, dy, gamma


# ----------------------------------------------------------------------------
# Sampling (generation), with Graves' "bias" neatness control.
# ----------------------------------------------------------------------------
def sample(y, M, bias=0.0, rng=None):
    """Draw one next point (dx, dy, eos) from the predicted distribution.

    y: (1, 1+6M) single-example raw output.  bias >= 0 sharpens the output.
    """
    if rng is None:
        rng = np.random.default_rng()
    e, pi, mu1, mu2, s1, s2, rho = split_params(y, M)

    # bias: shrink variances and lower the softmax temperature (see README D.5)
    s1 = s1 * np.exp(-bias)
    s2 = s2 * np.exp(-bias)
    logit = np.log(pi + 1e-12) * (1.0 + bias)
    logit -= logit.max(axis=1, keepdims=True)
    pi = np.exp(logit)
    pi /= pi.sum(axis=1, keepdims=True)

    j = rng.choice(M, p=pi[0])                              # pick component
    z1, z2 = rng.standard_normal(2)
    # sample the bivariate Gaussian via its Cholesky factor (README D.3)
    dx = mu1[0, j] + s1[0, j] * z1
    dy = mu2[0, j] + s2[0, j] * (rho[0, j] * z1 + np.sqrt(1 - rho[0, j] ** 2) * z2)
    eos = 1.0 if rng.random() < e[0, 0] else 0.0
    return np.array([dx, dy, eos], dtype=np.float64)
