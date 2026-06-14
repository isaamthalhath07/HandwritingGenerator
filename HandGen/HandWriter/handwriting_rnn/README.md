# `handwriting_rnn` — Alex Graves' handwriting RNN, from scratch

This folder is a **from-scratch, pure-NumPy implementation** of the core of Alex
Graves' paper *“Generating Sequences With Recurrent Neural Networks”* (2013) — the
model that taught computers to produce flowing, human-like handwriting.

Nothing here uses PyTorch, TensorFlow, or any machine-learning framework. The
LSTM, the mixture-density output, the loss, **and the backpropagation that trains
them** are all written by hand in plain NumPy and verified with numerical
gradient checking. The goal is to *understand* the model by building every piece
of it, not to import someone else's.

> **The one honest caveat, up front.** Writing your *exact typed text* in legible
> cursive requires Graves' **synthesis** network (an attention mechanism) trained
> on the large IAM-OnDB handwriting dataset for many GPU-hours. That isn't
> something a self-contained, dependency-free repo can ship. What *is* implemented
> and trained here is the **prediction network**: it learns the real *dynamics of
> a pen* and generates convincing handwriting-like strokes. The exact recipe for
> upgrading to full text-conditioned synthesis is in the last section.

---

## 1. What you get

| File | What it is |
|------|------------|
| `lstm.py` | One LSTM layer: forward pass **and** backprop-through-time, by hand. |
| `mdn.py` | The mixture-density output: turns the network's numbers into a probability distribution over the next pen move; loss, gradients, and sampling (with the “neatness” bias). |
| `model.py` | Ties the LSTM + MDN into the prediction network; Adam optimiser and gradient clipping, all from scratch. |
| `data.py` | Generates handwriting-like training strokes **procedurally** (no downloads). |
| `train.py` | Trains the model and saves `weights.npz`. |
| `generate.py` | Loads the weights and produces strokes for the web app to draw. |
| `gradcheck.py` | Proves the hand-derived gradients are correct (numerical check). |

## 2. How to run it

```bash
# from the HandGen/ directory (the one with manage.py)

# 1) prove the maths is right (LSTM + MDN gradients vs. finite differences)
python -m HandWriter.handwriting_rnn.gradcheck      # -> ALL GRADIENT CHECKS PASSED

# 2) train (CPU-only; saves weights.npz next to the code)
python -m HandWriter.handwriting_rnn.train

# 3) generate a stroke sample
python -m HandWriter.handwriting_rnn.generate
```

A pre-trained `weights.npz` is committed, so the web app works immediately —
you only need to re-train if you change the model or the data.

## 3. The idea in one paragraph

Handwriting is recorded as a sequence of tiny pen **moves**: each step is
`(Δx, Δy, pen_up)` — how far the pen moved, and whether it lifted off the paper.
The network reads the moves so far and predicts a **probability distribution**
over the next move. We train it to make the *real* next move as likely as
possible. To generate, we sample a move from the predicted distribution, feed it
back in, and repeat — the pen draws itself.

## 4. Why a *distribution*, and why a *mixture* (the key insight)

A first instinct is to predict the single next point and minimise squared error.
That fails, because after any given pen-stroke the next move is genuinely
ambiguous (curl up, or close the loop?). Squared error forces the network to
predict the **average** of all the possibilities — a blurry, dead point in the
middle.

So instead the network outputs the parameters of a **mixture of Gaussians**: it
can say “the next move is probably *here*, or possibly *there*, with these
probabilities.” Concretely, for `M = 20` components it emits, each step:

* `e` — probability the pen lifts (a sigmoid → a number in 0…1),
* `π₁…π_M` — how much to weight each Gaussian (a softmax → they sum to 1),
* `μ`, `σ`, `ρ` per component — the centre, spread, and tilt of each 2-D Gaussian.

The loss is the **negative log-likelihood** of the true next move under this
distribution. (The full derivation — why NLL is the right objective, where the
Gaussian comes from — is in the two PDF guides at the repository root.)

## 5. The MDN gradients (the part people get wrong)

Training needs the derivative of the loss with respect to every raw output. These
were derived by hand in `mdn.py`. For the position part, writing
`d1 = (x₁−μ₁)/σ₁`, `d2 = (x₂−μ₂)/σ₂`, `C = 1/(1−ρ²)`, and `γⱼ` for the
*responsibility* of component j (how much it explains the observed point):

```
∂L/∂(pen logit)   = e − pen_target
∂L/∂(π̂ⱼ)          = πⱼ − γⱼ
∂L/∂μ₁ⱼ           = −γⱼ · C · (d1 − ρ·d2) / σ₁
∂L/∂μ₂ⱼ           = −γⱼ · C · (d2 − ρ·d1) / σ₂
∂L/∂(σ̂₁ⱼ)         =  γⱼ · (1 − C·d1·(d1 − ρ·d2))
∂L/∂(σ̂₂ⱼ)         =  γⱼ · (1 − C·d2·(d2 − ρ·d1))
∂L/∂(ρ̂ⱼ)          = −γⱼ · (ρ + d1·d2 − ρ·Z·C)
```

`gradcheck.py` confirms these match finite-difference gradients to ~1e-10, which
is the proof they're correct.

## 6. Sampling, and the “neatness” control

To draw a move we (a) pick a component j with probability πⱼ, then (b) sample
from that 2-D Gaussian. Sampling a correlated 2-D Gaussian is done via its
Cholesky factor:

```
Δx = μ₁ + σ₁·z₁
Δy = μ₂ + σ₂·(ρ·z₁ + √(1−ρ²)·z₂)      with z₁, z₂ ~ standard normal
```

Graves' **bias** `b ≥ 0` makes the output neater (used at generation only): it
shrinks every `σ → σ·e^(−b)` and sharpens the component choice (a softmax
temperature of `1/(1+b)`). Higher bias ⇒ cleaner, more confident strokes. In the
web UI this is the **Bias** slider.

## 7. How it connects to the web app (“Use AI” button)

* `generate.py`'s `generate_strokes()` runs the trained model and returns pixel
  polylines.
* The Django view `HandWriter/views.py:generate` exposes it at
  **`/writer/api/generate`** (JSON).
* In the page, ticking **Use AI** and clicking **Write** makes
  `CanvasScript.js` fetch that endpoint and ink the returned strokes onto the
  notebook canvas instead of drawing a font. The **Bias** slider controls
  neatness; the **Style** slider seeds the random sampler for variety.

Note: the live app runs the pretrained **synthesis** network in the browser
(onnxruntime-web), so it writes your actual text without any backend. This
server endpoint is only a fallback — and this from-scratch NumPy prediction
network is its last resort, used only if the browser path and PyTorch are both
unavailable.

## 8. Performance notes

Training is intentionally simple and readable, not fast: the time loop is plain
Python, so a full train is ~tens of minutes on CPU. The obvious speed-up (not
done here, to keep the code legible) is to **vectorise the MDN over all timesteps
at once** instead of looping. Generation is fast enough (~2 s) to serve from the
endpoint.

## 9. Extending to text-conditioned synthesis (writing your actual words)

The prediction network here learns *how a pen moves*. To make it write *specific
text*, add Graves' **attention window** on top — a small set of Gaussians that
slide monotonically along the one-hot character string and tell the network which
letter it is currently drawing. Steps:

1. Get the **IAM On-Line Handwriting Database** (real pen traces + transcripts).
2. Add the window: from the first LSTM layer, emit `3K` numbers `(α, β, κ)`, where
   `κ` is a **running sum** (so attention only moves forward); compute window
   weights `φ(t,u) = Σ αᵏ exp(−βᵏ(κᵏ−u)²)` and feed the resulting character-blend
   vector back into the LSTM layers.
3. Train on IAM (GPU recommended) until it writes legibly.
4. Use **priming** (run the net over one real sample first) to choose a style.

The full architecture, equations, and code sketch for this are in
`Graves_LSTM_Explained_Vol2.pdf` at the repository root.

> **Already wired up:** rather than spend GPU-days training the synthesis network,
> the app ships a *pretrained* one in the sibling [`../synthesis/`](../synthesis/)
> package (MIT-licensed weights from the pytorch-handwriting-synthesis-toolkit).
> The "Use AI" endpoint uses that to write your **actual typed text**, and falls
> back to this from-scratch NumPy prediction model only if PyTorch isn't
> installed. So: **this package = the maths, written and gradient-checked by us;
> `../synthesis/` = legible words, borrowed weights.**

---

*Reference: A. Graves, “Generating Sequences With Recurrent Neural Networks,”
arXiv:1308.0850 (2013).*
