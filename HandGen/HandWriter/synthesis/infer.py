"""
infer.py -- run the pretrained Graves synthesis network to write text.

Loads the vendored model once (cached) and turns a string of text into
canvas-ready polylines: a list of strokes, each a list of [x, y] pixel points.
Multi-line input is written line by line, stacked vertically.

Only depends on `torch` + `numpy` + the vendored `models.py` (no matplotlib /
Pillow / h5py -- those are only needed for the original repo's image rendering,
which we replace with the browser canvas).
"""

import json
import os

HERE = os.path.dirname(__file__)
CKPT = os.path.join(HERE, "weights", "Epoch_46")

_cache = {}


def _load():
    if "model" in _cache:
        return _cache["model"], _cache["meta"]
    import torch
    # The per-step matmuls are tiny, so multi-threading just adds oversubscription
    # overhead (it was ~9x SLOWER with 8 threads on an 8-core box). Pin to 1.
    try:
        torch.set_num_threads(1)
    except Exception:
        pass
    from . import models

    meta = json.load(open(os.path.join(CKPT, "meta.json")))
    charset = meta["charset"]
    size = len(charset) + 1
    device = torch.device("cpu")
    # Construct with a float bias (0.0 == unbiased) so the jit-scripted `bias`
    # attribute is typed float and can be reassigned per request below.
    model = models.SynthesisNetwork.get_default_model(size, device, bias=0.0)
    state = torch.load(os.path.join(CKPT, "model.pt"), map_location=device)
    model.load_state_dict(state)
    model.eval()

    meta_obj = {
        "charset": charset,
        "chr_to_int": {ch: i + 1 for i, ch in enumerate(charset)},
        "mu": meta["mu"],
        "sd": meta["std"],
        "size": size,
    }
    _cache["model"] = model
    _cache["meta"] = meta_obj
    _cache["torch"] = torch
    return model, meta_obj


def _generate_one_line(text, bias):
    """Return the raw (N, 3) denormalised (dx, dy, eos) array for one line."""
    model, meta = _load()
    torch = _cache["torch"]
    # the model's bias lives on the output layer; set it for this call
    # (always a float; 0.0 == unbiased sampling)
    model.mixture.bias = float(bias) if bias and bias > 0 else 0.0

    text = (text or "").strip() + " "          # trailing space = end sentinel
    tokens = [meta["chr_to_int"][ch] for ch in text if ch in meta["chr_to_int"]]
    if not tokens:
        return []
    eye = torch.eye(meta["size"])
    c = eye[tokens].unsqueeze(0)
    with torch.no_grad():
        strokes = model.sample_means(c, steps=1200, stochastic=True)
    mu = torch.tensor(meta["mu"])
    sd = torch.tensor(meta["sd"])
    return (strokes * sd + mu).numpy().tolist()


def generate_strokes(text, bias=0.75, start=(70, 120), line_height=120,
                     page_width=640, margin=50, max_scale=0.34):
    """Write `text` (possibly multi-line) as canvas polylines.

    Each line is auto-scaled to fit the page width (capped at max_scale so short
    text isn't huge). Returns a list of strokes; each stroke is [[x, y], ...].
    """
    lines = (text or "").replace("\r", "").split("\n")
    lines = [ln for ln in lines if ln.strip()][:4] or [""]

    strokes = []
    y_base = float(start[1])
    for line in lines:
        raw = _generate_one_line(line, bias)
        if not raw:
            y_base += line_height
            continue
        # measure the raw horizontal extent to pick a fit-to-page scale
        acc = 0.0
        xmin = xmax = 0.0
        for dx, dy, eos in raw:
            acc += dx
            xmin = min(xmin, acc)
            xmax = max(xmax, acc)
        raw_w = max(1.0, xmax - xmin)
        scale = min(max_scale, (page_width - margin) / raw_w)

        x = float(start[0]) - xmin * scale
        y = y_base
        cur = [[x, y]]
        for dx, dy, eos in raw:
            x += dx * scale
            y += dy * scale
            cur.append([x, y])
            if eos > 0.5:
                if len(cur) > 1:
                    strokes.append(cur)
                cur = [[x, y]]
        if len(cur) > 1:
            strokes.append(cur)
        y_base += line_height
    return strokes


if __name__ == "__main__":
    s = generate_strokes("hello world\nfrom the rnn", bias=1.0)
    print("strokes:", len(s), "points:", sum(len(p) for p in s))
