"""
generate.py -- load trained weights and produce strokes to draw.

Exposes generate_strokes(), used by the Django "Use AI" endpoint.  It returns a
list of absolute polyline segments (in pixels) ready for the canvas, already
rescaled by the offset standard deviation saved at training time.

Run standalone to print a quick summary:
    python -m HandWriter.handwriting_rnn.generate
"""

import os
import numpy as np
from .model import HandwritingRNN

HERE = os.path.dirname(__file__)
WEIGHTS = os.path.join(HERE, "weights.npz")

_cached = {}


def _load():
    if "model" not in _cached:
        if not os.path.exists(WEIGHTS):
            raise FileNotFoundError(
                "weights.npz not found -- train first: "
                "python -m HandWriter.handwriting_rnn.train")
        d = np.load(WEIGHTS)
        m = HandwritingRNN(hidden=int(d["H"]), M=int(d["M"]))
        m.Wy = d["Wy"]; m.by = d["by"]
        m.lstm.Wx = d["lstm_Wx"]; m.lstm.Wh = d["lstm_Wh"]; m.lstm.b = d["lstm_b"]
        _cached["model"] = m
        _cached["scale"] = float(d["scale"])
    return _cached["model"], _cached["scale"]


def generate_strokes(n_points=600, bias=0.75, seed=None,
                     start=(60, 120), line_height=90, page_width=560):
    """Generate handwriting-like strokes from the trained RNN.

    Returns a list of strokes; each stroke is a list of [x, y] pixel points.
    A new stroke begins after every pen-up (eos) event, and the pen wraps to a
    new line when it runs off the right edge of the page.
    """
    model, scale = _load()
    raw = model.sample(n_steps=n_points, bias=bias, seed=seed)  # [[dx,dy,eos],...]

    strokes = []
    cur = []
    x, y = float(start[0]), float(start[1])
    base_x = float(start[0])
    cur.append([x, y])
    for dx, dy, eos in raw:
        x += dx * scale
        y += dy * scale
        if x > page_width:                      # wrap to the next line
            if len(cur) > 1:
                strokes.append(cur)
            base_x = float(start[0])
            x = base_x
            y += line_height
            cur = [[x, y]]
            continue
        cur.append([x, y])
        if eos > 0.5:                           # pen up: finish this stroke
            if len(cur) > 1:
                strokes.append(cur)
            cur = [[x, y]]
    if len(cur) > 1:
        strokes.append(cur)
    return strokes


if __name__ == "__main__":
    s = generate_strokes()
    npts = sum(len(p) for p in s)
    print(f"generated {len(s)} strokes, {npts} points")
