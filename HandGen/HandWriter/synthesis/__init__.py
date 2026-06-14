"""
synthesis
=========

Text-conditioned handwriting **synthesis** using a *pretrained* implementation
of Alex Graves' attention model (the network that writes a specific string of
text in cursive).

This is the part of the project that is NOT written from scratch: `models.py`
and the weights in `weights/Epoch_46/` come from the MIT-licensed
pytorch-handwriting-synthesis-toolkit by Evgenii Dolotov
(https://github.com/X-rayLaser/pytorch-handwriting-synthesis-toolkit). See
THIRD_PARTY_LICENSE.txt for the full licence and attribution.

The from-scratch NumPy model (which we wrote and gradient-checked ourselves)
lives in the sibling `handwriting_rnn/` package. That one demonstrates the maths;
this one produces legible words, which requires weights trained on the IAM
dataset for many GPU-hours.

`infer.generate_strokes(text, bias)` returns canvas-ready polylines.
"""
