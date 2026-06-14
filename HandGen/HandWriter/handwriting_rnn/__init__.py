"""
handwriting_rnn
===============

A from-scratch implementation of Alex Graves' handwriting-prediction network
("Generating Sequences With Recurrent Neural Networks", 2013), written in pure
NumPy with hand-derived backpropagation. No deep-learning framework is used.

Modules
-------
lstm   : a single LSTM layer (forward + backprop-through-time), from scratch.
mdn    : the mixture-density output layer (loss, gradients, sampling + bias).
model  : ties the LSTM and MDN into the prediction network; Adam; grad clipping.
data   : a procedural generator of pen-stroke training sequences (no downloads).
train  : trains the model and saves weights to an .npz file.
generate: loads weights and produces a stroke sequence to draw.

The maths behind every line is explained in README.md in this directory.
"""

from .model import HandwritingRNN  # noqa: F401
