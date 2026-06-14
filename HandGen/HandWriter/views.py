from django.shortcuts import render
from django.http import JsonResponse


def home(request):
    return render(request, 'HandWriter/base.html')


def generate(request):
    """Use-AI endpoint: returns handwriting strokes for the user's text.

    Primary engine: the pretrained Graves *synthesis* network, which actually
    writes the typed text (see handwriting_synthesis attribution in
    HandWriter/synthesis/). If PyTorch / the synthesis model is unavailable
    (e.g. a lightweight deploy), it falls back to the from-scratch NumPy
    prediction network, which produces handwriting-like strokes but does not
    transcribe the text.

    Query params: text, bias (neatness), seed (used only by the fallback).
    Returns JSON: {"strokes": [[[x,y],...], ...], "engine": "..."} or {"error"}.
    """
    text = request.GET.get("text", "")
    try:
        bias = float(request.GET.get("bias", "0.75"))
    except ValueError:
        bias = 0.75
    bias = max(0.0, min(bias, 3.0))
    seed = request.GET.get("seed")
    seed = int(seed) if (seed and seed.isdigit()) else None

    # 1) Preferred: pretrained synthesis network -> writes the actual text.
    try:
        from .synthesis.infer import generate_strokes as synth_strokes
        strokes = synth_strokes(text, bias=bias)
        return JsonResponse({"strokes": strokes, "engine": "synthesis"})
    except Exception as synth_err:  # torch missing, weights missing, etc.
        # 2) Fallback: from-scratch NumPy prediction network.
        try:
            from .handwriting_rnn.generate import generate_strokes as pred_strokes
            n_points = 600 if not text else min(2400, max(200, len(text) * 25))
            strokes = pred_strokes(n_points=n_points, bias=bias, seed=seed)
            return JsonResponse({"strokes": strokes, "engine": "prediction-fallback",
                                 "note": str(synth_err)})
        except Exception as exc:
            return JsonResponse({"error": str(exc)}, status=500)
