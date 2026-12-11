"""Shared setup for the technical-note figures: reuse the paper style (scripts/figures/style.py).
All tech-note figures are drawn from saved results in figures/*.json only (no new computation)."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "figures"))
import style as S  # noqa: E402

FIG = S.OUT


def load(name):
    return json.load(open(os.path.join(FIG, name)))
