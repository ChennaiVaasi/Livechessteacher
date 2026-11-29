"""Custom probability engine on top of a base human model (Maia-3, or the heuristic).

    score(move) = alpha_r * log p_base(move) + sum_i w_r,i * feature_i(move)
    p(move)     = softmax(score) over the legal moves

`alpha_r` and `w_r` are fitted per rating band by scripts/fit_predictor.py and stored in
data/custom_predictor.json. For a rating between two band centres the weights are
interpolated linearly, so every rating from beginner to master gets its own model.
"""
from __future__ import annotations

import json
import math
import os

import chess

from .move_features import NAMES, position_features

DEFAULT_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "custom_predictor.json")


class CustomPredictor:
    @property
    def source(self):
        return "custom" if self.base.source in ("maia3", "own") else "custom-heuristic"

    def __init__(self, base, path: str = DEFAULT_PATH):
        self.base = base
        self.path = path
        with open(path, encoding="utf-8") as fh:
            self.model = json.load(fh)
        if self.model.get("features") != NAMES:
            raise ValueError("custom_predictor.json was fitted with a different feature list; refit it")
        self.bands = sorted(self.model["bands"], key=lambda b: b["centre"])
        self.last_error = None

    @property
    def name(self):
        return f"custom over {self.base.name}"

    def weights_for(self, rating: int) -> tuple[float, list[float]]:
        """Linear interpolation between the two nearest band centres (clamped at the ends)."""
        bs = self.bands
        if rating <= bs[0]["centre"]:
            return bs[0]["alpha"], list(bs[0]["w"])
        if rating >= bs[-1]["centre"]:
            return bs[-1]["alpha"], list(bs[-1]["w"])
        for lo, hi in zip(bs, bs[1:]):
            if lo["centre"] <= rating <= hi["centre"]:
                t = (rating - lo["centre"]) / (hi["centre"] - lo["centre"])
                return (lo["alpha"] * (1 - t) + hi["alpha"] * t,
                        [a * (1 - t) + b * t for a, b in zip(lo["w"], hi["w"])])
        return self.model["pooled"]["alpha"], list(self.model["pooled"]["w"])

    def predict(self, board: chess.Board, rating: int = 1500, opponent_rating: int | None = None,
                history: list[str] | None = None, move_evals: dict[str, float] | None = None) -> dict[str, float]:
        base = self.base.predict(board, rating, opponent_rating, history, move_evals)
        self.last_error = getattr(self.base, "last_error", None)
        if not base:
            return base
        evals = move_evals if self.model.get("fitted_with_engine") else None
        ucis, logps, rows = position_features(board, base, evals)
        alpha, w = self.weights_for(rating)
        scores = [alpha * lp + sum(wi * fi for wi, fi in zip(w, f)) for lp, f in zip(logps, rows)]
        z = max(scores)
        ex = [math.exp(s - z) for s in scores]
        tot = sum(ex)
        return {u: e / tot for u, e in zip(ucis, ex)}

    def explain(self, rating: int) -> list[dict]:
        """The fitted adjustments at this rating, largest first (for coaches)."""
        alpha, w = self.weights_for(rating)
        from .move_features import FEATURES
        rows = [{"feature": n, "meaning": FEATURES[n], "weight": round(x, 3)} for n, x in zip(NAMES, w)]
        rows.sort(key=lambda r: -abs(r["weight"]))
        return [{"feature": "alpha", "meaning": "trust in the base model (1 = unchanged, <1 flatter, >1 sharper)",
                 "weight": round(alpha, 3)}] + rows
