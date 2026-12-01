"""Engine A — Human move prediction.

Two back-ends behind one interface:

* `Maia3Predictor`  – calls a Maia-3 inference service you run yourself (see README,
  "Connecting Maia-3"). Probabilities come from the model's *policy* output.
* `HeuristicPredictor` – a transparent, rating-conditioned stand-in so the rest of the
  system works before Maia-3 is wired up. Its output is ALWAYS labelled
  `source: "heuristic"` and must not be presented to students as Maia predictions.
"""
from __future__ import annotations

import json
import math
import os
import urllib.request

import chess

from .evaluator import PIECE_VALUE, expected_score


class HeuristicPredictor:
    name = "heuristic (Maia-3 not connected)"
    source = "heuristic"

    def predict(self, board: chess.Board, rating: int = 1500, opponent_rating: int | None = None,
                history: list[str] | None = None, move_evals: dict[str, float] | None = None) -> dict[str, float]:
        """Return {uci: probability}. `move_evals` = {uci: cp after move, mover's POV}."""
        moves = list(board.legal_moves)
        if not moves:
            return {}
        skill = max(0.0, min(1.0, (rating - 600) / 2000))  # 600 -> 0, 2600 -> 1
        last_to = board.peek().to_square if board.move_stack else None
        best = max(move_evals.values()) if move_evals else None
        ply = board.fullmove_number
        logits = {}
        for m in moves:
            piece = board.piece_at(m.from_square)
            x = 0.0
            if board.is_capture(m):
                victim = board.piece_at(m.to_square)
                vv = PIECE_VALUE[victim.piece_type] if victim else 100
                x += 1.2 + vv / 400
                if m.to_square == last_to:
                    x += 1.5  # recaptures are very natural
            if board.gives_check(m):
                x += 0.9 - 0.4 * skill
            if m.promotion == chess.QUEEN:
                x += 3
            elif m.promotion:
                x -= 2
            if board.is_castling(m):
                x += 1.3
            if piece.piece_type in (chess.KNIGHT, chess.BISHOP) and chess.square_rank(m.from_square) in (0, 7):
                x += 0.8 if ply < 15 else 0.3
            if piece.piece_type == chess.PAWN:
                f = chess.square_file(m.to_square)
                x += 0.5 if f in (2, 3, 4, 5) else (0.0 if ply > 20 else -0.4)
                if abs(chess.square_rank(m.to_square) - chess.square_rank(m.from_square)) == 2:
                    x += 0.2
            if piece.piece_type == chess.KING and not board.is_castling(m):
                x -= 1.2 if ply < 30 else 0.0
            if piece.piece_type == chess.QUEEN and ply < 10:
                x -= 0.6
            # moving to a square attacked by a cheaper piece (stronger players notice this more)
            board.push(m)
            to = m.to_square
            att = board.attackers(board.turn, to)
            if att:
                cheapest = min(PIECE_VALUE[board.piece_at(a).piece_type] or 10_000 for a in att)
                defended = bool(board.attackers(not board.turn, to))
                if cheapest < PIECE_VALUE[piece.piece_type] or not defended:
                    x -= (0.6 + 2.2 * skill) * (PIECE_VALUE[piece.piece_type] / 300)
            # moves that leave our own pieces hanging: forward-looking, skill-weighted
            board.pop()
            # objective component: stronger players track the engine more closely
            if move_evals and best is not None and m.uci() in move_evals:
                loss = expected_score(best) - expected_score(move_evals[m.uci()])
                x -= (2.0 + 14.0 * skill) * loss
            logits[m.uci()] = x
        temp = 1.25 - 0.55 * skill
        mx = max(logits.values())
        exps = {k: math.exp((v - mx) / temp) for k, v in logits.items()}
        z = sum(exps.values())
        return {k: v / z for k, v in exps.items()}


class Maia3Predictor:
    """HTTP adapter. The service must accept
        POST {"fen", "elo_self", "elo_oppo", "moves": [uci...]}
    and return {"policy": {uci: probability}} taken from Maia-3's policy head."""
    def __init__(self, url: str, model: str = "23M"):
        self.url = url.rstrip("/")
        self.model = model
        self.last_error = None
        self.extra: dict = {}                     # extra request fields (the own model takes a rating pool)

    @property
    def source(self):
        return "heuristic" if self.last_error else "maia3"

    @property
    def name(self):
        return "heuristic (Maia-3 service unavailable)" if self.last_error else f"maia3-{self.model}"

    def predict(self, board, rating=1500, opponent_rating=None, history=None, move_evals=None):
        body = json.dumps({"fen": board.fen(), "elo_self": rating, "elo_oppo": opponent_rating or rating,
                           "moves": history or [m.uci() for m in board.move_stack], "model": self.model,
                           **self.extra}).encode()
        req = urllib.request.Request(self.url + "/policy", data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                policy = json.load(r)["policy"]
        except Exception as e:  # noqa: BLE001  service down: degrade, and say so
            self.last_error = str(e)
            return HeuristicPredictor().predict(board, rating, opponent_rating, history, move_evals)
        self.last_error = None
        legal = {m.uci() for m in board.legal_moves}
        policy = {k: float(v) for k, v in policy.items() if k in legal}
        z = sum(policy.values()) or 1.0
        return {k: v / z for k, v in policy.items()}


DEFAULT_MAIA3_URL = "http://127.0.0.1:8766"
RATING_POOL = os.environ.get("RATING_POOL", "fide")      # which scale the student ratings are on: fide | lichess
DEFAULT_OWN_URL = "http://127.0.0.1:8767"


class OwnModelPredictor(Maia3Predictor):
    """CircleChess's own human-move model (own_model/serve.py): same HTTP contract as the Maia service."""

    def __init__(self, url: str):
        super().__init__(url, "own")
        # CircleChess students' ratings are FIDE ratings; RATING_POOL=lichess for online ratings
        self.extra = {"pool": RATING_POOL}
        try:
            with urllib.request.urlopen(self.url + "/health", timeout=3) as r:
                self.model_name = json.load(r).get("model", "own model")
        except Exception:  # noqa: BLE001
            self.model_name = "own model"

    @property
    def source(self):
        return "heuristic" if self.last_error else "own"

    @property
    def name(self):
        return "heuristic (own model service unavailable)" if self.last_error else self.model_name


def _maia_alive(url: str) -> bool:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=2) as r:
            return bool(json.load(r).get("ok"))
    except Exception:  # noqa: BLE001
        return False


def make_predictor():
    """MAIA3_URL if set; otherwise a Maia-3 service already running on the default port; else heuristic."""
    url = os.environ.get("MAIA3_URL")
    if not url and os.environ.get("MAIA3_AUTODETECT", "1") != "0" and _maia_alive(DEFAULT_MAIA3_URL):
        url = DEFAULT_MAIA3_URL
    if os.environ.get("HUMAN_BASE", "maia") == "own":      # CircleChess's own trained model
        base = OwnModelPredictor(os.environ.get("OWN_MODEL_URL", DEFAULT_OWN_URL))
    else:
        base = Maia3Predictor(url, os.environ.get("MAIA3_MODEL", "23M")) if url else HeuristicPredictor()
    # HUMAN_MODEL=custom, or a fitted model saved with "active": true, puts the custom engine on top
    from .custom_predictor import DEFAULT_PATH, CustomPredictor
    choice = os.environ.get("HUMAN_MODEL", "auto")
    if choice == "custom" or (choice == "auto" and os.path.exists(DEFAULT_PATH) and _active(DEFAULT_PATH)):
        try:
            return CustomPredictor(base)
        except Exception as e:  # noqa: BLE001  a bad weights file must not take the lab down
            base.last_error = f"custom model not loaded: {e}"
    return base


def make_compare_predictor():
    """A second human model shown next to the main one, for comparison only (never used for decisions).
    With HUMAN_BASE=own this is Maia-3 when its service is running (COMPARE_MAIA=0 turns it off)."""
    if os.environ.get("HUMAN_BASE", "maia") != "own" or os.environ.get("COMPARE_MAIA", "1") == "0":
        return None
    url = os.environ.get("MAIA3_URL") or DEFAULT_MAIA3_URL
    if not _maia_alive(url):
        return None
    return Maia3Predictor(url, os.environ.get("MAIA3_MODEL", "23M"))


def _active(path: str) -> bool:
    try:
        with open(path, encoding="utf-8") as fh:
            return bool(json.load(fh).get("active"))
    except Exception:  # noqa: BLE001
        return False


# ----------------------------------------------------------------------------- metrics
def entropy(p: dict[str, float]) -> float:
    return -sum(v * math.log2(v) for v in p.values() if v > 0)


def human_metrics(probs: dict[str, float], evals: dict[str, float], acceptable_loss: float = 0.05) -> dict:
    """Section 4.5 metrics. `evals` = {uci: cp after move, mover POV}. Losses on expected-score scale."""
    if not probs or not evals:
        return {}
    best = max(evals.values())
    loss = {m: max(0.0, expected_score(best) - expected_score(evals.get(m, best))) for m in probs}
    regret = sum(probs[m] * loss[m] for m in probs)
    temptation = sum(probs[m] for m in probs if loss[m] > acceptable_loss)
    p_acceptable = sum(probs[m] for m in probs if loss[m] <= acceptable_loss)
    n = len(probs)
    h = entropy(probs)
    return {
        "expected_regret": round(regret, 4),
        "temptation_score": round(temptation, 4),
        "discovery_difficulty": round(1 - p_acceptable, 4),
        "decision_uncertainty_bits": round(h, 3),
        "decision_uncertainty_norm": round(h / math.log2(n), 3) if n > 1 else 0.0,
        "acceptable_moves": sorted([m for m in probs if loss[m] <= acceptable_loss], key=lambda m: -probs[m]),
        "loss_by_move": {m: round(l, 4) for m, l in loss.items()},
    }


def expertise_gap(dists: dict[int, dict[str, float]]) -> float:
    """Max total-variation distance between move distributions of any two rating bands."""
    keys = sorted(dists)
    gap = 0.0
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = dists[keys[i]], dists[keys[j]]
            tv = 0.5 * sum(abs(a.get(m, 0) - b.get(m, 0)) for m in set(a) | set(b))
            gap = max(gap, tv)
    return round(gap, 4)
