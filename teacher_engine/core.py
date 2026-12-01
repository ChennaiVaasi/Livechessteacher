"""Shared runtime: engines, combined human/objective analysis, concept detection."""
from __future__ import annotations

import re
from functools import lru_cache

import chess

from . import features as F
from .evaluator import Tablebase, expected_score, fmt_cp, make_evaluator, syzygy_path
from .human import expertise_gap, human_metrics, make_compare_predictor, make_predictor
import os


class Runtime:
    def __init__(self):
        self.evaluator = make_evaluator()
        self.predictor = make_predictor()
        self.compare = make_compare_predictor()           # e.g. Maia-3 next to the own model, display only
        self.tablebase = Tablebase(syzygy_path())

    def status(self):
        return {
            "evaluator": self.evaluator.name, "evaluator_is_strong": self.evaluator.is_strong,
            "human_model": self.predictor.name, "human_model_source": self.predictor.source,
            "tablebase": self.tablebase.available, "tablebase_max_pieces": self.tablebase.max_pieces,
            "human_model_error": getattr(self.predictor, "last_error", None),
            "compare_model": self.compare.name if self.compare else None,
        }


RT: Runtime | None = None


def rt() -> Runtime:
    global RT
    if RT is None:
        import atexit
        RT = Runtime()
        atexit.register(RT.evaluator.close)  # don't leave the Stockfish process blocking interpreter exit
    return RT


def board_from(fen: str | None, moves: list[str] | None = None) -> chess.Board:
    b = chess.Board(fen) if fen else chess.Board()
    for mv in moves or []:
        try:
            b.push_uci(mv)
        except ValueError:
            b.push_san(mv)
    return b


@lru_cache(maxsize=2048)
def _cached_move_evals(fen: str, depth_key: str):
    b = chess.Board(fen)
    kw = {"depth": 1} if depth_key == "fast" else {}
    if depth_key == "fast" and rt().evaluator.is_strong:
        kw = {"nodes": 20_000}
    return [e.as_dict() for e in rt().evaluator.analyse_moves(b, **kw)]


def move_evals(board: chess.Board, fast: bool = False) -> list[dict]:
    return _cached_move_evals(board.fen(), "fast" if fast else "full")


def analyse(board: chess.Board, rating: int = 1500, opponent_rating: int | None = None,
            bands: list[int] | None = None, fast: bool = False, top: int = 12) -> dict:
    """Combined human (Engine A) + objective analysis for one position."""
    if board.is_game_over():
        return {"fen": board.fen(), "game_over": True, "result": board.result()}
    evs = move_evals(board, fast=fast)
    ev_map = {e["uci"]: e["cp"] for e in evs}
    r = rt()
    hist = [m.uci() for m in board.move_stack]
    probs = r.predictor.predict(board, rating, opponent_rating, hist, ev_map)
    metrics = human_metrics(probs, ev_map)
    band_dists = {}
    for band in bands or [1100, 1500, 1900, 2300]:
        band_dists[band] = r.predictor.predict(board, band, opponent_rating, hist, ev_map)
    best = evs[0]
    pc = None
    if r.compare is not None:                              # the comparison model: shown, never used to decide
        try:
            pc = r.compare.predict(board, rating, opponent_rating, hist, ev_map)
            if getattr(r.compare, "last_error", None):
                pc = None
        except Exception:  # noqa: BLE001
            pc = None
    candidates = []
    order = sorted(evs, key=lambda e: -probs.get(e["uci"], 0))
    for e in order:
        loss = metrics["loss_by_move"].get(e["uci"], 0)
        p = probs.get(e["uci"], 0)
        tag = classify_candidate(p, loss, e["uci"] == best["uci"])
        if pc is not None:
            e = {**e, "probability_compare": round(pc.get(e["uci"], 0.0), 4)}
        candidates.append({**e, "probability": round(p, 4), "loss": loss, "tag": tag,
                           "by_rating": {str(b): round(d.get(e["uci"], 0), 4) for b, d in band_dists.items()}})
    shown = candidates[:top]
    if best["uci"] not in [c["uci"] for c in shown]:
        shown.append(next(c for c in candidates if c["uci"] == best["uci"]))
    tb = r.tablebase.probe(board)
    tb_moves = r.tablebase.best_moves(board) if tb else None
    if tb_moves:   # perfect endgame knowledge: label every shown move with its tablebase result
        by = {m["uci"]: m for m in tb_moves}
        for c in shown:
            if c["uci"] in by:
                c["tablebase"] = {k: by[c["uci"]][k] for k in ("outcome", "wdl", "dtz")}
        tb["best_moves"] = tb_moves[:5]
    return {
        "fen": board.fen(), "turn": "white" if board.turn else "black",
        "evaluation": {"cp_stm": best["cp"], "display_stm": best["display"],
                       "cp_white": best["cp"] if board.turn else -best["cp"],
                       "display_white": fmt_cp(best["cp"] if board.turn else -best["cp"]),
                       "best_move": best["san"], "best_uci": best["uci"], "pv": best["pv"],
                       "source": r.evaluator.name, "tablebase": tb},
        "human": {"rating": rating, "opponent_rating": opponent_rating or rating, "source": r.predictor.source,
                  "model": r.predictor.name, "metrics": {k: v for k, v in metrics.items() if k != "loss_by_move"},
                  "expertise_gap": expertise_gap(band_dists), "bands": list(band_dists),
                  "compare_model": r.compare.name if (r.compare and pc is not None) else None},
        "candidates": shown,
        "teaching_hint": teaching_hint(shown, best),
    }


def classify_candidate(p: float, loss: float, is_best: bool) -> str:
    if is_best and p < 0.08:
        return "hidden strong move"
    if is_best:
        return "best move"
    if loss <= 0.03:
        return "good alternative"
    if p >= 0.15 and loss > 0.08:
        return "tempting mistake"
    if loss > 0.25:
        return "blunder"
    if loss > 0.08:
        return "inaccuracy"
    return "playable"


def teaching_hint(cands: list[dict], best: dict) -> str | None:
    top = cands[0] if cands else None
    if not top:
        return None
    if top["uci"] != best["uci"] and top["loss"] > 0.05:
        return (f"The most natural move {top['san']} ({top['probability']:.0%}) loses "
                f"{top['loss']:.0%} expected score; {best['san']} is stronger. Why?")
    hidden = [c for c in cands if c["tag"] == "hidden strong move"]
    if hidden:
        return f"{hidden[0]['san']} is strong but rarely found by humans — what does it achieve?"
    return None


# ----------------------------------------------------------------------------- concepts
CONCEPTS = {
    "central_pawn_advance": ["central pawn", "advance a central", "push", "pawn advance", "advance"],
    "pawn_break": ["pawn break", "break", "tension", "release", "c5", "f6", "lever"],
    "development": ["develop", "opening principle", "opening"],
    "centralisation": ["centralis", "centraliz", "centre", "center"],
    "open_file": ["open file", "rook", "file"],
    "outpost": ["outpost", "knight", "hole", "weak square"],
    "king_safety": ["king safety", "attack", "king"],
    "passed_pawn": ["passed pawn", "endgame", "king and pawn", "promotion"],
    "prophylaxis": ["prophylaxis", "prevent", "opponent's intention", "intention"],
    "restriction": ["restrict", "bad bishop", "restriction", "coordination"],
}


def concept_from_objective(text: str | None) -> str:
    t = (text or "").lower()
    best, score = "pawn_break", 0
    for c, kws in CONCEPTS.items():
        s = sum(len(k) for k in kws if k in t)
        if s > score:
            best, score = c, s
    return best


def move_matches_concept(board: chess.Board, move: chess.Move, concept: str) -> bool:
    p = board.piece_at(move.from_square)
    if not p:
        return False
    if concept == "central_pawn_advance":
        return p.piece_type == chess.PAWN and chess.square_file(move.from_square) in (2, 3, 4, 5) and not board.is_capture(move)
    if concept == "pawn_break":
        if p.piece_type != chess.PAWN:
            return False
        b = board.copy()
        b.push(move)
        return any(b.piece_at(t) == chess.Piece(chess.PAWN, not p.color) for t in b.attacks(move.to_square)) \
            or board.is_capture(move) and board.piece_at(move.to_square) and board.piece_at(move.to_square).piece_type == chess.PAWN
    if concept == "development":
        return p.piece_type in (chess.KNIGHT, chess.BISHOP) and chess.square_rank(move.from_square) in (0, 7) or board.is_castling(move)
    if concept == "centralisation":
        return p.piece_type != chess.PAWN and move.to_square in F.EXT_CENTER and move.from_square not in F.EXT_CENTER
    if concept == "open_file":
        if p.piece_type not in (chess.ROOK, chess.QUEEN):
            return False
        f = chess.square_file(move.to_square)
        return not F._pawns_on_file(board, p.color, f)
    if concept == "outpost":
        if p.piece_type not in (chess.KNIGHT, chess.BISHOP):
            return False
        b = board.copy()
        b.push(move)
        return chess.square_name(move.to_square) in F.weaknesses(b, p.color)["outposts"]
    if concept == "king_safety":
        b = board.copy()
        b.push(move)
        before = F.king_safety(board, not p.color).get("zone_squares_attacked", 0)
        after = F.king_safety(b, not p.color).get("zone_squares_attacked", 0)
        return after > before or board.is_castling(move)
    if concept == "passed_pawn":
        return p.piece_type == chess.PAWN and chess.square_name(move.from_square) in F.pawn_structure(board, p.color)["passed"] \
            or p.piece_type == chess.KING and len(board.piece_map()) <= 10
    if concept == "prophylaxis":
        return not board.is_capture(move) and not board.gives_check(move) and p.piece_type != chess.PAWN \
            and not any(board.piece_at(t) and board.piece_at(t).color != p.color for t in chess.SquareSet(chess.BB_SQUARES[move.to_square]))
    if concept == "restriction":
        b = board.copy()
        b.push(move)
        return F.mobility(b, not p.color)["total_useful"] < F.mobility(board, not p.color)["total_useful"] - 2
    return False


def position_has_concept(board: chess.Board, concept: str) -> bool:
    return any(move_matches_concept(board, m, concept) for m in board.legal_moves)


def win_prob_gap(evs: list[dict]) -> float:
    if len(evs) < 2:
        return 1.0
    return expected_score(evs[0]["cp"]) - expected_score(evs[1]["cp"])


_SAN_RE = re.compile(r"^[KQRBN]?[a-h]?[1-8]?x?[a-h][1-8](=[QRBN])?[+#]?$|^O-O(-O)?[+#]?$")
