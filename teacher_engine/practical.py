"""Practical Value Engine: how easy or difficult is this position to play for a human of a given rating?

It *calculates* practical value; the Teacher orchestrator explains *why* it exists.
"""
from __future__ import annotations

import chess

from . import features as F
from .core import analyse, move_evals, rt
from .evaluator import expected_score

ACCEPTABLE = 0.05  # expected-score loss still counted as an acceptable move


def _acceptable(board: chess.Board) -> list[dict]:
    evs = move_evals(board)
    if not evs:
        return []
    best = expected_score(evs[0]["cp"])
    return [e for e in evs if best - expected_score(e["cp"]) <= ACCEPTABLE]


def practical_value(fen: str, rating: int = 1600, lookahead: bool = True, goals: dict | None = None,
                    tactics: dict | None = None) -> dict:
    board = chess.Board(fen)
    if board.is_game_over():
        return {"fen": fen, "game_over": True}
    side = "white" if board.turn else "black"
    a = analyse(board, rating, top=40)
    m = a["human"]["metrics"]
    acc = _acceptable(board)
    p_find = round(1 - m.get("discovery_difficulty", 0), 4)
    tempting = [c for c in a["candidates"] if c["tag"] in ("tempting mistake", "blunder") and c["probability"] >= 0.08]
    deps = F.dependencies(board, board.turn)
    sole = sum(1 for sq in chess.SquareSet(board.occupied_co[board.turn])
               if board.piece_at(sq).piece_type != chess.KING and board.attackers(not board.turn, sq)
               and len(board.attackers(board.turn, sq)) == 1)
    responsibilities = len(deps["absolute_pins"]) + len(deps["overloaded_defenders"]) * 2 + sole
    # plan clarity: margin between the best and second strategic goal, and feasibility of the best
    plan_clarity, plan_note = None, None
    if goals and goals.get("goals", {}).get(side):
        gl = goals["goals"][side]
        if len(gl) >= 2:
            margin = gl[0]["G"] - gl[1]["G"]
            feas = gl[0].get("F") or 0
            plan_clarity = round(max(0.0, min(1.0, 0.5 * feas + margin)), 3)
            plan_note = f"top goal '{gl[0]['name']}' (F={feas}) leads by {margin:.2f}"
    trap_risk = None
    if tactics and tactics.get("traps"):
        trap_risk = round(min(1.0, sum(t["trap_score"] for t in tactics["traps"]["traps"]) * 4), 3)
    # sustained difficulty: after the best move and the best reply, how hard is the next decision?
    sustained = None
    if lookahead and acc:
        b2 = board.copy()
        b2.push(chess.Move.from_uci(acc[0]["uci"]))
        if not b2.is_game_over():
            b2.push(chess.Move.from_uci(move_evals(b2, fast=True)[0]["uci"]))
            if not b2.is_game_over():
                a2 = analyse(b2, rating, fast=True, top=5)
                sustained = round(1 - a2["human"]["metrics"].get("discovery_difficulty", 0), 4)
    # ease ∈ [0,1]
    parts = [p_find, min(1.0, len(acc) / 6), 1 - min(1.0, responsibilities / 6), 1 - m.get("temptation_score", 0)]
    if plan_clarity is not None:
        parts.append(plan_clarity)
    if trap_risk is not None:
        parts.append(1 - trap_risk)
    if sustained is not None:
        parts.append(sustained)
    ease = round(sum(parts) / len(parts), 3)
    reasons_easy, reasons_hard = [], []
    (reasons_easy if len(acc) >= 4 else reasons_hard).append(
        f"{len(acc)} acceptable move{'s' if len(acc) != 1 else ''}")
    if plan_clarity is not None:
        (reasons_easy if plan_clarity >= 0.5 else reasons_hard).append(
            ("clear strategic plan" if plan_clarity >= 0.5 else "unclear strategic plan") + f" ({plan_note})")
    if tempting:
        reasons_hard.append(f"{len(tempting)} tempting mistake(s): {', '.join(c['san'] for c in tempting[:3])}")
    else:
        reasons_easy.append("no tempting mistakes")
    if responsibilities >= 2:
        reasons_hard.append(f"{responsibilities} defensive responsibilities (pins, sole defenders, overloaded pieces)")
    else:
        reasons_easy.append("few defensive responsibilities")
    if trap_risk is not None:
        (reasons_hard if trap_risk >= 0.3 else reasons_easy).append(
            "high tactical risk" if trap_risk >= 0.3 else "low tactical risk")
    if sustained is not None and sustained < 0.5:
        reasons_hard.append(f"the next decision is hard too ({sustained:.0%} find an acceptable move)")
    label = "easy to play" if ease >= 0.65 else "difficult to play" if ease < 0.45 else "moderately demanding"
    return {"fen": fen, "side": side, "rating": rating, "evaluation": a["evaluation"]["display_white"],
            "acceptable_moves": [e["san"] for e in acc], "p_find_acceptable": p_find,
            "temptation": m.get("temptation_score"), "expected_regret": m.get("expected_regret"),
            "defensive_responsibilities": responsibilities, "plan_clarity": plan_clarity, "trap_risk": trap_risk,
            "sustained_p_find": sustained, "ease": ease, "label": label,
            "reasons_easy": reasons_easy, "reasons_hard": reasons_hard,
            "human_model": a["human"]["model"], "evaluator": rt().evaluator.name}


def compare_practical(fens: list[str], rating: int = 1600) -> dict:
    rows = [practical_value(f, rating) for f in fens]
    out = {"positions": rows}
    if len(rows) == 2:
        a, b = rows
        easier = 0 if a["ease"] >= b["ease"] else 1
        out["verdict"] = (f"Position {'AB'[easier]} is easier to play at {rating}: "
                          f"{rows[easier]['p_find_acceptable']:.0%} vs {rows[1 - easier]['p_find_acceptable']:.0%} "
                          f"chance of finding an acceptable move (evaluations {a['evaluation']} / {b['evaluation']}).")
    return out
