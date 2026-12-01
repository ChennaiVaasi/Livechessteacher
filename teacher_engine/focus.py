"""Tactical focus for the teacher's script: when something tactical is happening, it comes first.

    threat(board)            what the opponent would play if it were their move (null-move test), if it gains
    stops(board, move, th)   does `move` deal with that threat?
    compare(board, a, b, th) why one candidate is better than the other, in plain words

Every claim is checked with the evaluator; strategic differences come from `differences.tagged_difference`.
"""
from __future__ import annotations

import chess

from .core import move_evals, rt
from .differences import tagged_difference
from .evaluator import expected_score
from .tactics import _swing
from .words import how_much_worse

NAMES = {chess.WHITE: "White", chess.BLACK: "Black"}
MATE = 90_000


def material_words(swing: int) -> str:
    if swing >= 800:
        return "winning the queen"
    if swing >= 450:
        return "winning a rook"
    if swing >= 250:
        return "winning a piece"
    if swing >= 150:
        return "winning two pawns"
    if swing >= 80:
        return "winning a pawn"
    return ""


def _cp_after(board: chess.Board, move: chess.Move) -> tuple[float, list[str]]:
    """Evaluation after `move`, from the mover's perspective, and the line that follows."""
    evs = move_evals(board)
    e = next((x for x in evs if x["uci"] == move.uci()), None)
    if e:
        return e["cp"], e.get("pv", [])
    a = board.copy(stack=False)
    san = a.san(move)
    a.push(move)
    if a.is_game_over():
        return (MATE * 2 if a.is_checkmate() else 0), [san]
    cp, pv = rt().evaluator.evaluate(a)
    return -cp, [san, *pv]


def threat(board: chess.Board) -> dict | None:
    """The opponent's threat: their best move if they could move now, when it gains clearly over the
    current evaluation and is concrete (mate, material, or a forcing move)."""
    if board.is_check() or board.is_game_over():
        return None
    me, opp = board.turn, not board.turn
    b = board.copy(stack=False)
    b.push(chess.Move.null())
    if b.is_game_over():
        return None
    evs = move_evals(b)
    best = evs[0]
    m = chess.Move.from_uci(best["uci"])
    es_threat = expected_score(best["cp"])                          # opponent's view, if they could move
    es_now = 1 - expected_score(move_evals(board)[0]["cp"])         # opponent's view after our best move
    swing = _swing(b, opp, best.get("pv", []))
    mate = best["cp"] >= MATE
    concrete = mate or swing >= 80 or b.is_capture(m) or b.gives_check(m)
    if es_threat - es_now < 0.10 or not concrete:
        return None
    return {"side": NAMES[opp], "defender": NAMES[me], "move": best["san"], "uci": best["uci"],
            "line": best.get("pv", [])[:5], "material": swing, "mate": mate,
            "gain": round(es_threat - es_now, 3), "es_now": es_now, "words": "with a mating attack" if mate else material_words(swing),
            "pass_fen": b.fen()}


def stops(board: chess.Board, move_uci: str, th: dict) -> bool:
    """After `move`, does the threat still work? Stopped = the threat move is impossible, or playing it gives the
    opponent no more than they get against our best move. (Whether they have something else is another question.)"""
    a = board.copy(stack=False)
    a.push(chess.Move.from_uci(move_uci))
    if a.is_game_over():
        return True
    tm = chess.Move.from_uci(th["uci"])
    if tm not in a.legal_moves:
        return True
    cp, _ = _cp_after(a, tm)                                        # play the threat anyway: does it still pay off?
    if th["mate"] and cp >= MATE:
        return False
    # stopped when the threat now gives the opponent no more than they get after our best move (+ a margin)
    return expected_score(cp) <= th["es_now"] + 0.05


def compare(board: chess.Board, a_uci: str, b_uci: str, th: dict | None, probs: dict[str, float],
            rating: int) -> str:
    """'h6 or g6? Both stop Bxh7+. The engine prefers h6 … Compared with h6, after g6 …'"""
    ma, mb = chess.Move.from_uci(a_uci), chess.Move.from_uci(b_uci)
    sa, sb = board.san(ma), board.san(mb)
    ca, _ = _cp_after(board, ma)
    cb, _ = _cp_after(board, mb)
    if expected_score(cb) > expected_score(ca):                     # a = the better move
        ma, mb, sa, sb, ca, cb, a_uci, b_uci = mb, ma, sb, sa, cb, ca, b_uci, a_uci
    parts = []
    if th:
        ta, tb = stops(board, a_uci, th), stops(board, b_uci, th)
        if ta and tb:
            parts.append(f"Both stop {th['move']}.")
        elif ta:
            parts.append(f"Only {sa} stops {th['move']}; after {sb}, {th['move']} still works.")
        elif tb:
            parts.append(f"Only {sb} stops {th['move']}; after {sa}, {th['move']} still works.")
        else:
            parts.append(f"Neither stops {th['move']} by itself.")
    loss = expected_score(ca) - expected_score(cb)
    if loss <= 0.02:
        parts.append("They are about equally good.")
    else:
        parts.append(f"{sa} is better: {sb} is {how_much_worse(loss)}.")
    after_a, after_b = board.copy(stack=False), board.copy(stack=False)
    after_a.push(ma)
    after_b.push(mb)
    if loss > 0.08 and not after_b.is_game_over():
        # a big, concrete difference: show the answer that refutes the weaker move, not strategic details
        reply = move_evals(after_b)[0]
        pv = [reply["san"], *reply.get("pv", [])[1:4]]
        lost = material_words(_swing(after_b, after_b.turn, pv))
        parts.append(f"After {sb}, {NAMES[after_b.turn]} answers {' '.join(pv)}"
                     + (f", {lost}." if lost else "."))
    else:
        diffs = tagged_difference(after_a, after_b)
        order = {"king_safety": 0, "pawn_structure": 1, "activity": 2, "space": 3, "material": 4}
        diffs = sorted(diffs, key=lambda d: order.get(d[0], 9))[:2]
        if diffs:
            parts.append(f"Compared with {sa}, after {sb} " + "; ".join(st for _, st in diffs) + ".")
    pa, pb = probs.get(a_uci, 0.0), probs.get(b_uci, 0.0)
    parts.append(f"At {rating}, {pa:.0%} play {sa} and {pb:.0%} play {sb}.")
    return f"{sa} or {sb}? " + " ".join(parts)
