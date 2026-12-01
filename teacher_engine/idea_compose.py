"""Compose by ideas: show why an idea works, and where it does not.

1. Ideas in the position: the engine's best move with its plan (line), and the moves players at the rating
   want to play (human model: Maia, or the user's own model, whichever the runtime uses), including tempting
   ones that fail.
2. Conditions: for a described idea (ideas.py, e.g. 'release the tension'), its own conditions. Otherwise the
   line defines them: the units that attack or defend the squares the line uses.
3. Simulate: put one such unit one natural move away (legal, not hanging), replay the idea with the engine.
4. Keep real flips in both directions: works here / fails there, and fails here / works there (what has to
   change for the idea to work - preparation).
5. Explain with the condition, or with where the idea's line breaks (the calculation check).
6. The human model ranks the pairs: the best contrast is one players at the rating play about as often in both
   positions (they cannot tell the difference by feel), while the engine verdict flips.
"""
from __future__ import annotations

import chess

from . import ideas as I
from .core import move_evals, rt
from .evaluator import expected_score
from .words import how_much_worse

NAMES = I.NAMES
PNAME = I.PNAME
WORKS, FAILS = 0.03, 0.05
SHIFT = 0.04          # the idea itself must get this much worse / better, not just its rank among the moves


def _human(board: chess.Board, rating: int) -> dict[str, float]:
    try:
        return rt().predictor.predict(board, rating)
    except Exception:  # noqa: BLE001
        return {}


def _loss_of(board: chess.Board, move: chess.Move, fast: bool = False) -> tuple[float, dict, float]:
    """(loss vs the best move, the best move, expected score after the move itself)."""
    evs = move_evals(board, fast=fast)
    ev = next((e for e in evs if e["uci"] == move.uci()), None)
    if ev is None:
        a = board.copy(stack=False)
        a.push(move)
        cp = -rt().evaluator.evaluate(a)[0] if not a.is_game_over() else (100000 if a.is_checkmate() else 0)
        ev = {"cp": cp}
    es = expected_score(ev["cp"])
    return max(0.0, expected_score(evs[0]["cp"]) - es), evs[0], es


# ---------------------------------------------------------------------------- 1. ideas
def find_ideas(board: chess.Board, rating: int, max_ideas: int = 4) -> list[dict]:
    evs = move_evals(board)
    probs = _human(board, rating)
    best_es = expected_score(evs[0]["cp"])
    by = {e["uci"]: e for e in evs}
    picks = [evs[0]["uci"]]
    for uci, p in sorted(probs.items(), key=lambda t: -t[1]):
        if p >= 0.10 and uci not in picks:
            picks.append(uci)
        if len(picks) >= max_ideas:
            break
    out = []
    for uci in picks:
        e = by.get(uci)
        if e is None:
            continue
        loss = max(0.0, best_es - expected_score(e["cp"]))
        m = chess.Move.from_uci(uci)
        es_idea = expected_score(e["cp"])
        named = I.detect_release(board, m)
        out.append({"uci": uci, "move": e["san"], "line": [e["san"], *e.get("pv", [])[1:5]], "loss": round(loss, 3),
                    "works": loss <= WORKS, "fails": loss >= FAILS, "p_human": round(probs.get(uci, 0.0), 4), "es": es_idea,
                    "source": "engine's best move" if uci == evs[0]["uci"] else "what players want to play",
                    "named": named})
    return [i for i in out if i["works"] or i["fails"]]       # in-between moves make poor contrast anchors


# ---------------------------------------------------------------------------- 2. conditions
def _line_squares(board: chess.Board, line: list[str], k: int = 4) -> set[int]:
    b, sqs = board.copy(stack=False), set()
    for san in line[:k]:
        try:
            mv = b.parse_san(san)
        except ValueError:
            break
        sqs.add(mv.to_square)
        b.push(mv)
    return sqs


def _destinations(board: chess.Board, frm: int) -> list[int]:
    p = board.piece_at(frm)
    out = []
    for to in chess.SQUARES:
        if to != frm and board.piece_at(to) is None and I._one_move(board, frm, to):
            out.append(to)
    return out


def _generic_mutations(board: chess.Board, idea: dict):
    key = _line_squares(board, idea["line"])
    m = chess.Move.from_uci(idea["uci"])
    units = set()
    for sq in key:
        units |= set(board.attackers(chess.WHITE, sq)) | set(board.attackers(chess.BLACK, sq))
    units.discard(m.from_square)
    for frm in units:
        p = board.piece_at(frm)
        if p is None or p.piece_type == chess.KING:
            continue
        before = set(board.attacks(frm)) & key
        for to in _destinations(board, frm):
            b = I._relocate(board, frm, to)
            if not b:
                continue
            after = set(b.attacks(to)) & key
            if after == before:
                continue                                   # it must change who covers the idea's squares
            yield "coverage", b, {"frm": frm, "to": to, "piece": p.piece_type, "color": p.color,
                                  "gained": sorted(after - before), "lost": sorted(before - after)}


def _mutations(board: chess.Board, idea: dict):
    if idea["named"]:
        for cond, b, f in I._release_mutations(board, idea["named"]):
            p = board.piece_at(f["frm"])
            yield cond, b, {**f, "color": p.color}
    yield from _generic_mutations(board, idea)


# ---------------------------------------------------------------------------- 5. explanations
def _changed(f: dict) -> str:
    return (f"{NAMES[f['color']]}'s {PNAME[f['piece']]} on {chess.square_name(f['to'])} "
            f"instead of {chess.square_name(f['frm'])}")


def _line_break(fen: str, line: list[str], rating: int) -> str | None:
    from .live import calculate
    try:
        r = calculate(fen, line[:4], rating)
    except ValueError:
        return None
    if not r["breaks_at"]:
        return None
    if r["breaks_at"] == 1:
        return None                                    # the move itself: explained by its refutation instead
    s = r["steps"][r["breaks_at"] - 1]
    if s["mine"]:
        return f"the line breaks at {s['move']}: it is now a {s['verdict']}, and {s['best']['move']} is better"
    return f"the line breaks at {s['move']}: the opponent does not have to play it, {s['best']['move']} is stronger"


def _refutation(board: chess.Board, move_uci: str) -> str | None:
    a = board.copy(stack=False)
    a.push(chess.Move.from_uci(move_uci))
    if a.is_game_over():
        return None
    r = move_evals(a)[0]
    return f"{NAMES[a.turn]} answers {' '.join([r['san'], *r.get('pv', [])[1:3]])}"


def _explain(board: chess.Board, idea: dict, cond: str, f: dict, contrast: chess.Board, loss_c: float,
             best_c: dict, rating: int) -> str:
    mv = idea["move"]
    if idea["works"]:
        if idea["named"] and cond != "coverage":
            after = contrast.copy(stack=False)
            after.push(chess.Move.from_uci(idea["uci"]))
            rep = I._recapture(after, idea["named"]["capture_sq"], tol=0.06)
            text = I._explain_release(board, idea["named"], cond, f, rep["san"] if rep else None, None)
            text = text.replace(f"After {mv} , ", f"After {mv}, ")
        else:
            why = _line_break(contrast.fen(), idea["line"], rating) or _refutation(contrast, idea["uci"])
            if not why:
                return ""
            text = f"With {_changed(f)}, {mv} no longer works: {why}."
        return text + f" Better there: {best_c['san']} ({mv} is {how_much_worse(loss_c)})."
    # fails here, works there: what has to change for the idea to work
    ref = idea.get("refutation") or ""
    text = f"With {_changed(f)}, {mv} works ({'the best move' if loss_c <= 0.005 else 'a good move'})."
    rmove = idea.get("refutation_move")
    if rmove:
        a = contrast.copy(stack=False)
        a.push(chess.Move.from_uci(idea["uci"]))
        try:
            rm = a.parse_san(rmove)
            ok = True
        except ValueError:
            ok = False
        if not ok:
            text += f" In the question {ref}; here {rmove} is not possible."
        else:
            text += f" In the question {ref}; here {rmove} no longer works."
    elif ref:
        text += f" In the question it fails: {ref}."
    return text


# ---------------------------------------------------------------------------- 3/4/6. simulate, keep flips, rank
def compose_ideas(fen: str, rating: int = 1400, max_ideas: int = 4, per_idea: int = 2, screen: int = 45,
                  only_move: str | None = None) -> dict:
    board = chess.Board(fen)
    if only_move:
        try:
            om = chess.Move.from_uci(only_move)
            if om not in board.legal_moves:
                raise ValueError
        except ValueError:
            om = board.parse_san(only_move)
        evs = move_evals(board)
        e = next((x for x in evs if x["uci"] == om.uci()), None)
        loss = max(0.0, expected_score(evs[0]["cp"]) - expected_score(e["cp"])) if e else 1.0
        probs = _human(board, rating)
        ideas = [{"uci": om.uci(), "move": board.san(om), "line": [board.san(om), *(e.get("pv", [])[1:5] if e else [])],
                  "loss": round(loss, 3), "es": expected_score(e["cp"]) if e else 0.0, "works": loss <= WORKS, "fails": loss >= FAILS,
                  "p_human": round(probs.get(om.uci(), 0.0), 4), "source": "the move played",
                  "named": I.detect_release(board, om)}]
    else:
        ideas = find_ideas(board, rating, max_ideas)
    out = []
    for idea in ideas:
        m = chess.Move.from_uci(idea["uci"])
        if idea["fails"]:                                  # what refutes it now
            a = board.copy(stack=False)
            a.push(m)
            if not a.is_game_over():
                r = move_evals(a)[0]
                idea["refutation"] = f"{NAMES[a.turn]} answers {' '.join([r['san'], *r.get('pv', [])[1:3]])}"
                idea["refutation_move"] = r["san"]
        if not (idea["works"] or idea["fails"]):
            out.append({**_public(idea), "contrasts": [], "note": "Neither clearly good nor clearly bad here."})
            continue
        found, screened, seen_units = [], 0, set()
        for cond, b, f in _mutations(board, idea):
            if m not in b.legal_moves:
                continue
            screened += 1
            if screened > screen:
                break
            top = move_evals(b, fast=True)[0]
            tm = chess.Move.from_uci(top["uci"])
            if tm.to_square == f["to"] and b.is_capture(tm):
                continue                                   # the moved unit can simply be taken
            lf, _, _ = _loss_of(b, m, fast=True)
            if (idea["works"] and lf >= WORKS) or (idea["fails"] and lf <= FAILS):
                found.append((cond, b, f))
        pairs = []
        for cond, b, f in found:
            unit = (f["frm"], f["color"])
            if unit in seen_units:
                continue
            loss_c, best_c, es_c = _loss_of(b, m)         # full search decides
            flips = loss_c >= FAILS if idea["works"] else loss_c <= WORKS
            # the idea itself must change, not just its rank (a new, better move elsewhere is not a contrast)
            if cond == "coverage":                      # described ideas check their own conditions instead
                flips = flips and (es_c <= idea["es"] - SHIFT if idea["works"] else es_c >= idea["es"] + SHIFT)
            if not flips:
                continue
            bm_c = chess.Move.from_uci(best_c["uci"])
            if idea["works"] and bm_c.from_square == f["to"] and f["color"] == b.turn and bm_c.uci() != idea["uci"]:
                continue                                   # the moved unit just creates another opportunity
            if idea["named"] and cond in ("pressure", "support"):
                after = b.copy(stack=False)
                after.push(m)
                if not I._recapture(after, idea["named"]["capture_sq"], tol=0.06):
                    continue                               # the first part of the idea (the recapture) must still happen
            if idea["named"] and cond in ("recapturer", "pawn"):
                after = b.copy(stack=False)
                after.push(m)
                rep = I._recapture(after, idea["named"]["capture_sq"], tol=0.06)
                if not (rep and chess.Move.from_uci(rep["uci"]).from_square == f["to"]):
                    continue
            p_c = _human(b, rating).get(idea["uci"], 0.0)
            dp = abs(p_c - idea["p_human"])
            score = abs(loss_c - idea["loss"]) * (1 - min(1.0, dp * 2)) + (0.05 if cond != "coverage" else 0)
            pairs.append({"score": round(score, 4), "condition": cond, "fen": b.fen(),
                          "direction": "works here, fails there" if idea["works"] else "fails here, works there",
                          "changed": _changed(f), "loss_in_contrast": round(loss_c, 3), "best_in_contrast": best_c["san"],
                          "p_human_contrast": round(p_c, 4),
                          "human_note": (f"At {rating}, {idea['p_human']:.0%} play {idea['move']} in the question and "
                                         f"{p_c:.0%} in the contrast"
                                         + (": the difference is easy to miss." if dp < 0.1 else
                                            ": players do sense the difference." if dp >= 0.25 else ".")),
                          "_f": f, "_b": b})
            seen_units.add(unit)
        pairs.sort(key=lambda p: -p["score"])
        pairs = pairs[:per_idea]
        for p in pairs:
            p["explanation"] = _explain(board, idea, p["condition"], p.pop("_f"), p.pop("_b"),
                                        p["loss_in_contrast"], {"san": p["best_in_contrast"]}, rating)
        pairs = [p for p in pairs if p["explanation"]]
        out.append({**_public(idea), "contrasts": pairs,
                    "abstain_reason": None if pairs else
                    f"No position one move different changes whether {idea['move']} works."})
    return {"fen": fen, "rating": rating, "human_model": getattr(rt().predictor, "name", "human model"),
            "evaluator": rt().evaluator.name, "ideas": out}


def _public(idea: dict) -> dict:
    named = idea.get("named")
    text = None
    if named and idea["works"]:
        rec, brk = named["recapture"], named["break"]
        me = "White" if idea.get("_white", True) else "Black"
        text = (f"{idea['move']} works: the recapture {rec['san']}"
                + (f" moves the {PNAME[rec['piece']]} a second time (a tempo gained)" if named["tempo"] else "")
                + (f", and with the tension gone {brk['san']} follows" if brk else "") + ".")
    elif idea["works"]:
        text = f"{idea['move']} works here ({' '.join(idea['line'][:4])})."
    elif idea.get("refutation"):
        text = f"{idea['move']} does not work here: {idea['refutation']}."
    return {"move": idea["move"], "uci": idea["uci"], "line": idea["line"], "source": idea["source"],
            "works_in_question": idea["works"], "loss_in_question": idea["loss"], "p_human": idea["p_human"],
            "idea_title": named["title"] if named else None, "question_text": text,
            "refutation": idea.get("refutation")}
