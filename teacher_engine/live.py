"""Live teacher: a stateless API that other apps call during a lesson.

    panel    what the teacher sees for a position (fast part ~1 s, full part cached)
    hint     the hint ladder, one level at a time (goal -> element -> area -> move)
    respond  what to say when the student plays a move
    class    the class's answers against the predicted human spread
    prepare  compute and cache panels ahead of a lesson (background queue)

Every statement comes from the engines, features or the human model, with its evidence.
The student-facing fields (hints, respond.say_to_student) never contain an engine evaluation.
"""
from __future__ import annotations

import json
import os
import time
import urllib.request
from collections import Counter

import chess

from . import db
from . import elements as E
from . import features as F
from .core import analyse, move_evals, rt, win_prob_gap
from .differences import tagged_difference
from .evaluator import expected_score

TITLES = {"tactics": "Tactics", "calculation": "Calculation", **E.TITLE}
OWN_URL = os.environ.get("OWN_MODEL_URL", "http://127.0.0.1:8767")


def _board(fen: str) -> chess.Board:
    b = chess.Board(fen)
    if not b.is_valid():
        raise ValueError("invalid position")
    if b.is_game_over():
        raise ValueError("the game is over in this position")
    return b


def _san(board: chess.Board, uci: str) -> str:
    return board.san(chess.Move.from_uci(uci))


# ============================================================================ error / idea attribution
def classify_error(fen: str, played_uci: str, best_uci: str) -> tuple[str, str]:
    """Which element did the move give away, compared with the best move (features only)?
    Concrete mistakes are 'tactics' (left a piece en prise) or 'calculation' (no lasting difference)."""
    board = chess.Board(fen)
    me = board.turn
    after_best, after_played = board.copy(), board.copy()
    after_best.push(chess.Move.from_uci(best_uci))
    after_played.push(chess.Move.from_uci(played_uci))
    hang_p = F.weaknesses(after_played, me)["en_prise"]
    hang_b = F.weaknesses(after_best, me)["en_prise"]
    new = [x for x in hang_p if x not in hang_b]
    if len(hang_p) > len(hang_b) and new:
        return "tactics", f"it leaves {new[0]} en prise"
    side = "white" if me else "black"
    d = E.diff(after_best, after_played, tagged_difference(after_best, after_played))
    if d["primary"]:
        row = next(r for r in d["rows"] if r["element"] == d["primary"])
        if row[side][1] < row[side][0] or d["primary"] == "material":
            return d["primary"], row["statements"][0] if row["statements"] else f"{E.TITLE[d['primary']]} gets worse"
    return "calculation", "no lasting strategic difference: the move is concretely worse"


def effect_of(fen: str, move_uci: str) -> tuple[str | None, str | None]:
    """What the move gains for the side making it, as (element, statement): the element whose balance
    moves most in the mover's favour between the position now and the position after the move.
    Changes that only hurt the mover are never offered as the move's idea. None if nothing improves."""
    board = chess.Board(fen)
    me = "white" if board.turn else "black"
    opp = "black" if me == "white" else "white"
    mv = chess.Move.from_uci(move_uci)
    after = board.copy()
    after.push(mv)
    if after.is_checkmate():
        return "king_safety", "it is checkmate"
    if board.is_capture(mv):
        victim = board.piece_at(mv.to_square) or chess.Piece(chess.PAWN, not board.turn)
        mover = board.piece_at(mv.from_square)
        val = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
        if not board.attackers(not board.turn, mv.to_square) or val[victim.piece_type] > val[mover.piece_type]:
            return "material", f"it wins the {chess.piece_name(victim.piece_type)} on {chess.square_name(mv.to_square)}"
    d = E.diff(board, after, tagged_difference(board, after))
    best, gain_best = None, 0.0
    for r in d["rows"]:
        gain = ((r[me][1] - r[me][0]) - (r[opp][1] - r[opp][0])) / E.SCALE[r["element"]]
        if r["element"] == "material":
            gain = 0.0 if abs(gain) < 0.5 else gain     # a capture with a recapture coming is not "winning material"
        if gain > gain_best and r["statements"]:
            best, gain_best = r, gain
    if not best or gain_best < 0.2:
        return None, None
    # prefer a statement about the mover or the opponent's loss, not a neutral side effect
    stmts = best["statements"]
    mover_word = me.capitalize()
    pick = next((x for x in stmts if x.startswith(mover_word) or "the " in x[:4]), stmts[0])
    return best["element"], pick


# ============================================================================ hint ladder
def _hint_ladder(fen: str, rating: int) -> dict:
    board = _board(fen)
    evs = move_evals(board)
    best = evs[0]
    mv = chess.Move.from_uci(best["uci"])
    side = "White" if board.turn else "Black"
    probs = rt().predictor.predict(board, rating)
    human_top = max(probs, key=probs.get) if probs else best["uci"]
    wins_material = False
    if board.is_capture(mv):
        victim = board.piece_at(mv.to_square)
        mover = board.piece_at(mv.from_square)
        val = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
        wins_material = (victim is None or not board.attackers(not board.turn, mv.to_square)
                         or val[victim.piece_type] > val[mover.piece_type])
    forcing = wins_material or board.gives_check(mv) or win_prob_gap(evs) > 0.15
    hints = []
    if forcing:
        why = "a capture that wins material" if wins_material else "a check" if board.gives_check(mv) else "much stronger than every alternative"
        hints.append({"level": 1, "kind": "goal", "text": "There is a forcing idea here: look at checks, captures and threats.",
                      "evidence": f"the best move is {why}"})
    else:
        try:
            from .goals import detect_goals
            me = "white" if board.turn else "black"
            top = detect_goals(fen, sides=[me], top_n=2, search=False)["goals"][me][0]
            hints.append({"level": 1, "kind": "goal", "text": f"What is {side} trying to achieve? Think about: {top['name'].lower()}.",
                          "evidence": f"top-ranked goal for {side} (G = {top['G']})"})
        except Exception:  # noqa: BLE001
            hints.append({"level": 1, "kind": "goal", "text": f"What is {side} trying to achieve here?", "evidence": "goal ranking unavailable"})
    el, statement = effect_of(fen, best["uci"])
    hints.append({"level": 2, "kind": "element",
                  "text": (f"Focus on {TITLES[el].lower()}. The right move changes this: {statement}.") if el and statement
                  else "Compare your candidate moves: which one improves your position the most?",
                  "evidence": "measured change from the position now to the position after the best move"})
    piece = board.piece_at(mv.from_square)
    hints.append({"level": 3, "kind": "area",
                  "text": f"Look at your {chess.piece_name(piece.piece_type)} on {chess.square_name(mv.from_square)}.",
                  "evidence": "the piece the best move uses", "squares": [chess.square_name(mv.from_square)]})
    hints.append({"level": 4, "kind": "move", "text": f"The move is {best['san']}.",
                  "evidence": f"engine line {' '.join(best['pv'][:5])} ({best['display']})", "move": best["uci"]})
    return {"hints": hints, "best": best["san"], "best_uci": best["uci"],
            "most_natural": _san(board, human_top), "p_find": round(probs.get(best["uci"], 0.0), 4)}


def hint_ladder(fen: str, rating: int) -> dict:
    return db.cached("hints", fen, rating, lambda: _hint_ladder(fen, rating))


def hint(fen: str, rating: int, level: int) -> dict:
    ladder = hint_ladder(fen, rating)["hints"]
    level = max(1, min(4, int(level)))
    return {"level": level, "of": 4, **ladder[level - 1], "next_level": level + 1 if level < 4 else None}


# ============================================================================ wait guidance
def _own_model_find(fen: str, move: str, rating: int, base: int) -> dict | None:
    """Think time from the own model's /find endpoint, if that service is running (trained on %clk data)."""
    try:
        with urllib.request.urlopen(OWN_URL.rstrip("/") + "/health", timeout=1) as r:
            json.load(r)
        body = json.dumps({"fen": fen, "move": move, "ratings": [rating], "base": base}).encode()
        req = urllib.request.Request(OWN_URL.rstrip("/") + "/find", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as r:
            return json.load(r)["by_rating"][0]
    except Exception:  # noqa: BLE001
        return None


def wait_guidance(fen: str, best_uci: str, p_find: float, rating: int, base: int = 600) -> dict:
    own = _own_model_find(fen, best_uci, rating, base)
    if own:
        t = own["think_time_when_found_s"]
        return {"source": "own model (learned think times)", "p_find": own["p_find_with_full_clock"],
                "expected_seconds_to_find": t, "find_curve": own["find_curve"], "verdict": own["verdict"],
                "advice": f"Players at {rating} who find it take about {t:.0f} s. Give hint 1 after about {max(20, 1.5 * t):.0f} s."}
    if p_find >= 0.5:
        verdict, advice = "most players find it", "Wait: most students at this level find it. Hint 1 after about a minute."
    elif p_find >= 0.15:
        verdict, advice = "some players find it", "Give it time: about 1–2 minutes before hint 1."
    elif p_find >= 0.03:
        verdict, advice = "few players find it", "Hard at this level: offer hint 1 after about a minute, hint 2 soon after."
    else:
        verdict, advice = "almost nobody finds it", "Very hard at this level: start with hint 1 early, or use it as a demonstration."
    return {"source": "heuristic from the human model's probability (think-time model not running)",
            "p_find": round(p_find, 4), "expected_seconds_to_find": None, "verdict": verdict, "advice": advice}


# ============================================================================ the teacher panel
def panel_fast(fen: str, rating: int, base: int = 600) -> dict:
    """Within about a second: evaluation, likely moves, tempting mistake, wait guidance, hints."""
    t0 = time.time()
    board = _board(fen)
    a = analyse(board, rating, fast=True, top=6)
    cands = a["candidates"]
    best_uci = a["evaluation"]["best_uci"]
    probs = {c["uci"]: c["probability"] for c in cands}
    p_best = probs.get(best_uci)
    if p_best is None:
        p_best = rt().predictor.predict(board, rating).get(best_uci, 0.0)
    tempting = next((c for c in cands if c["uci"] != best_uci and c["loss"] > 0.08 and c["probability"] >= 0.1), None)
    likely = [{"move": c["san"], "uci": c["uci"], "probability": c["probability"], "tag": c["tag"],
               "loss": round(c["loss"], 3), "eval": c["display"]} for c in cands[:5]]
    prof = E.profile(board)
    return {
        "fen": fen, "rating": rating, "to_move": "white" if board.turn else "black",
        "evaluation": {"display_white": a["evaluation"]["display_white"], "best_move": a["evaluation"]["best_move"],
                       "best_uci": best_uci, "pv": a["evaluation"]["pv"][:6], "tablebase": a["evaluation"].get("tablebase"),
                       "depth": "fast", "teacher_only": True},
        "likely_moves": likely,
        "tempting_mistake": ({"move": tempting["san"], "uci": tempting["uci"], "probability": tempting["probability"],
                              "loss": round(tempting["loss"], 3),
                              "why": classify_error(fen, tempting["uci"], best_uci)[1]} if tempting else None),
        "p_find_best": round(p_best, 4),
        "wait": wait_guidance(fen, best_uci, p_best, rating, base),
        "hints": hint_ladder(fen, rating)["hints"] if db.is_cached("hints", fen, rating) else None,
        "prepared": db.is_cached("hints", fen, rating) and db.is_cached("panel_full", fen, rating),
        "elements": [{"element": k, "title": v["title"], "white": v["white"], "black": v["black"], "verdict": v["verdict"]}
                     for k, v in prof.items()],
        "human_model": rt().predictor.name, "evaluator": rt().evaluator.name,
        "seconds": round(time.time() - t0, 2),
    }


def _panel_full(fen: str, rating: int) -> dict:
    from .orchestrator import position_report
    r = position_report(fen, rating)
    ev = r["evaluation"]
    board = chess.Board(fen)
    evs = move_evals(board)
    top = expected_score(evs[0]["cp"])
    near = [e["san"] for e in evs[1:] if top - expected_score(e["cp"]) <= 0.03]
    # the teacher's script: the same verified facts in plain words
    from . import script as S
    a = analyse(board, rating, top=6)
    best_uci = evs[0]["uci"]
    likely = [{"move": c["san"], "probability": c["probability"], "loss": c["loss"]} for c in a["candidates"][:3]]
    tm = next((c for c in a["candidates"] if c["uci"] != best_uci and c["loss"] > 0.08 and c["probability"] >= 0.1), None)
    tempting = None
    if tm:
        after = board.copy()
        after.push(chess.Move.from_uci(tm["uci"]))
        reply = move_evals(after, fast=True)[0] if not after.is_game_over() else None
        tempting = {"move": tm["san"], "probability": tm["probability"],
                    "why": classify_error(fen, tm["uci"], best_uci)[1],
                    "refutation": ([reply["san"], *reply["pv"][1:3]] if reply else [])}
    p_best = rt().predictor.predict(board, rating).get(best_uci, 0.0)
    teacher_script = S.build(fen, rating, r, likely, tempting, effect_of(fen, best_uci), evs[0]["san"], p_best)
    return {"script": teacher_script,
            "evaluation": {"display_white": ev["display_white"], "best_move": ev["best_move"], "best_uci": ev["best_uci"],
                           "pv": ev["pv"][:6], "depth": "full", "equally_good": near, "teacher_only": True},
            "level": r["level"], "what_to_teach": r["teaching_decisions"], "values": r["values"],
            "goals": {s: [{"name": g["name"], "G": g["G"], "plan": (g.get("hierarchy") or {}).get("plan")}
                          for g in r["goals"]["goals"][s][:3]] for s in ("white", "black")},
            "practical": {k: r["practical"].get(k) for k in ("label", "p_find_acceptable", "acceptable_moves", "ease")},
            "limitation": r["limitation"]}


def panel_full(fen: str, rating: int) -> dict:
    """What to teach here (orchestrator), goals, practical value: ~5–6 s the first time, then cached."""
    t0 = time.time()
    _board(fen)
    cached = db.is_cached("panel_full", fen, rating)
    out = db.cached("panel_full", fen, rating, lambda: _panel_full(fen, rating))
    ladder = hint_ladder(fen, rating)
    return {**out, "hints": ladder["hints"], "p_find_best": ladder["p_find"], "cached": cached,
            "seconds": round(time.time() - t0, 2)}


# ============================================================================ responding to the student
def respond(fen: str, rating: int, move: str, seconds: float | None = None, hints_used: int = 0) -> dict:
    """The student played `move` (UCI or SAN). What happened, and what the teacher can say."""
    board = _board(fen)
    try:
        mv = chess.Move.from_uci(move)
        if mv not in board.legal_moves:
            raise ValueError
    except ValueError:
        mv = board.parse_san(move)
    uci, san = mv.uci(), board.san(mv)
    evs = move_evals(board)
    best = evs[0]
    ev = next(e for e in evs if e["uci"] == uci)
    loss = max(0.0, expected_score(best["cp"]) - expected_score(ev["cp"]))
    probs = rt().predictor.predict(board, rating)
    p = probs.get(uci, 0.0)
    human_top = max(probs, key=probs.get)
    if uci == best["uci"]:
        verdict = "best"
    elif loss <= 0.03:
        verdict = "good"
    elif loss <= 0.08:
        verdict = "inaccuracy"
    elif loss <= 0.2:
        verdict = "mistake"
    else:
        verdict = "blunder"
    tempting = verdict in ("mistake", "blunder") and p >= 0.1
    out = {"move": san, "uci": uci, "verdict": verdict, "tempting_mistake": tempting, "loss": round(loss, 3),
           "chosen_by_at_rating": round(p, 4), "best": best["san"], "best_uci": best["uci"],
           "seconds": seconds, "hints_used": hints_used}
    popular = f"{p:.0%} of players at {rating} choose {san}."
    if verdict in ("best", "good"):
        el, st = effect_of(fen, uci)
        out["idea"] = {"element": el, "title": TITLES.get(el) if el else None, "statement": st}
        out["say_to_student"] = ("Correct! " if verdict == "best" else f"Good, {san} works too. ") + \
            "Why is it good? What does it change in the position?"
        out["teacher_notes"] = [popular] + ([f"What {san} does ({TITLES[el].lower()}): {st}."]
                                            if el and st else []) + \
            ["Next: show a contrast position where the same move fails (Compose, minimal contrast, seeded from this position)."]
    else:
        element, reason = classify_error(fen, uci, best["uci"])
        after = board.copy()
        after.push(mv)
        reply = move_evals(after, fast=True)[0] if not after.is_game_over() else None
        line = [reply["san"], *reply["pv"][1:4]] if reply else []
        out["what_it_allows"] = {"element": element, "title": TITLES.get(element), "reason": reason,
                                 "refutation": line, "refutation_uci_first": reply["uci"] if reply else None}
        out["say_to_student"] = (f"Let's check {san}. What can your opponent do now?" if verdict != "inaccuracy"
                                 else f"{san} is playable, but there is something better. Look again.")
        out["teacher_notes"] = [popular, f"{verdict.capitalize()}: {reason} ({TITLES.get(element)}).",
                                f"Refutation: {' '.join(line)}" if line else "No forcing refutation; the loss is positional.",
                                f"Better was {best['san']}." + (" This is the tempting mistake at this level." if tempting else "")]
    return out


# ============================================================================ class answers
def class_answers(fen: str, rating: int, answers: list[str]) -> dict:
    """The class's moves against the human model's predicted spread at this rating."""
    board = _board(fen)
    ucis = []
    for a in answers:
        a = a.strip()
        if not a:
            continue
        try:
            m = chess.Move.from_uci(a)
            if m not in board.legal_moves:
                raise ValueError
        except ValueError:
            m = board.parse_san(a)
        ucis.append(m.uci())
    if not ucis:
        raise ValueError("no answers")
    counts = Counter(ucis)
    probs = rt().predictor.predict(board, rating)
    best = move_evals(board)[0]
    rows = []
    for u in sorted(set(counts) | set(sorted(probs, key=probs.get, reverse=True)[:4]),
                    key=lambda x: (-counts.get(x, 0), -probs.get(x, 0))):
        rows.append({"move": _san(board, u), "uci": u, "class_share": round(counts.get(u, 0) / len(ucis), 3),
                     "predicted_share": round(probs.get(u, 0.0), 3), "is_best": u == best["uci"]})
    top = rows[0]
    found = counts.get(best["uci"], 0) / len(ucis)
    summary = (f"{top['class_share']:.0%} of the class chose {top['move']}; the model expected {top['predicted_share']:.0%} "
               f"at {rating}. {found:.0%} found the best move {best['san']} (expected {probs.get(best['uci'], 0):.0%}).")
    return {"answers": len(ucis), "rows": rows, "best": best["san"], "class_found_best": round(found, 3),
            "expected_found_best": round(probs.get(best["uci"], 0.0), 3), "summary": summary,
            "verdict": ("the class is ahead of its level here" if found - probs.get(best["uci"], 0) > 0.15
                        else "the class is behind its level here" if found - probs.get(best["uci"], 0) < -0.15
                        else "the class is at its level here")}


# ============================================================================ preparation (before class)
@db.handler("prepare_position")
def _prepare(fen: str, rating: int):
    hint_ladder(fen, rating)
    db.cached("panel_full", fen, rating, lambda: _panel_full(fen, rating))


def prepare(fens: list[str], rating: int) -> dict:
    queued = []
    for f in fens:
        _board(f)
        if not (db.is_cached("panel_full", f, rating) and db.is_cached("hints", f, rating)):
            db.enqueue("prepare_position", fen=f, rating=rating)
            queued.append(f)
    return {"queued": len(queued), "already_ready": len(fens) - len(queued)}


def prepare_status(fens: list[str], rating: int) -> dict:
    rows = [{"fen": f, "ready": db.is_cached("panel_full", f, rating) and db.is_cached("hints", f, rating)} for f in fens]
    return {"positions": rows, "ready": sum(r["ready"] for r in rows), "total": len(rows), "queue": db.queue_status()}
