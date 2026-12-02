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
        if d["primary"] == "material":
            return "material", "it gives up material"
        if row[side][1] < row[side][0]:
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
                          "evidence": f"the main goal for {side}"})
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
                  "evidence": f"the main line: {' '.join(best['pv'][:5])}", "move": best["uci"]})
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
        from .human import RATING_POOL
        body = json.dumps({"fen": fen, "move": move, "ratings": [rating], "base": base, "pool": RATING_POOL}).encode()
        req = urllib.request.Request(OWN_URL.rstrip("/") + "/find", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as r:
            res = json.load(r)
            return {**res["by_rating"][0], "think_times_learned": res.get("think_times_learned", True)}
    except Exception:  # noqa: BLE001
        return None


def wait_guidance(fen: str, best_uci: str, p_find: float, rating: int, base: int = 600) -> dict:
    own = _own_model_find(fen, best_uci, rating, base)
    if own and own.get("think_times_learned", True):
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
    return {"source": "heuristic from the human model's probability (no model with learned think times)",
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
               "p_compare": c.get("probability_compare"),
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
        "human_model": rt().predictor.name, "compare_model": a["human"].get("compare_model"),
        "evaluator": rt().evaluator.name,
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
        why = classify_error(fen, tm["uci"], best_uci)[1]
        if reply:                                     # say what the refutation wins, when it wins something
            from .focus import material_words
            from .tactics import _swing
            if reply["cp"] >= 90_000:
                why = "it allows mate"
            else:
                lost = material_words(_swing(after, after.turn, [reply["san"], *reply["pv"][1:5]]))
                if lost:
                    why = "it loses " + lost.replace("winning ", "", 1)
        tempting = {"move": tm["san"], "probability": tm["probability"],
                    "why": why,
                    "refutation": ([reply["san"], *reply["pv"][1:3]] if reply else [])}
    probs = rt().predictor.predict(board, rating)
    p_best = probs.get(best_uci, 0.0)
    # tactics first: the opponent's threat (null-move test), which likely moves meet it, and best vs. most popular
    from . import focus as FO
    th = FO.threat(board)
    meets = None
    if th:
        cands = [c for c in a["candidates"][:4]]
        if best_uci not in [c["uci"] for c in cands]:
            cands.append(next(c for c in a["candidates"] if c["uci"] == best_uci))
        meets = [{"move": c["san"], "uci": c["uci"], "stops": FO.stops(board, c["uci"], th),
                  "probability": c["probability"]} for c in cands]
    other = next((c for c in a["candidates"] if c["uci"] != best_uci and c["probability"] >= 0.08), None)
    comparison = FO.compare(board, best_uci, other["uci"], th, probs, rating) if other else None
    from . import zugzwang as ZZ
    try:
        tempo = None if th else ZZ.analyse(board)   # who wants to move? (zugzwang, one tempo, losing a move)
    except Exception:  # noqa: BLE001
        tempo = None
    teacher_script = S.build(fen, rating, r, likely, tempting, effect_of(fen, best_uci), evs[0]["san"], p_best,
                             threat=th, meets=meets, comparison=comparison, tempo=tempo)
    from . import frameworks as FW
    try:
        questions = FW.build(board, rating, r, threat=th, meets=meets, comparison=comparison, likely=likely,
                             tempting=tempting, best_uci=best_uci, goal_sentence=S.goal_sentence, tempo=tempo)
    except Exception as e:  # noqa: BLE001
        questions = {"frameworks": [], "error": str(e)}
    from . import explain as X
    try:                                          # which feature explains this position (and why the move is good)
        show = X.choose(board, r, threat=th, tempo=tempo, tempting=tempting, probs=probs, best_uci=best_uci)
    except Exception as e:  # noqa: BLE001
        show = {"feature": None, "error": str(e)}
    return {"script": teacher_script, "questions": questions, "tempo": tempo, "show": show,
            "evaluation": {"display_white": ev["display_white"], "best_move": ev["best_move"], "best_uci": ev["best_uci"],
                           "pv": ev["pv"][:6], "depth": "full", "equally_good": near, "teacher_only": True},
            "level": r["level"], "what_to_teach": r["teaching_decisions"], "values": r["values"],
            "goals": {s: [{"name": g["name"], "G": g["G"], "plan": (g.get("hierarchy") or {}).get("plan")}
                          for g in r["goals"]["goals"][s][:3]] for s in ("white", "black")},
            "practical": {k: r["practical"].get(k) for k in ("label", "p_find_acceptable", "acceptable_moves", "ease")},
            "limitation": r["limitation"]}


def panel_full(fen: str, rating: int, prev_fen: str | None = None, last_move: str | None = None) -> dict:
    """What to teach here (orchestrator), goals, practical value: ~5–6 s the first time, then cached.
    With the previous position and move, the questions also start with "What changed?"."""
    t0 = time.time()
    board = _board(fen)
    cached = db.is_cached("panel_full", fen, rating)
    out = db.cached("panel_full", fen, rating, lambda: _panel_full(fen, rating))
    if prev_fen and last_move and out.get("questions", {}).get("frameworks") is not None:
        from . import focus as FO
        from . import frameworks as FW
        try:
            ch = FW.what_changed(prev_fen, last_move, board, FO.threat(board))
        except Exception:  # noqa: BLE001
            ch = None
        if ch:
            fws = list(out["questions"]["frameworks"])
            fws.insert(1 if fws and fws[0]["key"] == "urgency" else 0, ch)
            out = {**out, "questions": {**out["questions"], "frameworks": fws}}
    ladder = hint_ladder(fen, rating)
    from . import frameworks as FW
    nudges = FW.nudge_plan(ladder["p_find"], (out.get("questions") or {}).get("frameworks") or [],
                           ladder["hints"], (out.get("evaluation") or {}).get("best_move", ""))
    return {**out, "nudges": nudges, "hints": ladder["hints"], "p_find_best": ladder["p_find"], "cached": cached,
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
            ["Next: use the contrast button to show where this idea stops working."]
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
        try:
            fk = failure_kind(fen, uci) if verdict in ("mistake", "blunder", "inaccuracy") else None
        except Exception:  # noqa: BLE001
            fk = None
        out["failure"] = fk
        out["teacher_notes"] = ([f"{fk['label']}: {fk['teacher']}"] if fk else []) + [popular, f"{verdict.capitalize()}: {reason} ({TITLES.get(element)}).",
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


# ============================================================================ calculation check: position A -> B
def _verdict(loss: float) -> str:
    return ("best" if loss <= 0.005 else "good" if loss <= 0.03 else "inaccuracy" if loss <= 0.08
            else "mistake" if loss <= 0.2 else "blunder")


def calculate(fen: str, moves: list[str], rating: int = 1400) -> dict:
    """The student calculated `moves` from position A (`fen`) to position B. Check every move of the line:
    is the student's own move sound, and did the opponent have something stronger than the move the student
    assumed? Then judge B: who stands better there, and is B a sensible place to stop calculating?"""
    from .evaluator import fmt_cp
    from . import script as S
    start = _board(fen)
    if not moves:
        raise ValueError("play at least one move of the line")
    moves = moves[:16]
    me_white = start.turn
    me, opp = ("White", "Black") if me_white else ("Black", "White")
    b = start.copy()
    hist: list[str] = []
    steps, brk = [], None
    for i, mv in enumerate(moves):
        if b.is_game_over():
            raise ValueError(f"the game is over before move {i + 1} of the line")
        try:
            m = chess.Move.from_uci(mv)
            if m not in b.legal_moves:
                raise ValueError
        except ValueError:
            try:
                m = b.parse_san(mv)
            except ValueError:
                raise ValueError(f"move {i + 1} of the line ({mv}) is not legal") from None
        evs = move_evals(b)
        best = evs[0]
        ev = next((e for e in evs if e["uci"] == m.uci()), None)
        if ev is None:                                     # not among the analysed moves: evaluate it directly
            after = b.copy(stack=False)
            after.push(m)
            cp = -rt().evaluator.evaluate(after)[0] if not after.is_game_over() else (100000 if after.is_checkmate() else 0)
            ev = {"uci": m.uci(), "san": b.san(m), "cp": cp}
        loss = max(0.0, expected_score(best["cp"]) - expected_score(ev["cp"]))
        mine = b.turn == me_white
        probs = rt().predictor.predict(b, rating, None, hist, {e["uci"]: e["cp"] for e in evs})
        step = {"ply": i + 1, "side": "White" if b.turn else "Black", "mine": mine, "move": b.san(m), "uci": m.uci(),
                "verdict": _verdict(loss), "loss": round(loss, 3), "chosen_by": round(probs.get(m.uci(), 0.0), 4),
                "fen_before": b.fen(),
                "best": None if best["uci"] == m.uci() else {
                    "move": best["san"], "uci": best["uci"], "line": best.get("pv", [])[:5],
                    "found_by": round(probs.get(best["uci"], 0.0), 4)}}
        if brk is None and loss > 0.08:
            brk = i
        steps.append(step)
        hist.append(m.uci())
        b.push(m)

    # position B
    def me_cp(board: chess.Board) -> float:
        if board.is_game_over():
            return 0.0 if not board.is_checkmate() else (-100000 if board.turn == me_white else 100000)
        cp, _ = rt().evaluator.evaluate(board)
        return cp if board.turn == me_white else -cp
    a_cp, b_cp = me_cp(start), me_cp(b)
    after_b, quiet, pending = [], True, None
    if not b.is_game_over():
        _, pv = rt().evaluator.evaluate(b)
        after_b = pv[:6]
        if b.is_check():
            quiet, pending = False, None
        tmp = b.copy(stack=False)
        for k, san in enumerate(pv[:2]):          # a capture, check or promotion in the next two moves
            try:
                nxt = tmp.parse_san(san)
            except ValueError:
                break
            if tmp.is_capture(nxt) or tmp.gives_check(nxt) or nxt.promotion:
                quiet = False
                pending = pending or {"move": san, "side": "White" if tmp.turn else "Black",
                                      "after": " ".join(pv[:k]) or None}
                break
            tmp.push(nxt)
    white = lambda cp: cp if me_white else -cp     # noqa: E731

    # plain-language summary
    say = []
    if brk is None:
        say.append(f"The line holds: every move in it is sound, and {opp}'s replies are the best ones (or close).")
    else:
        s = steps[brk]
        if s["mine"]:
            say.append(f"The line goes wrong at move {s['ply']}: {s['move']} is a {s['verdict']}. "
                       f"{s['best']['move']} was better.")
        else:
            line = " ".join(s["best"]["line"][1:4])
            say.append(f"The line breaks at move {s['ply']}: {opp} does not have to play {s['move']}. "
                       f"{s['best']['move']} is stronger{f' ({line} follows)' if line else ''}. "
                       f"At {rating}, {S.finds(s['best']['found_by'])}"
                       + (", so in a real game the line may still work." if s["best"]["found_by"] < 0.15 else "."))
    say.append(f"At position B: {S.eval_words(white(b_cp))}"
               + (f" At A: {S.eval_words(white(a_cp))}" if abs(b_cp - a_cp) >= 60 else ""))
    if b.is_checkmate():
        say.append("B is checkmate: the calculation is complete.")
    elif not quiet:
        if pending:
            when = f"after {pending['after']}, " if pending["after"] else ""
            say.append(f"B is not a good place to stop: {when}{pending['side']} still has {pending['move']} "
                       f"(a capture or check). Keep calculating until the position is quiet.")
        else:
            say.append("B is not a good place to stop: the king is in check. Keep calculating.")
    else:
        say.append("B is quiet (no captures or checks pending), so it is a sensible place to stop and judge.")
    mine_steps = [s for s in steps if s["mine"]]
    if mine_steps:
        hard = min(mine_steps, key=lambda s: s["chosen_by"])
        if hard["chosen_by"] < 0.15:
            say.append(f"The hardest move of the line to see is {hard['move']} (move {hard['ply']}): "
                       f"at {rating}, {S.how_often(hard['chosen_by'])} play it.")
    return {"start_fen": fen, "end_fen": b.fen(), "calculating_side": me, "rating": rating,
            "steps": steps, "breaks_at": None if brk is None else brk + 1,
            "eval_a": fmt_cp(white(a_cp)), "eval_b": fmt_cp(white(b_cp)), "eval_perspective": "white",
            "b_quiet": quiet, "b_pending": pending, "after_b": after_b, "say": say}


# ============================================================================ human move prediction panel
def _own_post(path: str, body: dict, timeout: float = 30) -> dict | None:
    try:
        from .human import RATING_POOL
        body = {"pool": RATING_POOL, **body}               # the student ratings' scale (FIDE by default)
        req = urllib.request.Request(OWN_URL.rstrip("/") + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except Exception:  # noqa: BLE001
        return None


def human_panel(fen: str, rating: int = 1400, base: int = 600, inc: int = 0) -> dict:
    """How players of different strength play this position (CircleChess human model), with each move judged
    in words (no engine numbers), think times, and the chance of a mistake at the student's rating."""
    from .words import how_much_worse
    board = _board(fen)
    bands = sorted({max(600, rating - 400), rating, min(2800, rating + 400)})
    pol = {}
    for r_ in bands:
        # no clock: the real clock is not known here, and a made-up one (e.g. a full 10 minutes at move 41) is
        # a situation the model never saw in training, which distorts its prediction badly
        res = _own_post("/policy", {"fen": fen, "elo_self": r_, "elo_oppo": r_, "base": base, "inc": inc})
        if res and res.get("policy"):
            pol[r_] = res
    if not pol:
        return {"available": False, "note": "The CircleChess human model is not running."}
    evs = move_evals(board)
    best = evs[0]
    es = {e["uci"]: expected_score(e["cp"]) for e in evs}
    top = sorted(pol.get(rating, next(iter(pol.values())))["policy"].items(), key=lambda t: -t[1])[:6]
    if best["uci"] not in [u for u, _ in top]:
        top.append((best["uci"], pol.get(rating, {}).get("policy", {}).get(best["uci"], 0.0)))
    compare = None
    if rt().compare is not None:
        try:
            compare = rt().compare.predict(board, rating)
        except Exception:  # noqa: BLE001
            compare = None
    rows = []
    for uci, _ in top:
        loss = max(0.0, expected_score(best["cp"]) - es.get(uci, 0.0)) if uci in es else None
        quality = ("best" if uci == best["uci"] else how_much_worse(loss) if loss is not None else "not checked")
        own = pol.get(rating)
        rows.append({"move": board.san(chess.Move.from_uci(uci)), "uci": uci, "quality": quality,
                     "by_rating": {str(r_): round(pol[r_]["policy"].get(uci, 0.0), 4) for r_ in pol},
                     "think_s": (own or {}).get("think_time_by_move_s", {}).get(uci),
                     "maia": round(compare.get(uci, 0.0), 4) if compare else None})
    risk = _own_post("/mistake", {"fen": fen, "rating": rating, "base": base, "inc": inc}, timeout=60)
    own = pol.get(rating) or {}
    p_good = sum(p for u, p in own.get("policy", {}).items() if u in es and expected_score(best["cp"]) - es[u] <= 0.03)
    return {"available": True, "model": getattr(rt().predictor, "name", "CircleChess"), "rating": rating,
            "bands": [str(b) for b in pol], "rows": rows,
            "p_good_move": round(p_good, 4),
            "typical_think_s": own.get("expected_think_time_s"),
            "risk": ({"mistake": risk.get("p_mistake"), "blunder": risk.get("p_blunder")} if risk and "p_mistake" in risk else None),
            "compare_model": rt().compare.name if (rt().compare and compare) else None,
            "time_control": f"{base // 60}+{inc}"}


# ============================================================================ why a move fails (instructive labels)
MOTIF_WORDS = {"fork": "a fork", "pin": "a pin", "discovered attack": "a discovered attack", "back-rank": "a back-rank trick",
               "removal of the defender": "the removal of a defender", "checkmate": "mate"}


def failure_kind(fen: str, played_uci: str) -> dict | None:
    """Name the instructive reason a move fails, most specific first:
    move order (the move is in the best line, but later), ignoring the threat, allowing a tactic, leaving a piece
    unprotected, losing material, a positional mistake. 'student' never contains the better move; 'teacher' does."""
    from .tactics import _swing, mechanism
    board = _board(fen)
    played = chess.Move.from_uci(played_uci)
    san = board.san(played)
    evs = move_evals(board)
    best = evs[0]
    if best["uci"] == played_uci:
        return None
    me, opp = ("White", "Black") if board.turn else ("Black", "White")
    # 1. ignoring (the most important lesson when it applies) the opponent's threat
    from . import focus as FO
    th = FO.threat(board)
    if th and not FO.stops(board, played_uci, th):
        return {"kind": "ignores_threat", "label": "Ignores the threat",
                "student": f"This ignores {opp}'s threat. What does {opp} want to do?",
                "teacher": f"{san} ignores the threat {th['move']}" + (f" ({th['words']})" if th["words"] else "") + "."}
    # 2. move order: the same move appears later in the best line, for the same side
    b, order = board.copy(stack=False), []
    for k, s in enumerate(best.get("pv", [])[:6]):
        try:
            m = b.parse_san(s)
        except ValueError:
            break
        if k % 2 == 0:
            order.append(m)
        b.push(m)
    if any(m.from_square == played.from_square and m.to_square == played.to_square for m in order[1:]):
        first = " ".join(best["pv"][:2])
        return {"kind": "move_order", "label": "Move-order mistake",
                "student": f"Right idea, wrong move order: {san} is good, but not yet. Something has to happen first. What?",
                "teacher": f"Right idea, wrong order: first {first}, then {san} ({' '.join(best['pv'][:5])})."}
    after = board.copy(stack=False)
    after.push(played)
    reply = move_evals(after)[0] if not after.is_game_over() else None
    if reply:
        rm = chess.Move.from_uci(reply["uci"])
        mech = mechanism(after, rm)
        motif = next((MOTIF_WORDS[t] for t in mech["motifs"] if t in MOTIF_WORDS), None)
        lost = _swing(after, after.turn, [reply["san"], *reply.get("pv", [])[1:5]])
        # 3. allowing a tactic
        if motif and (lost >= 80 or reply["cp"] >= 90_000):
            return {"kind": "allows_tactic", "label": f"Allows {motif}",
                    "student": f"This allows {motif}. Look at {opp}'s checks, captures and threats.",
                    "teacher": f"{san} allows {motif}: {reply['san']} ({' '.join(reply.get('pv', [])[1:4])})."}
        # 4. a piece left unprotected / 5. material
        el, reason = classify_error(fen, played_uci, best["uci"])
        if el == "tactics":
            return {"kind": "hangs", "label": "Leaves a piece unprotected",
                    "student": f"Careful: {reason}. What can {opp} take?",
                    "teacher": f"{san}: {reason}; {opp} answers {reply['san']}."}
        if lost >= 80:
            return {"kind": "material", "label": "Loses material",
                    "student": f"This loses material. What can {opp} take, and what do you lose?",
                    "teacher": f"{san} loses material: {' '.join([reply['san'], *reply.get('pv', [])[1:4]])}."}
        # 6. a winning position thrown away: into a loss, or into a draw (without losing material)
        best_es = expected_score(best["cp"])
        played_es = 1 - expected_score(reply["cp"])
        if best_es >= 0.8 and played_es < 0.35:
            return {"kind": "throws_win", "label": "Turns a win into a loss",
                    "student": f"Careful: this turns a winning position into a losing one. What can {opp} do now?",
                    "teacher": f"{san} turns the win into a loss: {opp} answers {reply['san']} "
                               f"({' '.join(reply.get('pv', [])[1:4])}); {best['san']} was winning."}
        # 6b. the same plan, but the opponent gets time for the move that saves them (or we waste one): found by
        # taking each move of the line back
        from . import explain as X
        try:
            am = X.added_moves(board, played_uci, best["uci"], given=[reply["san"], *reply.get("pv", [])[1:]])
        except Exception:  # noqa: BLE001
            am = None
        if am:
            k = am["key"]
            label = (f"Gives {opp} time to defend" if k["by"] == opp else "Costs a move")
            short = (f"{'You are still better, but this' if played_es >= 0.6 else 'This'} gives {opp} time to defend. "
                     f"Is there an order that gives {opp} no time?" if k["by"] == opp else
                     f"This leads to a line where you have to spend a move you would rather not. Is there a better order?")
            return {"kind": "gives_time", "label": label, "student": short, "explain": X.added_moves_words(am, True),
                    "teacher": X.added_moves_words(am, False), "still_better": played_es >= 0.6,
                    "added": {"move": k["move"], "by": k["by"], "line": am["line"], "without": k["without"],
                              "blow": k["blow"]}}
        if best_es >= 0.8 and played_es < 0.65:
            return {"kind": "lets_win_slip", "label": "Lets the win slip",
                    "student": "This lets the win slip: nothing is lost, but the win is gone. Is there a more forceful move?",
                    "teacher": f"{san} lets the win slip; {best['san']} keeps it ({' '.join(best.get('pv', [])[:4])})."}
        # 7. positional: said concretely - what it lets the opponent do, or what it leaves undone of our plan
        try:
            pw = X.mistake_words(board, played_uci, best["uci"], still_better=played_es >= 0.6)
        except Exception:  # noqa: BLE001
            pw = None
        if pw:
            return pw
        rline = " ".join([san, reply["san"]])
        if played_es >= 0.6:                          # still better: the lesson is the bigger advantage missed
            return {"kind": "misses_more", "label": "Misses a bigger advantage",
                    "student": f"You are still better after {san}, but there is something stronger. "
                               f"Look for a move that gives {opp} fewer choices.",
                    "teacher": f"{san} keeps an advantage, but {best['san']} is stronger ({' '.join(best.get('pv', [])[:4])})."}
        if el == "calculation":                       # no structural reason: the reply itself is the lesson
            cont = " ".join([reply["san"], *reply.get("pv", [])[1:3]])
            student = (f"After {san}, {opp} plays {cont}, and {opp} is the one making progress. "
                       "Play it through: which of your pieces or squares does it hurt?")
        else:
            student = (f"After {rline}, {reason[0].lower() + reason[1:]}. "
                       "Can you find a move that keeps that from happening?")
        return {"kind": "positional", "label": "Gives something away", "student": student,
                "teacher": f"{san}: {reason} ({TITLES.get(el, el)})."}
    return None
