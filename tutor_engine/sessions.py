"""Tutor sessions: the live teacher, for a student working alone (part of the CircleChess tutor engine).

The same engine as the teacher panel (CircleChess human model + evaluator + thinking frameworks), but the server
keeps the answers. The student's page only ever receives:
  * the question being asked, and nudges (questions first, then hints) when they are due
  * the reaction to a move ("Correct!", "Let's check e5: what can your opponent do now?")
  * after a wrong move, on request: what the opponent does (the refutation, to play through)
  * the solution and the explanation - only once the move is found, or the student asks for it
No evaluations, percentages or engine terms are sent.
"""
from __future__ import annotations

import json
import re
import time
import uuid

import chess

from teacher_engine import db
from teacher_engine import live

SCHEMA = """CREATE TABLE IF NOT EXISTS tutor_sessions (
  id TEXT PRIMARY KEY, fen TEXT, rating INTEGER, data TEXT, nudge INTEGER DEFAULT 0, attempts INTEGER DEFAULT 0,
  solved INTEGER DEFAULT 0, revealed INTEGER DEFAULT 0, created REAL)"""
NAMES = {chess.WHITE: "White", chess.BLACK: "Black"}
TEACHER_ONLY = {"How to teach it", "What your students will probably play"}


def _ensure():
    db.conn().execute(SCHEMA)


def _load(sid: str) -> dict:
    _ensure()
    row = db.one("SELECT * FROM tutor_sessions WHERE id = ?", (sid,))
    if not row:
        raise ValueError("unknown session: start the position again")
    row["data"] = json.loads(row["data"])
    return row


def _save(sid: str, **fields):
    db.run(f"UPDATE tutor_sessions SET {', '.join(f'{k} = ?' for k in fields)} WHERE id = ?", (*fields.values(), sid))


def start(fen: str, rating: int = 1400, base: int = 600, prev_fen: str | None = None,
          last_move: str | None = None, student: str | None = None, course: dict | None = None) -> dict:
    """Begin practising a position. Returns only what the student may see.
    course: optional course position (from courses.position): its solution also counts as correct, its lesson is
    shown first, and the coach's own annotation is part of the explanation."""
    _ensure()
    board = live._board(fen)
    full = live.panel_full(fen, rating, prev_fen, last_move)
    ev = full["evaluation"]
    q = full.get("questions") or {}
    data = {
        "best_uci": ev["best_uci"], "best_san": ev["best_move"], "pv": ev.get("pv", []),
        "equally_good": ev.get("equally_good", []),
        "nudges": (full.get("nudges") or {}).get("steps", []),
        "explanation": [s for s in full.get("script", []) if s["title"] not in TEACHER_ONLY],
        "frameworks": q.get("frameworks", []),
        "rating": rating, "base": base, "student": student,
        "course": course,
    }
    sid = uuid.uuid4().hex[:16]
    db.run("INSERT INTO tutor_sessions (id, fen, rating, data, created) VALUES (?, ?, ?, ?, ?)",
           (sid, fen, rating, json.dumps(data), time.time()))
    me = NAMES[board.turn]
    first = opening_question(data["frameworks"])
    opening = [f"{me} to move. Find the best move."]
    if course and course.get("lesson"):
        opening.insert(0, f"Lesson: {course['lesson']}")
    n_moments = len(((course or {}).get("lines") or {}).get("moments") or [0]) if course else 1
    if n_moments > 1:
        opening.insert(1, f"This is a calculation puzzle: you will have to find {n_moments} moves, one at each "
                          "critical moment of the line.")
    if first:
        opening.append(first)
    return {"session": sid, "fen": fen, "to_move": me.lower(), "messages": opening, "moments": n_moments,
            "nudge_times": [s["after_s"] for s in data["nudges"]],
            "course": ({k: course[k] for k in ("course", "module", "index", "lesson", "theme", "total") if k in course}
                       if course else None)}


def opening_question(frameworks: list[dict]) -> str | None:
    """The first question should fit the position, not always be "is it urgent?":
    after an opponent's move: what did it change; when something is urgent: is it urgent; otherwise the first
    way of thinking the position calls for (the plan, the worst piece, the king in an endgame...)."""
    by = {fw["key"]: fw for fw in frameworks}
    if "changed" in by:
        return by["changed"]["questions"][0]["ask"]
    if "tempo" in by:                                   # zugzwang / one tempo decides: the move itself is the question
        return by["tempo"]["questions"][0]["ask"]
    urg = by.get("urgency")
    if urg and urg.get("urgent"):
        return urg["questions"][0]["ask"]
    rest = [fw for fw in frameworks if fw["key"] not in ("urgency", "candidates", "safety")]
    return rest[0]["questions"][0]["ask"] if rest else None


def heat(sid: str) -> dict:
    """'Show me where to look' in a session (counts as a hint)."""
    s = _load(sid)
    if _stage(s):
        return heat_map(_cur_fen(s))
    return heat_map(s["fen"], s["data"]["pv"])


def heat_map(fen: str, pv: list[str] | None = None) -> dict:
    """A heat map over the area where the action is (the squares the best line uses and their neighbours), spread
    out so it points to a region, not to one move."""
    board = chess.Board(fen)
    if pv is None:
        rep = live.move_evals(board)[0] if not board.is_game_over() else None
        pv = [rep["san"], *rep.get("pv", [])[1:4]] if rep else []
    weights = [0.0] * 64
    b = board.copy(stack=False)
    for k, san in enumerate(pv[:4]):
        try:
            m = b.parse_san(san)
        except ValueError:
            break
        w = 1.0 / (1 + k * 0.6)
        for sq in (m.from_square, m.to_square):
            for n in chess.SQUARES:
                d = chess.square_distance(sq, n)
                if d <= 1:
                    weights[n] += w * (1.0 if d == 0 else 0.45)
        b.push(m)
    top = max(weights) or 1.0
    heatmap = [round(4 * x / top, 2) if x / top >= 0.2 else 0 for x in weights]
    return {"heat": heatmap, "message": "The action is in the highlighted area. Which of your pieces can do something there?"}


def nudge(sid: str) -> dict:
    """The next nudge: a question first, hints later. Called when a nudge is due or the student asks for help."""
    s = _load(sid)
    steps = s["data"]["nudges"]
    if s["solved"] or s["revealed"]:
        return {"text": None, "done": True}
    if _stage(s):                                     # a later moment: the hint ladder for that position
        steps = [{"kind": "hint", "text": h["text"]} for h in live.hint_ladder(_cur_fen(s), s["rating"])["hints"]]
    i = s["nudge"]
    if i >= len(steps):
        return {"text": "That was the last hint. Try a move, or ask for the solution.", "done": True}
    st = steps[i]
    _save(sid, nudge=i + 1)
    out = {"kind": st["kind"], "text": st["text"], "framework": st.get("framework"),
           "left": len(steps) - i - 1, "done": i + 1 >= len(steps)}
    if st.get("action"):
        out["action"] = st["action"]                     # e.g. show the position with the opponent to move
    return out


def move(sid: str, move_: str, seconds: float | None = None) -> dict:
    s = _load(sid)
    if s["solved"] or s["revealed"]:
        raise ValueError("this position is finished: continue or start a new one")
    if _stage(s):
        return _move_later(sid, s, move_, seconds)
    r = live.respond(s["fen"], s["rating"], move_, seconds, s["nudge"])
    course = s["data"].get("course") or {}
    good = r["verdict"] in ("best", "good") or (course.get("solution_uci") and r["uci"] == course["solution_uci"])
    if good and r["uci"] != course.get("solution_uci") and _course_refutes(s, r["uci"]):
        good = False                                  # the author's own line shows this move fails
        refuted = True
    else:
        refuted = False
    attempts = s["attempts"] + 1
    if good and len(_moments(s)) > 1:
        _save(sid, attempts=attempts)
        s["attempts"] = attempts
        return _next_moment(sid, s, 0, r["move"], r["uci"] == _course_lines(s)["main"][0]["uci"])
    if good:
        _save(sid, solved=1, attempts=attempts)
        _record(s, "solved" if s["nudge"] == 0 else "solved with hints", attempts, seconds)
        return {"correct": True, "move": r["move"],
                "message": ("Correct!" if r["verdict"] == "best" else f"Good: {r['move']} works too."),
                "also_good": [m for m in s["data"]["equally_good"] if m != r["move"]][:3],
                **_finished(s, r["move"])}
    _save(sid, attempts=attempts)
    fk = r.get("failure")
    if refuted and not fk:                            # the engine liked it; the course shows why it fails
        fk = {"label": "Looks fine, but fails",
              "student": f"{r['move']} looks like it works, but it does not. Play it through: what does "
                         f"{NAMES[not chess.Board(s['fen']).turn]} do now?"}
    msg = fk["student"] if fk else r["say_to_student"]
    if attempts >= 2 and s["nudge"] < len(s["data"]["nudges"]):
        msg += " Would you like a hint?"
    in_course = r["uci"] in (_course_lines(s).get("tries") or {})
    return {"correct": False, "move": r["move"], "message": msg, "label": fk["label"] if fk else None,
            "close": r["verdict"] == "inaccuracy",
            "can_show_why": in_course or bool((r.get("what_it_allows") or {}).get("refutation")),
            "attempts": attempts}


def _consequence(board: chess.Board, played: chess.Move, best_es: float) -> dict:
    """Play the opponent's best answer to `played` until its point shows, and name it:
    mate, material lost, perpetual check / repetition, the win gone, or simply a worse position.
    Returns the line (SAN, cut where the point is visible, at most 10 half-moves) and the consequence."""
    from teacher_engine.evaluator import expected_score
    from teacher_engine.focus import material_words
    from teacher_engine.tactics import _mat
    me = board.turn
    after = board.copy(stack=False)
    after.push(played)
    if after.is_game_over():
        return {"line": [], "kind": "over"}
    rep = live.move_evals(after)[0]
    played_es = 1 - expected_score(rep["cp"])                     # the student's view after their move
    pv = [rep["san"], *rep.get("pv", [])[1:10]]
    b, base_mat = after.copy(stack=False), _mat(after, me)
    losses, checks_in_row, max_checks, seen, sans = [], 0, 0, {after.board_fen() + str(after.turn)}, []
    repeated_at = None
    for k, san in enumerate(pv):
        try:
            m = b.parse_san(san)
        except ValueError:
            break
        by_opp = b.turn != me
        gives_check = b.gives_check(m)
        b.push(m)
        sans.append(san)
        losses.append(base_mat - _mat(b, me))
        if by_opp:
            checks_in_row = checks_in_row + 1 if gives_check else 0
            max_checks = max(max_checks, checks_in_row)
        key = b.board_fen() + str(b.turn)
        if key in seen and repeated_at is None:
            repeated_at = k
        seen.add(key)
        if b.is_checkmate():
            return {"line": sans, "kind": "mate"}
        if repeated_at is not None:
            break
    mate_against = rep["cp"] >= 90_000
    if mate_against:
        return {"line": sans, "kind": "mate"}
    final = losses[-1] if losses else 0
    if final >= 80:                                            # cut where the loss has (nearly) happened
        cut = next(i for i, l in enumerate(losses) if l >= final - 50)
        return {"line": sans[: min(len(sans), cut + 2)], "kind": "material", "words": material_words(final)}
    won_before = best_es >= 0.8
    # who stands better at the end decides what the checks mean: a run of checks is a perpetual only when the
    # position is level; when the opponent is winning, the checks are how they win
    if played_es < 0.35:
        return {"line": sans[:8], "kind": "lost", "was_winning": won_before}
    if (repeated_at is not None or max_checks >= 3) and played_es <= 0.65:
        return {"line": sans[: (repeated_at + 1) if repeated_at is not None else min(len(sans), 8)],
                "kind": "perpetual", "win_gone": won_before}
    if won_before and played_es < 0.65:
        return {"line": sans[:6], "kind": "win_gone"}
    return {"line": sans[:6], "kind": "worse"}


def _next_moment(sid: str, s: dict, k: int, played: str, exact: bool) -> dict:
    """Moment k was found: play the course line on to moment k+1 (the opponent's replies and any moves in between),
    or finish the puzzle after the last moment."""
    moments, main = _moments(s), _course_lines(s)["main"]
    board = chess.Board(_cur_fen(s))
    me = NAMES[board.turn]
    course_san = main[moments[k]]["san"]
    head = "Correct!" if exact else f"{played} works too, but we follow the course line: {course_san}."
    if k + 1 >= len(moments):                        # the last moment: the puzzle is solved
        _save(sid, solved=1)
        _record(s, "solved" if s["nudge"] == 0 else "solved with hints", s["attempts"], None)
        return {"correct": True, "move": course_san, "message": f"{head} You found all {len(moments)} critical moves.",
                "also_good": [], "moment": k + 1, "moments": len(moments), **_finished(s, main[0]["san"])}
    seg = main[moments[k]: moments[k + 1]]
    for x in seg:
        board.push_uci(x["uci"])
    replies = " ".join(x["san"] for x in seg[1:])
    _set_stage(sid, s, k + 1)
    return {"correct": True, "continue": True, "move": course_san, "moment": k + 2, "moments": len(moments),
            "segment": [x["uci"] for x in seg], "segment_san": [x["san"] for x in seg], "fen": board.fen(),
            "message": f"{head} The line goes on: {replies}. Critical moment {k + 2} of {len(moments)}: "
                       f"{me} to move again. Find the best move."}


def _move_later(sid: str, s: dict, move_: str, seconds: float | None) -> dict:
    """A move at a later critical moment: the course move (or the engine's best) moves the puzzle on."""
    k = _stage(s)
    fen = _cur_fen(s)
    target = _course_lines(s)["main"][_moments(s)[k]]
    r = live.respond(fen, s["rating"], move_, seconds, s["nudge"])
    attempts = s["attempts"] + 1
    _save(sid, attempts=attempts)
    s["attempts"] = attempts
    if r["uci"] == target["uci"] or r["verdict"] == "best":
        return _next_moment(sid, s, k, r["move"], r["uci"] == target["uci"])
    fk = r.get("failure")
    msg = fk["student"] if fk else r["say_to_student"]
    if r["verdict"] == "good":                        # fine, but not the one clearly best move of this moment
        msg = f"{r['move']} is playable, but there is a stronger move here: this is a critical moment. Look again."
    return {"correct": False, "move": r["move"], "message": msg, "label": fk["label"] if fk else None,
            "close": r["verdict"] in ("good", "inaccuracy"),
            "can_show_why": bool((r.get("what_it_allows") or {}).get("refutation")), "attempts": attempts}


def why_not(sid: str, move_: str) -> dict:
    """After a wrong move in a session: what the opponent does now (never the best move)."""
    s = _load(sid)
    if _stage(s):
        return {**consequence(_cur_fen(s), s["rating"], move_), "source": "engine"}
    board = chess.Board(s["fen"])
    try:
        uci = chess.Move.from_uci(move_).uci() if chess.Move.from_uci(move_) in board.legal_moves else board.parse_san(move_).uci()
    except ValueError:
        uci = board.parse_san(move_).uci()
    tried = (_course_lines(s).get("tries") or {}).get(uci)
    if tried and len(tried) > 1:                      # the author analysed this move: show the author's line
        notes = _notes(tried)
        opp = NAMES[not board.turn]
        text = " ".join(n["text"] for n in notes) if notes else None
        line = [x["san"] for x in tried[1:]]
        return {"move": tried[0]["san"], "line": line, "label": "From the course",
                "consequence": "course", "source": "course", "notes": notes, "added": None,
                "message": text or f"After {tried[0]['san']}, {opp} answers {' '.join(line)}. Go back and look again."}
    return {**consequence(s["fen"], s["rating"], move_), "source": "engine"}


def consequence(fen: str, rating: int, move_: str) -> dict:
    """What a wrong move allows: the opponent's answer, played until its point is visible (a line for the board),
    and the consequence in words."""
    from teacher_engine.evaluator import expected_score
    r = live.respond(fen, rating, move_)
    board = chess.Board(fen)
    played = board.parse_san(r["move"])
    me, opp = NAMES[board.turn], NAMES[not board.turn]
    best_es = expected_score(live.move_evals(board)[0]["cp"])
    c = _consequence(board, played, best_es)
    line = c["line"]
    fk = r.get("failure") or {}
    shown = " ".join(line)
    if fk.get("kind") == "gives_time":                        # the same plan, but the opponent gets the saving move in
        msg = fk["explain"]
        line = fk["added"]["line"][1:]
    elif fk.get("kind") == "move_order":                        # show the problem with the order, not the right order
        msg = (f"Played now, {r['move']} runs into {shown}" if line else f"{r['move']} comes too early") + \
              f". The idea is right: find what {me} has to do first."
    elif c["kind"] == "mate":
        msg = f"After {r['move']}, {opp} mates: {shown}. Go back and look for {opp}'s checks first."
    elif c["kind"] == "material":
        msg = f"After {r['move']}, {opp} plays {shown}, winning {c['words'].replace('winning ', '')}. Go back and look again."
    elif c["kind"] == "lost":
        msg = (f"After {r['move']}, {opp} plays {shown}, and now {opp} is winning"
               + (": a winning position has become a lost one." if c.get("was_winning") else ".")
               + f" Go back and look at {opp}'s checks before you choose.")
    elif c["kind"] == "perpetual":
        msg = (f"After {r['move']}, {opp} keeps giving check ({shown}) and you cannot escape: it is a draw by "
               f"perpetual check" + (", so the win is gone. Go back and find a move that keeps it." if c.get("win_gone")
                                     else ". Go back and look again."))
    elif c["kind"] == "win_gone":
        msg = (f"After {r['move']}, {opp} answers {shown} and holds: the win is gone. "
               "Go back and find a more forceful move.")
    elif line:
        after = board.copy(stack=False)
        after.push(played)
        still = 1 - expected_score(live.move_evals(after)[0]["cp"])
        msg = (f"After {r['move']}, {opp} answers {shown}. You are still better, but less than you could be: "
               "go back and look for the stronger move." if still >= 0.6 else
               f"After {r['move']}, {opp} answers {shown}, and {opp} has the easier game now. Go back and look again.")
    else:
        msg = f"{r['move']} is not the best here. Look again."
    label = fk.get("label")
    if fk.get("kind") == "gives_time":                        # after the line is shown, the move can be named
        a = fk["added"]
        label = f"Gives {a['by']} time for {a['move']}" if a["by"] == opp else f"Costs a move ({a['move']})"
    return {"move": r["move"], "line": line, "label": label, "consequence": c["kind"], "message": msg,
            "added": fk.get("added")}


def solution(sid: str) -> dict:
    s = _load(sid)
    _save(sid, revealed=1)
    _record(s, "shown the answer", s["attempts"], None)
    if len(_moments(s)) > 1:                          # a calculation puzzle: the move of this moment, then the line
        k, main = _stage(s), _course_lines(s)["main"]
        t = main[_moments(s)[k]]
        return {"move": t["san"], "uci": t["uci"], "fen": _cur_fen(s),
                "message": f"The move at critical moment {k + 1} of {len(_moments(s))} is {t['san']}.",
                **_finished(s, main[0]["san"])}
    return {"move": s["data"]["best_san"], "uci": s["data"]["best_uci"],
            "message": f"The best move is {s['data']['best_san']}.", **_finished(s, s["data"]["best_san"])}


def _lower_first(words: str) -> str:
    """'The position is equal.' -> 'the position is equal'; names keep their capital ('White is winning')."""
    words = words.rstrip(".")
    return words if words.split(" ")[0] in ("White", "Black") else words[0].lower() + words[1:]


def _clarity(board: chess.Board, first: chess.Move, given: list[str] | None = None) -> dict:
    """The right move, played on until its point is clear: mate, a pawn that promotes, material won (once the
    captures are over), or - when nothing is won - the position after a few moves, judged in words.
    Returns the line (SAN, starting with `first`, at most 12 half-moves) and the point."""
    from teacher_engine.evaluator import expected_score
    from teacher_engine.focus import material_words
    from teacher_engine.script import eval_words
    from teacher_engine.tactics import _mat
    me = board.turn
    b = board.copy(stack=False)
    sans, gains, promo_at = [b.san(first)], [], None
    base = _mat(b, me)
    b.push(first)
    gains.append(_mat(b, me) - base)
    if first.promotion:
        promo_at = 0
    if b.is_checkmate():
        return {"line": sans, "point": "and it is mate"}
    if not b.is_game_over():
        if given is not None:                           # the author's line (a course PGN), not the engine's
            follow = list(given[:11])
        else:
            rep = live.move_evals(b)[0]
            follow = [rep["san"], *rep.get("pv", [])[1:11]]
        for san in follow:
            try:
                m = b.parse_san(san)
            except ValueError:
                break
            if m.promotion and b.turn == me and promo_at is None:
                promo_at = len(sans)
            sans.append(san)
            b.push(m)
            gains.append(_mat(b, me) - base)
            if b.is_checkmate():
                return {"line": sans, "point": "and it is mate"}
    quiet_first = not (board.is_capture(first) or board.gives_check(first) or first.promotion)
    if quiet_first and max(gains[:4]) < 80 and promo_at is None:
        # a quiet move (prophylaxis, improving a piece): its idea is the position a few moves later, not a
        # long exchange far down the line
        bb = board.copy(stack=False)
        for san in sans[:4]:
            bb.push_san(san)
        if bb.is_game_over():
            return {"line": sans[:4], "point": "and the game is decided"}
        cp, _ = live.rt().evaluator.evaluate(bb)
        cp_white = cp if bb.turn else -cp
        words = eval_words(cp_white)
        return {"line": sans[:4], "point": "and then: " + _lower_first(words)}
    final = gains[-1]
    # cut where the gain is (nearly) complete and the next move is not a capture that changes it again
    cut = len(sans)
    for i, g in enumerate(gains):
        if g >= final - 50 and (i + 1 >= len(sans) or "x" not in sans[i + 1]):
            cut = i + 1
            break
    if promo_at is not None and promo_at + 1 <= len(sans):
        cut = max(cut, promo_at + 1)
        point = "and the pawn promotes"
    elif final >= 80:
        cut = max(cut, 2)
        point = material_words(final)
    else:
        cut = min(len(sans), max(cut, 5))
        bb = board.copy(stack=False)
        for san in sans[:cut]:
            bb.push_san(san)
        if bb.is_game_over():
            point = "and the game is decided"
        else:
            cp, _ = live.rt().evaluator.evaluate(bb)
            cp_white = cp if bb.turn else -cp
            point = "and then: " + _lower_first(eval_words(cp_white))
        return {"line": sans[:cut], "point": point}
    # something is won (a promotion, material): it is clear only once the other side's checks and captures are over
    line, ended = _until_quiet(board, sans[:cut], me)
    if ended == "mate":
        return {"line": line, "point": "and it is mate"}
    if ended == "checks":
        point += f", and {NAMES[not me]} runs out of checks"
    elif ended == "captures" and promo_at is None:
        bb = board.copy(stack=False)
        for san in line:
            bb.push_san(san)
        gain = _mat(bb, me) - base
        point = material_words(gain) if gain >= 80 else "and then: the material is level again"
    return {"line": line, "point": point}


def _until_quiet(board: chess.Board, line: list[str], me: chess.Color, limit: int = 20) -> tuple[list[str], str | None]:
    """Continue `line` while the other side still has forcing moves (checks, captures), so that a promotion or a
    material win is shown to hold. Returns the longer line and what happened on the way: 'mate', 'checks',
    'captures' or None (nothing forcing was left)."""
    b = board.copy(stack=False)
    for san in line:
        b.push_san(san)
    line, ended = list(line), None
    while len(line) < limit and not b.is_game_over():
        if b.turn == me and not b.is_check():
            break                                       # our move, nothing to answer: the point stands
        evs = live.move_evals(b)
        m = chess.Move.from_uci(evs[0]["uci"])
        if b.turn != me:
            if not (b.gives_check(m) or b.is_capture(m)):
                # a quiet best move; but a queen's checks are the question every student asks ("can they give
                # perpetual?"), so show the strongest check and how the checks end
                checks = [e for e in evs if b.gives_check(chess.Move.from_uci(e["uci"]))] if b.pieces(chess.QUEEN, not me) else []
                if not checks:
                    break                               # the other side has nothing forcing left
                m = chess.Move.from_uci(checks[0]["uci"])
            forcing_check, forcing_take = b.gives_check(m), b.is_capture(m)
            ended = "checks" if forcing_check else (ended or "captures")
        line.append(b.san(m))
        b.push(m)
        if b.is_checkmate():
            return line, "mate"
        if b.turn == me and not b.is_game_over():       # our answer to the forcing move
            rep = live.move_evals(b)[0]
            m = chess.Move.from_uci(rep["uci"])
            line.append(b.san(m))
            b.push(m)
            if b.is_checkmate():
                return line, "mate"
    return line, ended


def _course_lines(s: dict) -> dict:
    return ((s["data"].get("course") or {}).get("lines")) or {}


def _moments(s: dict) -> list[int]:
    """Plies into the course's main line where the student has to find the move (0 = the first move)."""
    lines = _course_lines(s)
    return (lines.get("moments") or [0]) if lines.get("main") else [0]


def _stage(s: dict) -> int:
    return s["data"].get("stage", 0)


def _cur_fen(s: dict) -> str:
    """The position the student is solving now: the question, or a later critical moment of the course line."""
    k = _stage(s)
    if not k:
        return s["fen"]
    b = chess.Board(s["fen"])
    for x in _course_lines(s)["main"][: _moments(s)[k]]:
        b.push_uci(x["uci"])
    return b.fen()


def _set_stage(sid: str, s: dict, k: int):
    s["data"]["stage"] = k
    _save(sid, data=json.dumps(s["data"]), nudge=0)


def _line_end(fen: str, items: list[dict]) -> chess.Board | None:
    b = chess.Board(fen)
    try:
        for x in items:
            b.push_uci(x["uci"])
    except ValueError:
        return None
    return b


def _course_refutes(s: dict, uci: str) -> bool:
    """The author analysed this move in a side line, and the line ends clearly worse for the student than the main
    line: mate against them, or a position the engine judges much worse. Beats a shallow engine "good" (e.g. a pawn
    race the engine does not see to the end)."""
    from teacher_engine.evaluator import expected_score
    lines = _course_lines(s)
    tried, main = (lines.get("tries") or {}).get(uci), lines.get("main")
    if not tried or not main:
        return False
    me = chess.Board(s["fen"]).turn
    end_t, end_m = _line_end(s["fen"], tried), _line_end(s["fen"], main)
    if end_t is None or end_m is None:
        return False
    if end_t.is_checkmate():
        return end_t.turn == me
    def es(b):
        if b.is_game_over():
            o = b.outcome()
            return 0.5 if o.winner is None else (1.0 if o.winner == me else 0.0)
        v = expected_score(live.move_evals(b)[0]["cp"])
        return v if b.turn == me else 1 - v
    return es(end_t) <= es(end_m) - 0.15


def _notes(items: list[dict]) -> list[dict]:
    return [{"ply": i, "san": x["san"], "text": x["comment"]} for i, x in enumerate(items) if x.get("comment")]


def _course_line(board: chess.Board, items: list[dict]) -> dict:
    """A line from the course PGN, played the same way as an engine line: the point worked out on it, the engine
    only continuing where the author stopped before the point was clear. Keeps the author's comments."""
    sans = [x["san"] for x in items]
    first = board.parse_san(sans[0])
    c = _clarity(board, first, given=sans[1:])
    longer = len(c["line"]) > len(sans)
    line = c["line"] if longer or len(c["line"]) >= len(sans) else sans     # never cut the author's line short
    point = c["point"]
    if line is sans and len(c["line"]) < len(sans):  # the point was judged earlier in the line: judge where it ends
        from teacher_engine.script import eval_words
        end = board.copy(stack=False)
        for x in sans:
            end.push_san(x)
        if end.is_checkmate():
            point = "and it is mate"
        elif end.is_game_over():
            point = "and it is a draw"
        else:
            cp, _ = live.rt().evaluator.evaluate(end)
            point = "and then: " + _lower_first(eval_words(cp if end.turn else -cp))
    return {"line": line, "point": point, "notes": _notes(items),
            "source": "course, then engine" if longer else "course"}


def _finished(s: dict, played: str) -> dict:
    """Once solved (or revealed): the explanation, and how the game continues."""
    d = s["data"]
    board = chess.Board(s["fen"])
    nxt = None
    main = _course_lines(s).get("main") or []
    on_main = bool(main) and main[0]["san"] == played
    try:
        m = board.parse_san(played)
        board.push(m)
        if not board.is_game_over():
            reply = ({"san": main[1]["san"], "uci": main[1]["uci"]} if on_main and len(main) > 1
                     else live.move_evals(board)[0])
            after = board.copy()
            after.push(chess.Move.from_uci(reply["uci"]))
            nxt = {"reply": reply["san"], "reply_uci": reply["uci"], "fen_after_move": board.fen(),
                   "fen": after.fen(), "prev_fen": board.fen()}
    except ValueError:
        pass
    lesson = [fw["name"] for fw in d["frameworks"] if fw["key"] not in ("urgency",)][:3]
    explanation = list(d["explanation"])
    course = d.get("course") or {}
    if course.get("comment"):
        explanation.insert(0, {"title": "Coach's note", "text": course["comment"]})
    idea = None
    try:
        b0 = chess.Board(s["fen"])
        if on_main:                                     # the author's own line, with the author's notes
            idea = _course_line(b0, main)
        else:
            idea = {**_clarity(b0, b0.parse_san(played)), "source": "engine"}   # until its point is clear
    except Exception:  # noqa: BLE001
        idea = None
    return {"explanation": explanation, "lesson": lesson, "next": nxt, "idea": idea,
            "course": {k: course[k] for k in ("course", "module", "index", "total") if k in course} or None}


def _record(s: dict, result: str, attempts: int, seconds: float | None):
    """Student progress: one row per finished position (only when the session belongs to a student)."""
    d = s["data"]
    if not d.get("student"):
        return
    from . import students
    c = d.get("course") or {}
    students.record(d["student"], s["fen"], result, attempts, s["nudge"], seconds,
                    c.get("course"), c.get("module"), c.get("index"), c.get("theme"))


# ============================================================================ walk me through a position
_SAN = re.compile(r"(?<![\w-])(O-O-O|O-O|[KQRBN]?[a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?[+#]?)(?![\w])")
_ON = re.compile(r"\bon ([a-h][1-8](?:(?:, | and )[a-h][1-8])*)")


def board_marks(fen: str, text: str) -> dict:
    """Draw an answer on the board: the moves it names become arrows (ours blue, the opponent's red) and the squares
    it names ("the bishop on c1", "holes on f6, h6") are highlighted. Text in brackets (lines) is left out, and so
    is everything after "answers"/"continues", so only the moves the sentence is about are drawn."""
    board = chess.Board(fen)
    opp = board.copy(stack=False)
    if not opp.is_check():
        opp.push(chess.Move.null())
    main = re.sub(r"\([^)]*\)", "", text)
    main = re.split(r"\b(?:answers|continues|follows)\b", main)[0]
    arrows, seen = [], set()
    for tok in _SAN.findall(main):
        for b, kind in ((board, "move"), (opp, "bad")):
            try:
                m = b.parse_san(tok)
            except ValueError:
                continue
            if m.uci() not in seen:
                seen.add(m.uci())
                arrows.append([chess.square_name(m.from_square), chess.square_name(m.to_square), kind])
            break
        if len(arrows) >= 4:
            break
    squares = []
    for grp in _ON.findall(text):
        squares += re.findall(r"[a-h][1-8]", grp)
    return {"arrows": arrows, "highlight": sorted(set(squares))[:8]}


def tour(sid: str, step: int, reveal: bool = False) -> dict:
    """Walk through the position one way of thinking at a time. The answer is sent only when asked for
    (reveal=True). Frameworks that name the best move come last."""
    s = _load(sid)
    fws = sorted(s["data"]["frameworks"], key=lambda f: f["key"] in ("candidates", "safety"))
    steps = [(fw, q) for fw in fws for q in fw["questions"][:1]]
    if step >= len(steps):
        return {"done": True, "total": len(steps), "text": "Now you have looked at the position from every side. Find the move!"}
    fw, q = steps[step]
    out = {"done": False, "step": step, "total": len(steps), "framework": fw["name"], "purpose": fw["purpose"],
           "question": q["ask"], "action": q.get("action")}
    if reveal:
        out["answer"] = q["answer"]
        out["follow_up"] = q.get("follow_up")
        out["show"] = board_marks(s["fen"], q["answer"])        # the answer, drawn on the board
    return out


# ============================================================================ walk me through a game
WALK_SCHEMA = "CREATE TABLE IF NOT EXISTS tutor_walks (id TEXT PRIMARY KEY, data TEXT, created REAL)"
LABELS = {"played move lost ground": "a turning point of the game",
          "hidden opportunity": "a moment with a hidden chance",
          "tempting mistake": "a moment with a tempting mistake",
          "strategic transformation": "a moment where the position changes character",
          "expertise gap": "a decision stronger players make differently",
          "human–engine disagreement": "a moment where the natural move is not the best"}
REAL = {"played move lost ground", "hidden opportunity", "tempting mistake"}


def walk_game(pgn: str, rating: int = 1400, side: str = "both", max_moments: int = 6) -> dict:
    """Play through a game and stop at its key moments. Only the moves and where to stop are sent; what was best
    at each stop stays on the server until the student has tried."""
    import hashlib
    import io

    import chess.pgn

    from teacher_engine.teach import detect
    db.conn().execute(WALK_SCHEMA)
    game = chess.pgn.read_game(io.StringIO(pgn))
    if game is None:
        raise ValueError("no game found in the PGN")
    board = game.board()
    start_fen = board.fen()
    moves = []
    for node in game.mainline():
        san = board.san(node.move)
        before = board.fen()
        board.push(node.move)
        moves.append({"san": san, "uci": node.move.uci(), "fen": board.fen(), "fen_before": before})
    key = hashlib.sha1(f"{pgn}|{side}|{max_moments}".encode()).hexdigest()
    det = db.cached("walk_detect", key, rating, lambda: detect(pgn, rating, side, max_moments, max_plies=160))
    # stop only where something really happens: a move that lost ground, a hidden chance, a tempting mistake;
    # the first moves are skipped unless the move played there actually went wrong
    real = [m for m in det["moments"]
            if (m["played_loss"] >= 0.05 or REAL & set(m["detectors"])) and (m["ply"] >= 8 or m["played_loss"] >= 0.08)]
    stops = []
    for m in real or det["moments"][:2]:
        order = ["played move lost ground", "hidden opportunity", "tempting mistake", "human–engine disagreement",
                 "strategic transformation", "expertise gap"]
        labels = [LABELS[d] for d in order if d in m["detectors"]]
        stops.append({"ply": m["ply"], "move_number": m["move_number"], "side": m["side"].capitalize(),
                      "label": labels[0] if labels else "a key moment",
                      "_played": m["played"], "_played_loss": m["played_loss"], "_best": m["best"],
                      "_comment": m.get("original_comment")})
    wid = uuid.uuid4().hex[:16]
    db.run("INSERT INTO tutor_walks (id, data, created) VALUES (?, ?, ?)",
           (wid, json.dumps({"stops": stops, "rating": rating}), time.time()))
    h = det["headers"]
    return {"walk": wid, "white": h.get("White", "?"), "black": h.get("Black", "?"), "result": h.get("Result", "*"),
            "event": h.get("Event"), "start_fen": start_fen, "moves": moves,
            "stops": [{k: v for k, v in st.items() if not k.startswith("_")} for st in stops]}


def walk_reveal(wid: str, index: int) -> dict:
    """After the student has tried a key moment: what was played in the game, and how good it was."""
    from teacher_engine.words import how_much_worse
    db.conn().execute(WALK_SCHEMA)
    row = db.one("SELECT data FROM tutor_walks WHERE id = ?", (wid,))
    if not row:
        raise ValueError("unknown walkthrough")
    st = json.loads(row["data"])["stops"][index]
    played, best, loss = st["_played"], st["_best"], st["_played_loss"]
    if played == best or loss <= 0.005:
        verdict = f"In the game, {st['side']} played {played}: the best move."
    else:
        verdict = (f"In the game, {st['side']} played {played}, which was {how_much_worse(loss)} than {best}."
                   if loss > 0.03 else f"In the game, {st['side']} played {played}: also a good move ({best} was best).")
    return {"played": played, "best": best, "message": verdict, "comment": st.get("_comment")}


# ============================================================================ after solving: the best defence
def defences(sid: str, k: int = 3) -> dict:
    """Once the position is solved (or the answer shown): the opponent's best defences against the solution, and how
    each one is met - played until the point is clear. Also the reply most players would choose, if different."""
    s = _load(sid)
    if not (s["solved"] or s["revealed"]):
        raise ValueError("find the move first: the defences come after the solution")
    lines = _course_lines(s)
    main = lines.get("main") or []
    sol = main[0]["uci"] if main else s["data"]["best_uci"]
    out = defences_after(s["fen"], s["rating"], sol, k)
    for d in out["defences"]:
        d["source"] = "engine"
    if not main:
        return out
    board = chess.Board(s["fen"])
    board.push(chess.Move.from_uci(sol))
    course = []
    for items in [main[1:], *(lines.get("replies") or [])[1:]]:     # the author's main reply, then the side lines
        if not items:
            continue
        b2 = board.copy(stack=False)
        b2.push(chess.Move.from_uci(items[0]["uci"]))
        if len(items) > 1 and not b2.is_game_over():
            c = _course_line(b2, items[1:])
            line, point, src = [items[0]["san"], *c["line"]], c["point"], c["source"]
        else:
            line, point, src = [items[0]["san"]], "", "course"
        notes = _notes(items)
        course.append({"defence": items[0]["san"], "uci": items[0]["uci"],
                       "tag": "the course's main line" if not course else "a line from the course",
                       "line": line, "point": point, "chosen_by": None, "source": src, "notes": notes})
    seen = {d["uci"] for d in course}
    out["defences"] = course + [d for d in out["defences"] if d["uci"] not in seen]
    best = out["defences"][0]
    out["message"] = (f"{NAMES[not chess.Board(s['fen']).turn]}'s reply in the course is {best['defence']}: "
                      f"{' '.join(best['line'])}" + (f", {best['point']}." if best["point"] else "."))
    return out


def defences_after(fen: str, rating: int, move_: str | None = None, k: int = 3) -> dict:
    """The opponent's best defences after `move_` (UCI or SAN; default: the best move), each played until the point
    is clear, plus the reply most players at this rating would choose."""
    board = chess.Board(fen)
    if move_ is None:
        sol = chess.Move.from_uci(live.move_evals(board)[0]["uci"])
    else:
        try:
            sol = chess.Move.from_uci(move_)
            if sol not in board.legal_moves:
                raise ValueError
        except ValueError:
            sol = board.parse_san(move_)
    me, opp = NAMES[board.turn], NAMES[not board.turn]
    after = board.copy(stack=False)
    after.push(sol)
    if after.is_game_over():
        return {"after": after.fen(), "move": board.san(sol), "defences": [],
                "message": "There is no defence: the game is over."}
    evs = live.move_evals(after)
    probs = {}
    try:
        probs = live.rt().predictor.predict(after, rating)
    except Exception:  # noqa: BLE001
        pass
    picked = evs[:k]
    popular = max(probs, key=probs.get) if probs else None
    if popular and popular not in [e["uci"] for e in picked]:
        pe = next((e for e in evs if e["uci"] == popular), None)
        if pe:
            picked.append(pe)
    out = []
    for i, e in enumerate(picked):
        m = chess.Move.from_uci(e["uci"])
        b2 = after.copy(stack=False)
        b2.push(m)
        if b2.is_game_over():
            line, point = [e["san"]], ("and it is over" if not b2.is_checkmate() else "and it is mate")
        else:
            rep = live.move_evals(b2)[0]
            c = _clarity(b2, chess.Move.from_uci(rep["uci"]))
            line, point = [e["san"], *c["line"]], c["point"]
        tag = ("the best defence" if i == 0 else "the move most players choose" if e["uci"] == popular and i >= k
               else "another try")
        out.append({"defence": e["san"], "uci": e["uci"], "tag": tag, "line": line, "point": point,
                    "chosen_by": round(probs.get(e["uci"], 0.0), 3) if probs else None})
    best = out[0] if out else None
    msg = (f"{opp}'s best defence after {board.san(sol)} is {best['defence']}: {' '.join(best['line'])}, {best['point']}."
           if best else "")
    return {"after": after.fen(), "move": board.san(sol), "defences": out, "message": msg}
