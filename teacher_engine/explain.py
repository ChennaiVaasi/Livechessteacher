"""Which feature explains this position, and why the best move is good.

The teacher has many ways to show a position: the opponent's threat with the other side to move, who wants to move
(zugzwang), the forcing line, the tempting move and its refutation, a "works / fails" composed pair, the heat map,
and - for quiet positions - why the best move is better than the move students play. `choose()` picks the one that
explains *this* position, says why, and lists the others that also apply.

`why_good()` is the positional explanation: a move is good because of what it does for a goal, measured. It compares
the best move with the alternative (the move students play most, or the engine's second choice) after each side's
best reply, using the goal measures from goals.py: which of our goals the best move advances more, and which of the
opponent's goals it holds back. A move whose advantage cannot be put in these terms is left to the concrete line.
"""
from __future__ import annotations

import chess

from .core import expected_score, move_evals
from . import goals as GL

NAMES = {chess.WHITE: "White", chess.BLACK: "Black"}
MIN_GAP = 0.03           # best vs alternative, in expected score: below this the move is not clearly better (working choice)


# ---------------------------------------------------------------------------- why the best move is good
def _settle(board: chess.Board, uci: str) -> tuple[chess.Board, list[str]]:
    """The position after the move and the opponent's best reply (the reply is part of judging a quiet move)."""
    b = board.copy(stack=False)
    m = chess.Move.from_uci(uci)
    line = [b.san(m)]
    b.push(m)
    if not b.is_game_over():
        r = move_evals(b, fast=True)[0]
        rm = chess.Move.from_uci(r["uci"])
        line.append(b.san(rm))
        b.push(rm)
    return b, line


def _metric(g) -> str:
    return g.metric.replace(" (−)", "").replace("(−)", "").strip()


def _num(x: float) -> str:
    return str(int(round(x))) if abs(x - round(x)) < 0.05 else f"{x:.1f}"


def why_good(board: chess.Board, best_uci: str, alt_uci: str, report: dict | None = None) -> dict | None:
    """What the best move does that the alternative does not, in goal terms. None when nothing measurable."""
    me, opp = board.turn, not board.turn
    if best_uci == alt_uci:
        return None
    b_best, line_best = _settle(board, best_uci)
    b_alt, line_alt = _settle(board, alt_uci)
    if b_best.is_game_over() or b_alt.is_game_over():
        return None
    mine_ids = {g.get("id") for g in ((report or {}).get("goals", {}).get("goals", {}).get("white" if me else "black") or [])}

    def diffs(color, sign_good):
        out = []
        for g in GL.ONTOLOGY:
            if not GL.applicable(g, board, color):
                continue
            try:
                now, mb, ma = g.measure(board, color), g.measure(b_best, color), g.measure(b_alt, color)
            except Exception:  # noqa: BLE001
                continue
            minus = "(−)" in g.metric                 # a measure where less is better
            d = (ma - mb) if minus else (mb - ma)       # > 0: better for `color` after the best move
            if sign_good:
                gain = (now - mb) if minus else (mb - now)
                if d > 1e-6 and gain >= -1e-6:
                    out.append((d + (0.5 if g.id in mine_ids else 0), g, mb, ma))
            elif -d > 1e-6 and not g.defensive:         # the opponent is worse off after the best move
                out.append((-d, g, mb, ma))
        return sorted(out, key=lambda x: -x[0])

    ours, theirs = diffs(me, True), diffs(opp, False)
    if not ours and not theirs:
        return None
    sb, sa = line_best[0], line_alt[0]
    parts, facts = [], []
    if ours:
        _, g, mb, ma = ours[0]
        parts.append(f"it works towards “{g.name.lower()}”: {_metric(g)} {_num(mb)} after {' '.join(line_best)}, "
                     f"{_num(ma)} after {' '.join(line_alt)}")
        facts.append({"side": NAMES[me], "goal": g.id, "name": g.name, "metric": _metric(g),
                      "after_best": round(mb, 2), "after_alt": round(ma, 2)})
    if theirs:
        _, g, mb, ma = theirs[0]
        parts.append(f"it holds back {NAMES[opp]}'s aim to {g.name[0].lower() + g.name[1:]} ({_metric(g)} "
                     f"{_num(mb)} instead of {_num(ma)})")
        facts.append({"side": NAMES[opp], "goal": g.id, "name": g.name, "metric": _metric(g),
                      "after_best": round(mb, 2), "after_alt": round(ma, 2)})
    text = f"{sb} is better than {sa} because " + "; and ".join(parts) + "."
    return {"best": sb, "alt": sa, "line_best": line_best, "line_alt": line_alt, "facts": facts, "text": text,
            "reasons": [f["name"] for f in facts]}


# ---------------------------------------------------------------------------- the added moves (move order, tempo)
PIECE = {chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.BISHOP: "bishop", chess.ROOK: "rook", chess.QUEEN: "queen",
         chess.KING: "king"}
SAVES = 0.15             # taking a move back changes the expected score by this much: that move decides (working choice)


def _line(board: chess.Board, first_uci: str, plies: int = 8, given: list[str] | None = None) -> list[chess.Move]:
    """The played move and the continuation: `given` (SAN, e.g. the line the student was shown), else best play,
    extended move by move when the engine's own line is short."""
    b = board.copy(stack=False)
    m = chess.Move.from_uci(first_uci)
    out = [m]
    b.push(m)
    queue = list(given or [])
    while len(out) < plies and not b.is_game_over():
        if not queue:
            e = move_evals(b)[0]
            queue = [e["san"], *e.get("pv", [])[1:]]
        try:
            mm = b.parse_san(queue.pop(0))
        except ValueError:
            queue = []
            continue
        out.append(mm)
        b.push(mm)
    return out


def _take_back(end: chess.Board, played_by: chess.Color, m: chess.Move, before: chess.Board) -> chess.Board | None:
    """The end position as if `m` had not been played (the piece back on its square) and its side had passed instead.
    Only for quiet relocations whose piece still stands where it went."""
    if before.is_capture(m) or m.promotion:
        return None
    p = end.piece_at(m.to_square)
    if not p or p.color != played_by or end.piece_at(m.from_square):
        return None
    b = end.copy(stack=False)
    if before.is_castling(m):
        rook_from, rook_to = ((chess.H1, chess.F1) if m.to_square == chess.G1 else (chess.A1, chess.D1) if m.to_square == chess.C1
                              else (chess.H8, chess.F8) if m.to_square == chess.G8 else (chess.A8, chess.D8))
        if b.piece_at(rook_from) or not b.piece_at(rook_to):
            return None
        b.set_piece_at(rook_from, b.remove_piece_at(rook_to))
    b.set_piece_at(m.from_square, b.remove_piece_at(m.to_square))
    b.turn = not played_by                            # it passed: the other side has the move
    b.castling_rights = b.clean_castling_rights()
    b.ep_square = None
    if not b.is_valid():
        return None
    return chess.Board(b.fen())


def added_moves(board: chess.Board, played_uci: str, best_uci: str, given: list[str] | None = None) -> dict | None:
    """Why a move that keeps the same plan is worse: in the line after it, the opponent gets in a move that saves
    them (or we waste one). Test: at the end of that line, take each move back (that side passes instead); a move
    whose removal changes the result a lot is the move that makes the difference, and the engine's line in the
    position without it is the blow it prevents."""
    me = board.turn
    line = _line(board, played_uci, given=given)
    if len(line) < 3:
        return None
    b, befores = board.copy(stack=False), []
    for m in line:
        befores.append(b.copy(stack=False))
        b.push(m)
    end = chess.Board(b.fen())
    if end.is_game_over():
        return None

    def es_me(pos):                                   # expected score for `me` in a position
        e = move_evals(pos)[0]
        s = expected_score(e["cp"])
        return (s if pos.turn == me else 1 - s), e
    base, _ = es_me(end)
    found = []
    for i, m in enumerate(line[1:], start=1):        # not the played move itself
        mover = befores[i].turn
        tb = _take_back(end, mover, m, befores[i])
        if tb is None:
            continue
        s, e = es_me(tb)
        # the opponent's move that saves them (without it we are much better), or our own wasted move (without it
        # we would be much better too): either way, taking it back helps us
        delta = s - base
        if delta >= SAVES:
            found.append({"move": befores[i].san(m), "uci": m.uci(), "by": NAMES[mover], "ply": i, "delta": round(delta, 3),
                          "piece": PIECE[befores[i].piece_type_at(m.from_square)],
                          "without": tb.fen(), "blow": [e["san"], *e.get("pv", [])[1:6]], "es_without": round(s, 3)})
    if not found:
        return None
    key = max(found, key=lambda f: f["delta"])
    played_san = board.san(chess.Move.from_uci(played_uci))
    best_san = board.san(chess.Move.from_uci(best_uci))
    sans, bb = [], board.copy(stack=False)
    for m in line:
        sans.append(bb.san(m))
        bb.push(m)
    ours = [s for k, s in enumerate(sans) if k % 2 == 0 and k > 0]
    return {"line": sans, "key": key, "found": found, "played": played_san, "best": best_san, "end": end.fen(),
            "me": NAMES[me], "opp": NAMES[not me],
            "our_extra": ours, "es_end": round(base, 3)}


def added_moves_words(a: dict, student: bool) -> str:
    k = a["key"]
    blow = " ".join(k["blow"][:4])
    ours = k["by"] == a["me"]
    if ours:
        if student:
            return (f"In this line your move {k['move']} does harm: you would be better "
                    f"off without it, even with a move less. Is there an order that does not need it?")
        return (f"{a['played']} leads to a line where {k['by']} has to play {k['move']}, and {k['by']} would be better off "
                f"without it, even a move behind (after {' '.join(a['line'])}). {a['best']} first avoids it.")
    if student:
        return ((f"You are still better here, but in this line {k['by']} has had time for {k['move']}. "
                 if a.get("es_end", 0) >= 0.6 else f"In this line {k['by']} has had time for {k['move']}. ")
                + f"Without {k['move']}, {a['me']} would have {k['blow'][0]} here. "
                f"How could you keep {k['by']} from getting that move in?")
    return (f"{a['played']} keeps the plan but loses the time: after {' '.join(a['line'])}, {k['by']} has had time for "
            f"{k['move']}, and that is what saves {k['by']}. Take {k['move']} back and {blow} "
            + ("wins. " if k["es_without"] >= 0.8 else "is much stronger. ")
            + f"The lesson is the move order: {a['best']} first.")


def _aim(name: str, who: str) -> str:
    """A goal name from the ontology ("Push our passed pawn ...") said for `who`: 'you' (the student) or 'they'."""
    s = name[0].lower() + name[1:]
    if who == "you":
        return s.replace("our own", "your own").replace("our ", "your ").replace("the opponent's", "the opponent's")
    return s.replace("our own", "their own").replace("our ", "their ").replace("the opponent's", "your")


def mistake_words(board: chess.Board, played_uci: str, best_uci: str, still_better: bool = False) -> dict | None:
    """A positional mistake as a coach says it: what the move lets the opponent do, or which part of the student's
    plan it leaves undone - concrete, from the goal measures, and without naming the better move to the student."""
    w = why_good(board, best_uci, played_uci)
    if not w:
        return None
    opp = NAMES[not board.turn]
    san, line = w["alt"], w["line_alt"]
    theirs = next((f for f in w["facts"] if f["side"] == opp), None)
    ours = next((f for f in w["facts"] if f["side"] != opp), None)
    after = f"After {' '.join(line)}" if len(line) > 1 else f"After {san}"
    if theirs:
        aim = _aim(theirs["name"], "they")
        student = (f"{after}, {opp} gets to {aim}." + (" You are still better, but" if still_better else "")
                   + (" is" if still_better else " Look again: is") + " there a move that does not allow this?")
        label = f"Lets {opp} {aim}"
    else:
        aim = _aim(ours["name"], "you")
        student = (f"{san} " + ("keeps your advantage" if still_better else "looks natural")
                   + f", but it does nothing for your plan: you want to {aim}. Which move helps that?")
        label = "Does not help the plan"
    return {"kind": "positional", "label": label[0].upper() + label[1:], "student": student, "teacher": w["text"]}


# ---------------------------------------------------------------------------- choosing the feature
def _alternative(board: chess.Board, best_uci: str, probs: dict[str, float], evs: list[dict]) -> str | None:
    """The move to compare with: the one students play most (if it is not the best), else the engine's second."""
    popular = sorted(((p, u) for u, p in probs.items() if u != best_uci), reverse=True)
    if popular and popular[0][0] >= 0.08:
        return popular[0][1]
    return evs[1]["uci"] if len(evs) > 1 else None


def choose(board: chess.Board, report: dict, *, threat: dict | None, tempo: dict | None, tempting: dict | None,
           probs: dict[str, float], best_uci: str) -> dict:
    """{"feature", "title", "why", "text", "action", "also": [...]}: the one way of showing that explains this
    position, and the others that apply. Actions: pass (a FEN with the other side to move), line (moves to play from
    the position), compare (two lines), heat, compose, defence."""
    me, opp = NAMES[board.turn], NAMES[not board.turn]
    evs = move_evals(board)
    best_san = evs[0]["san"]
    opps = (report.get("tactics") or {}).get("opportunities") or []
    tbm = ((report["evaluation"].get("tablebase") or {}).get("best_moves") or [])
    same = [m for m in tbm if m["wdl"] == tbm[0]["wdl"]] if tbm else []
    near = [e for e in evs[1:] if expected_score(evs[0]["cp"]) - expected_score(e["cp"]) <= MIN_GAP]
    cands = []

    if threat:
        cands.append({"feature": "threat", "title": f"Show {opp}'s threat",
                      "why": f"The position is about {opp}'s threat: once the students see it, the right move follows.",
                      "text": f"Make it {opp} to move and let the students find {threat['move']}.",
                      "action": {"type": "pass", "label": f"Show it with {opp} to move", "fen": threat["pass_fen"]}})
    if tempo:
        cands.append({"feature": "tempo", "title": "Switch the side to move",
                      "why": "Here the move itself decides: the same position with the other side to move has a different result.",
                      "text": f"Show the position with {opp} to move and ask who would rather pass.",
                      "action": {"type": "pass", "label": f"Show it with {opp} to move", "fen": tempo["pass_fen"]}})
    if opps:
        o = opps[0]
        line = o.get("line") or [o["move"]]
        cands.append({"feature": "line", "title": "Play the forcing line",
                      "why": f"{me} has a forcing move: the explanation is the line itself, played to its point.",
                      "text": f"Play {' '.join(line[:6])} on the board, one move at a time, and stop to ask at each check or capture.",
                      "action": {"type": "line", "label": "Play the line", "sans": line[:8]}})
    if len(same) >= 3:
        cands.append({"feature": "compose", "title": "Compose a works / fails pair",
                      "why": "Several moves keep the same result, so the lesson is the idea, not one move: a contrast position shows when it works.",
                      "text": "Compose by ideas, then show the position where the idea fails.",
                      "action": {"type": "compose", "label": "Compose by ideas"}})
    if tempting and tempting.get("refutation") and tempting["probability"] >= 0.15 \
            and tempting["why"].startswith(("it loses", "it allows")):
        cands.append({"feature": "refute", "title": f"Play {tempting['move']} and its refutation",
                      "why": f"{tempting['probability']:.0%} of players play {tempting['move']}, and it {tempting['why'][3:]}: "
                             "seeing the refutation is the lesson.",
                      "text": f"Let a student play {tempting['move']}, then show {' '.join(tempting['refutation'][:3])}.",
                      "action": {"type": "line", "label": f"Play {tempting['move']} and the answer",
                                 "sans": [tempting["move"], *tempting["refutation"][:4]], "side": "them"}})
    quiet = not threat and not opps and not tempo and len(same) < 3
    if quiet and not near:
        alt = _alternative(board, best_uci, probs, evs)
        w = why_good(board, best_uci, alt, report) if alt else None
        if w:
            cands.append({"feature": "why", "title": f"Why {best_san} is good",
                          "why": "A quiet position with one clearly best move: the lesson is the reason, so compare it "
                                 "with the move students would rather play.",
                          "text": w["text"], "facts": w["facts"],
                          "action": {"type": "compare", "label": f"Compare {w['best']} with {w['alt']}",
                                     "lines": [w["line_best"], w["line_alt"]]}})
    if quiet:
        goals = report["goals"]["goals"].get("white" if board.turn else "black") or []
        if goals and goals[0].get("id") in ("expose_king", "concentrate", "penetrate", "establish_outpost", "reduce_mobility"):
            cands.append({"feature": "heat", "title": "Where to look",
                          "why": f"{me}'s goal is about squares ({goals[0]['name'].lower()}): the heat map shows where, without giving the move.",
                          "text": "Shade the area, then ask which piece belongs there.",
                          "action": {"type": "heat", "label": "Show the heat map"}})
    if quiet and near:
        cands.append({"feature": "compose", "title": "Compose a works / fails pair",
                      "why": f"{best_san} and {near[0]['san']} are about as good: there is no single move to explain, "
                             "so teach the idea with a contrast position.",
                      "text": "Compose by ideas, then compare the two positions.",
                      "action": {"type": "compose", "label": "Compose by ideas"}})
    if not cands:
        cands.append({"feature": "defence", "title": f"Best defence after {best_san}",
                      "why": f"Nothing forcing and no single reason stands out: show what {best_san} does by playing "
                             f"{opp}'s best defences against it.",
                      "text": f"Play {best_san}, then let the students defend for {opp}.",
                      "action": {"type": "defence", "label": f"Best defence after {best_san}"}})
    first, *rest = cands
    return {**first, "also": [{"feature": c["feature"], "title": c["title"]} for c in rest]}
