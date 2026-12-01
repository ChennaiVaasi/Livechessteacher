"""CircleChess thinking frameworks: teaching is asking the right questions.

Each framework is a reusable way of thinking the student can apply in any game. For a position, the teacher gets
for every chosen framework: the question to ask, the answer (checked with the evaluator, said in words), the wrong
answer students at this rating are likely to give (human model), and a follow-up question.

Which frameworks, and in what order, depends on
  * the position: a threat puts "Their idea" first; a quiet middlegame puts "Worst piece", "Pawn breaks", "Plan";
    an endgame puts "King and passers"
  * the student: the human model's likely mistake shows which way of thinking is missing (a move that ignores a
    threat -> "Their idea"; a move that loses to a forcing reply -> "Safety check"; a slow, worse move -> "Plan")

The names and questions live in FRAMEWORKS below, so coaches can rename and reword them.
"""
from __future__ import annotations

import chess

from . import zugzwang as ZZ
from . import features as F
from .core import move_evals
from .evaluator import expected_score
from .words import how_much_worse

NAMES = {chess.WHITE: "White", chess.BLACK: "Black"}
PNAME = {chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.BISHOP: "bishop", chess.ROOK: "rook",
         chess.QUEEN: "queen", chess.KING: "king"}

FRAMEWORKS = {
    "urgency": {"name": "What is this position about?",
                "purpose": "First decide what kind of position it is: tactical (something forcing is happening, so act now) "
                           "or strategic (nothing forcing, so improve and follow a plan)."},
    "changed": {"name": "What changed?", "purpose": "After every opponent move, ask what it attacks and what it prepares."},
    "their_idea": {"name": "Their idea", "purpose": "Before choosing a move, ask what the opponent would do if it were their turn."},
    "forcing": {"name": "Forcing moves", "purpose": "Look at every check, capture and threat, for both sides, before anything quiet."},
    "candidates": {"name": "Two candidates", "purpose": "Never play the first move you see: find two and compare them."},
    "safety": {"name": "Safety check", "purpose": "Before you let go of the piece: after this move, what are their checks, captures and threats?"},
    "worst_piece": {"name": "Worst piece", "purpose": "When nothing is forcing, improve the piece that is doing the least."},
    "breaks": {"name": "Pawn breaks", "purpose": "Pawn moves change the structure for good: know which ones are available and which work."},
    "plan": {"name": "Plan", "purpose": "Goal, then what stops it, then the first step that prepares it."},
    "calculate": {"name": "Where does it end?", "purpose": "Calculate until the position is quiet, then judge it."},
    "endgame": {"name": "King and passers", "purpose": "In the endgame: activate the king, and count the passed pawns."},
    "tempo": {"name": "Who wants to move?", "purpose": "In the endgame, imagine it were the other side's move: sometimes "
              "having to move is a burden (zugzwang), and sometimes one tempo decides."},
}


def _q(ask: str, answer: str, likely: str | None = None, follow: str | None = None, action: dict | None = None) -> dict:
    return {"ask": ask, "answer": answer, "likely_wrong": likely, "follow_up": follow, "action": action}


def _join(xs: list[str]) -> str:
    xs = list(xs)
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1] if xs else ""


# ---------------------------------------------------------------------------- the frameworks
def urgency(board: chess.Board, report: dict, threat: dict | None, goal_sentence=None) -> dict:
    """What is the position about? Tactical (a threat, a chance that will disappear, only one good move) or
    strategic (nothing forcing: the main goal, and whether the opponent's plan makes it pressing).
    The answer never names the best move."""
    from .core import win_prob_gap
    from .strategic_mutations import is_endgame
    me, opp = NAMES[board.turn], NAMES[not board.turn]
    evs = move_evals(board)
    opps = (report.get("tactics") or {}).get("opportunities") or []
    gap = win_prob_gap(evs)
    side_key = "white" if board.turn else "black"
    mine = report["goals"]["goals"].get(side_key) or []
    og = report["goals"]["goals"].get("black" if board.turn else "white") or []
    pressing = None if is_endgame(board) else         next((g for g in og if g.get("U", 0) >= 0.7 and not g["id"].startswith("prevent")), None)
    goal = goal_sentence(mine[0]["name"], me) if (mine and goal_sentence) else None
    if threat:
        kind = "tactical"
        ans = (f"Tactical. {opp} threatens {threat['move']}" + (f", {threat['words']}" if threat["words"] else "")
               + f", so the main goal right now is to deal with it.")
        follow = "So what must you deal with first?"
    elif opps:
        kind = "tactical"
        ans = f"Tactical, in {me}'s favour: there is a forcing chance now, and a slow move would let it disappear."
        follow = "So look at every check, capture and threat: which one works?"
    elif gap > 0.15:
        kind = "tactical"
        ans = "Tactical: only one move keeps the position, everything else is clearly worse. Look for it carefully."
        follow = "So check the forcing moves first, for both sides."
    elif pressing:
        kind = "strategic"
        ans = (f"Strategic, but not slow: {opp} wants to {pressing['name'].lower()}, and it gets harder to stop if "
               f"{me} waits." + (f" {goal}" if goal else ""))
        follow = "So which active move works towards your goal and slows the opponent down?"
    else:
        kind = "strategic"
        aim = goal.replace(f"{me} wants to ", "", 1).rstrip(".") if goal else None
        ans = f"Strategic. Nothing is forcing, so {me} has time." + (f" The main goal is to {aim}." if aim else
                                                                     " Improve the position step by step.")
        follow = "So which piece or pawn move brings you closer to that goal?"
    urgent = kind == "tactical" or bool(pressing)
    return {"key": "urgency", **FRAMEWORKS["urgency"], "urgent": urgent, "position_kind": kind,
            "questions": [_q("What is the main goal in this position, and is it tactical or strategic?", ans,
                             follow=follow)]}


def what_changed(prev_fen: str, move_uci: str, board: chess.Board, threat: dict | None) -> dict | None:
    """The opponent's last move: which of our pieces and squares it now attacks (also discovered attacks)."""
    before = chess.Board(prev_fen)
    m = chess.Move.from_uci(move_uci)
    if m not in before.legal_moves:
        return None
    mover = before.turn
    san = before.san(m)
    after = before.copy(stack=False)
    after.push(m)

    def targets(b):
        out = set()
        for sq in chess.SquareSet(b.occupied_co[not mover]):
            if b.attackers(mover, sq):
                out.add(sq)
        return out
    new = sorted(targets(after) - targets(before))
    parts = []
    if after.is_check():
        parts.append("it gives check")
    if new:
        parts.append("it now attacks " + _join([f"the {PNAME[after.piece_at(s).piece_type]} on {chess.square_name(s)}" for s in new]))
    if threat:
        parts.append(f"together with the other pieces it prepares {threat['move']}")
    if not parts:
        parts.append("it attacks nothing new: it is a quiet move, so ask what it prepares")
    return {"key": "changed", **FRAMEWORKS["changed"],
            "questions": [_q(f"{NAMES[mover]} just played {san}. What does it attack, and what does it prepare?",
                             f"{san}: " + "; ".join(parts) + ".")]}


def their_idea(board: chess.Board, threat: dict, meets: list[dict] | None, rating: int) -> dict:
    me, opp = NAMES[board.turn], threat["side"]
    ignore = [m for m in (meets or []) if not m["stops"]]
    stop = [m for m in (meets or []) if m["stops"]]
    likely = (f"{sum(m['probability'] for m in ignore):.0%} of players at {rating} play on with "
              f"{_join([m['move'] for m in ignore])}, as if there were no threat." if ignore else None)
    qs = [_q(f"If it were {opp} to move, what would {opp} play?",
             f"{threat['move']}" + (f", {threat['words']}" if threat["words"] else "")
             + (f" ({' '.join(threat['line'][:4])})" if len(threat["line"]) > 1 else "") + ".",
             likely, f"So what does {me} have to do first?",
             {"label": f"Show it with {opp} to move", "fen": threat["pass_fen"]})]
    if meets:
        qs.append(_q(f"Which of {me}'s moves stop {threat['move']}?",
                     (f"{_join([m['move'] for m in stop])} stop it" if stop else "None of the natural moves stop it")
                     + (f"; {_join([m['move'] for m in ignore])} do not." if ignore else ".")))
    return {"key": "their_idea", **FRAMEWORKS["their_idea"], "questions": qs}


def forcing(board: chess.Board) -> dict:
    me = NAMES[board.turn]
    evs = move_evals(board)
    best_es = expected_score(evs[0]["cp"])
    forc = []
    for e in evs:
        m = chess.Move.from_uci(e["uci"])
        if board.gives_check(m) or board.is_capture(m):
            forc.append((e["san"], how_much_worse(best_es - expected_score(e["cp"])), e["uci"] == evs[0]["uci"]))
    if not forc:
        ans = f"{me} has no checks or captures here. That is an answer too: now look for threats and quiet moves."
    else:
        good = [s for s, w, b in forc if b or w == "about as good"]
        ans = (f"{me}'s checks and captures: {_join([s for s, _, _ in forc[:6]])}. "
               + (f"{_join(good)} {'works' if len(good) == 1 else 'work'}; the rest {'do' if len(forc) - len(good) > 1 else 'does'} not."
                  if good else "None of them works: the answer here is a quiet move."))
    return {"key": "forcing", **FRAMEWORKS["forcing"],
            "questions": [_q(f"List every check and capture for {me}. Does any of them work?", ans,
                             follow="Now the same for the opponent: which of their checks and captures should worry you?")]}


def candidates(board: chess.Board, comparison: str | None, likely: list[dict]) -> dict | None:
    if not comparison:
        return None
    head, _, body = comparison.partition("? ")
    names = [m["move"] for m in likely[:3]]
    return {"key": "candidates", **FRAMEWORKS["candidates"],
            "questions": [_q("Name two moves you would consider here.",
                             f"Most players at this level think of {_join(names)}.", None, f"{head}?"),
                          _q(f"{head}?", body)]}


def safety(board: chess.Board, tempting: dict | None, rating: int) -> dict | None:
    if not tempting:
        return None
    opp = NAMES[not board.turn]
    line = tempting.get("refutation") or []
    return {"key": "safety", **FRAMEWORKS["safety"],
            "questions": [_q(f"Suppose you play {tempting['move']}. What are {opp}'s checks, captures and threats now?",
                             f"{tempting['move']} fails: {tempting['why']}"
                             + (f" ({opp} answers {' '.join(line[:3])})." if line else "."),
                             f"{tempting['probability']:.0%} of players at {rating} play {tempting['move']} without this check.")]}


def worst_piece(board: chess.Board, best_uci: str) -> dict | None:
    me = board.turn
    mob = F.mobility(board, me)["per_piece"]
    if not mob:
        return None
    name, info = min(mob.items(), key=lambda kv: kv[1]["useful"])
    sq = chess.parse_square(name[1:])
    piece = PNAME[board.piece_at(sq).piece_type]
    best = chess.Move.from_uci(best_uci)
    room = "no safe squares" if info["useful"] == 0 else f"only {info['useful']} safe square{'s' if info['useful'] > 1 else ''}"
    if best.from_square == sq:
        ans = f"The {piece} on {chess.square_name(sq)} ({room}). The best move improves exactly this piece: {board.san(best)}."
    else:
        ans = (f"The {piece} on {chess.square_name(sq)} has {room}. "
               f"Ask where it would like to stand, and what has to happen first.")
    return {"key": "worst_piece", **FRAMEWORKS["worst_piece"],
            "questions": [_q(f"Which of {NAMES[me]}'s pieces is doing the least?", ans,
                             follow="Where would it be happy, and which move starts the journey?")]}


def pawn_breaks(board: chess.Board) -> dict | None:
    from .ideas import _contact_push
    me = NAMES[board.turn]
    evs = move_evals(board)
    best_es = expected_score(evs[0]["cp"])
    by = {e["uci"]: e for e in evs}
    out = []
    for m in board.legal_moves:
        p, cap = board.piece_at(m.from_square), board.piece_at(m.to_square)
        tension = bool(p and cap and p.piece_type == chess.PAWN and cap.piece_type == chess.PAWN)
        if _contact_push(board, m) or tension:
            e = by.get(m.uci())
            words = how_much_worse(best_es - expected_score(e["cp"])) if e else "not checked"
            if e and e["uci"] == evs[0]["uci"]:
                words = "the best move"
            out.append(f"{board.san(m)} ({words}{', it releases the tension' if tension else ''})")
    if not out:
        return None
    return {"key": "breaks", **FRAMEWORKS["breaks"],
            "questions": [_q(f"Which pawn moves would change the structure for {me}? Which of them work now?",
                             "; ".join(out[:5]) + ".", follow="For the ones that do not work yet: what is missing?")]}


def plan(board: chess.Board, report: dict, goal_sentence) -> dict | None:
    side_key = "white" if board.turn else "black"
    me = NAMES[board.turn]
    goals = report["goals"]["goals"].get(side_key) or []
    if not goals:
        return None
    g = goals[0]
    qs = [_q(f"What is {me}'s strategic goal in this position?", goal_sentence(g["name"], me))]
    ob = next((o for o in report.get("obstacles", []) if o.get("goal") == g["name"]), None)
    if ob and ob.get("status") == "tactically prevented":
        ref = " ".join((ob.get("obstacle") or {}).get("refutation", [])[:3])
        qs.append(_q(f"The natural way is {ob['desired_action']}. Why does it not work yet?",
                     f"Because of {ref}." if ref else "It runs into a concrete answer."))
        if ob.get("preparation"):
            p = ob["preparation"]
            qs.append(_q("What has to come first?", f"{p['move']}: after {p['move']} {p['reply']}, {p['then']} works."))
    elif ob and ob.get("status") == "executable now":
        qs.append(_q("Can it be done right away?", f"Yes: {ob['desired_action']}."))
    return {"key": "plan", **FRAMEWORKS["plan"], "questions": qs}


def where_it_ends(board: chess.Board) -> dict | None:
    evs = move_evals(board)
    pv = evs[0].get("pv", [])[:6]
    if len(pv) < 3:
        return None
    b = board.copy(stack=False)
    for s in pv:
        try:
            b.push_san(s)
        except ValueError:
            break
    quiet = not b.is_check() and not any(b.is_capture(m) for m in b.legal_moves if b.is_capture(m) and
                                         b.piece_at(m.to_square) and b.piece_at(m.to_square).piece_type != chess.PAWN
                                         and not b.attackers(not b.turn, m.to_square))
    return {"key": "calculate", **FRAMEWORKS["calculate"],
            "questions": [_q(f"Calculate {pv[0]}: what is the most likely continuation, and where can you stop?",
                             f"{' '.join(pv)}. " + ("The position is quiet there: judge it."
                                                    if quiet else "Even there something is still hanging: keep going."),
                             follow="Use “Calculate a line” to check the student's own line.")]}


def endgame(board: chess.Board, best_uci: str) -> dict | None:
    from .strategic_mutations import is_endgame
    if not is_endgame(board):
        return None
    me = board.turn
    ps_me = F.pawn_structure(board, me)["passed"]
    ps_op = F.pawn_structure(board, not me)["passed"]
    k = board.king(me)
    return {"key": "endgame", **FRAMEWORKS["endgame"],
            "questions": [_q("How many passed pawns does each side have?",
                             f"{NAMES[me]}: {_join(ps_me) or 'none'}; {NAMES[not me]}: {_join(ps_op) or 'none'}."),
                          _q(f"Where should {NAMES[me]}'s king go?",
                             (f"{board.san(chess.Move.from_uci(best_uci))}: the king heads for "
                              f"{chess.square_name(chess.Move.from_uci(best_uci).to_square)}, the most active square."
                              if chess.Move.from_uci(best_uci).from_square == k else
                              f"From {chess.square_name(k)} towards the pawns or the centre, but first: "
                              f"{board.san(chess.Move.from_uci(best_uci))} is more urgent here."))]}


# ---------------------------------------------------------------------------- choosing and ordering
def build(board: chess.Board, rating: int, report: dict, *, threat: dict | None, meets: list[dict] | None,
          comparison: str | None, likely: list[dict], tempting: dict | None, best_uci: str, goal_sentence,
          tempo: dict | None = None) -> dict:
    opps = (report.get("tactics") or {}).get("opportunities") or []
    from .strategic_mutations import is_endgame
    if threat:
        order, why = ["their_idea", "candidates", "safety", "plan"], "There is a threat: the opponent's idea comes first."
    elif opps:
        order, why = ["forcing", "safety", "calculate", "plan"], "There is a forcing idea: checks, captures and threats first."
    elif tempo:
        order, why = ["tempo", "endgame", "plan", "candidates"], "Endgame where the move itself decides: who wants to move comes first."
    elif is_endgame(board):
        order, why = ["endgame", "plan", "candidates", "safety"], "Endgame: king activity and passed pawns first."
    else:
        order, why = ["plan", "worst_piece", "breaks", "candidates", "safety"], "Quiet position: the strategic goal, then pieces and pawn breaks."
    # the student's likely mistake points to the missing way of thinking
    missing = None
    if tempting:
        ignores = threat and meets and any(m["move"] == tempting["move"] and not m["stops"] for m in meets)
        if ignores:
            missing = ("their_idea", f"{tempting['probability']:.0%} of players at {rating} play {tempting['move']}, "
                                     "which ignores the threat: they skip “Their idea”.")
        elif tempting.get("refutation"):
            missing = ("safety", f"{tempting['probability']:.0%} of players at {rating} play {tempting['move']}, "
                                 "which loses to a direct answer: they skip the “Safety check”.")
        else:
            missing = ("plan", f"{tempting['probability']:.0%} of players at {rating} play {tempting['move']}, "
                               "a move without a plan behind it.")
        if missing[0] in order:
            order.remove(missing[0])
        order.insert(0, missing[0])
    order.insert(0, "urgency")                     # always first: it decides which way of thinking comes next
    makers = {
        "urgency": lambda: urgency(board, report, threat, goal_sentence),
        "their_idea": lambda: their_idea(board, threat, meets, rating) if threat else None,
        "forcing": lambda: forcing(board),
        "candidates": lambda: candidates(board, comparison, likely),
        "safety": lambda: safety(board, tempting, rating),
        "worst_piece": lambda: worst_piece(board, best_uci),
        "breaks": lambda: pawn_breaks(board),
        "plan": lambda: plan(board, report, goal_sentence),
        "calculate": lambda: where_it_ends(board),
        "endgame": lambda: endgame(board, best_uci),
        "tempo": lambda: ({"key": "tempo", **FRAMEWORKS["tempo"], "questions": ZZ.questions(tempo)} if tempo else None),
    }
    if tempo and "tempo" not in order:
        order.insert(min(2, len(order)), "tempo")
    out = []
    for key in order:
        try:
            fw = makers[key]()
        except Exception:  # noqa: BLE001  one framework failing must not take the panel down
            fw = None
        if fw:
            out.append(fw)
        if len(out) >= 5:
            break
    return {"why_this_order": why, "student_gap": missing[1] if missing else None, "frameworks": out}


# ---------------------------------------------------------------------------- nudges over time
def nudge_plan(p_find: float, frameworks: list[dict], hints: list[dict] | None, best_san: str) -> dict:
    """When the student is unlikely to find the best move, nudge after a while - with questions first, and only
    then with hints. The rarer the move at this rating, the sooner the first nudge."""
    if p_find >= 0.5:
        first, why = 90, "most players at this level find it, so give them time"
    elif p_find >= 0.15:
        first, why = 60, "some players find it"
    elif p_find >= 0.03:
        first, why = 40, "few players find it"
    else:
        first, why = 25, "almost nobody at this level finds it"
    step = 30
    steps = []
    for fw in frameworks:
        if fw["key"] == "urgency" and not fw.get("urgent"):
            continue                                   # "nothing is urgent" is not a nudge towards the move
        q = fw["questions"][0]
        steps.append({"kind": "question", "framework": fw["name"], "text": q["ask"], "action": q.get("action")})
        if len(steps) >= 3:
            break
    for h in hints or []:
        if h["level"] >= 3:                            # after the questions: where to look, then the move itself
            steps.append({"kind": "hint", "framework": None, "text": h["text"], "level": h["level"]})
    for i, s in enumerate(steps):
        s["after_s"] = first + i * step
    return {"p_find": round(p_find, 4), "first_after_s": first, "every_s": step, "why": why, "steps": steps}
