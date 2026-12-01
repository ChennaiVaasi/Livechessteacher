"""The teacher's script: the panel's verified facts said in plain words a teacher can read out.

Every sentence is filled from data the engines already produced (evaluation, goals, obstacles,
likely moves at the rating, traps, hidden resources, the five elements). Nothing is added that
the data does not contain; when a fact is missing, its sentence is left out.
"""
from __future__ import annotations

import chess

from .focus import material_words

from . import elements as E

ELEMENT_PHRASE = {
    "king_safety": "{side}'s king is safer",
    "material": "{side} is ahead in material",
    "pawn_structure": "{side} has the healthier pawn structure",
    "space": "{side} has more space",
    "activity": "{side}'s pieces are more active",
}


def how_often(p: float) -> str:
    """0.2 -> 'about 1 in 5 players'; 0.02 -> 'only about 2 in 100 players'."""
    if p >= 0.8:
        return "almost every player"
    if p >= 0.45:
        return "about half of all players"
    if p >= 0.28:
        return "about 1 in 3 players"
    if p >= 0.18:
        return "about 1 in 5 players"
    if p >= 0.09:
        return "about 1 in 10 players"
    if p >= 0.01:
        return f"only about {max(1, round(p * 100))} in 100 players"
    return "almost nobody"


def finds(p: float) -> str:
    """'about 1 in 5 players find it' / 'almost nobody finds it'."""
    who = how_often(p)
    return f"{who} {'finds' if who.startswith('almost') else 'find'} it"


def eval_words(cp_white: float, tb: dict | None = None) -> str:
    if tb:
        return f"With perfect play this is {tb}."
    a = abs(cp_white)
    side = "White" if cp_white > 0 else "Black"
    if a < 40:
        return "The position is about equal."
    if a < 120:
        return f"{side} is slightly better."
    if a < 300:
        return f"{side} is clearly better."
    return f"{side} is winning."


def goal_sentence(name: str, side: str) -> str:
    """'Undermine the opponent's centre' -> 'White wants to undermine Black's centre.'"""
    opp = "Black" if side == "White" else "White"
    g = name[0].lower() + name[1:]
    if g.startswith("prevent the opponent from: "):
        inner = g[len("prevent the opponent from: "):]
        inner = inner.replace("white's", "White's").replace("black's", "Black's")
        inner = inner.replace("our own", "its own").replace("our ", "its ").replace("the opponent's", f"{side}'s")
        return f"{side} wants to stop {opp} from trying to {inner}."
    g = (g.replace("the opponent's", f"{opp}'s").replace("opponent's", f"{opp}'s").replace("the opponent", opp)
          .replace("our own", "its own").replace(" our ", " its "))
    return f"{side} wants to {g}."


def _plain_line(moves: list[str], n: int = 3) -> str:
    return " ".join(moves[:n])


_PIECE = {chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.BISHOP: "bishop", chess.ROOK: "rook",
          chess.QUEEN: "queen", chess.KING: "king"}


def _answers(fen: str, tried: str, line: list[str], opp: str) -> str:
    """'White answers gxf4, taking the queen; after Kb8, White continues Rc2.' The line starts with the
    opponent's reply to `tried`; the moves alternate sides, so each one is attributed to the right player."""
    if not line:
        return ""
    text = f"{opp} answers {line[0]}"
    try:
        b = chess.Board(fen)
        b.push_san(tried)
        r = b.parse_san(line[0])
        victim = b.piece_at(r.to_square)
        if victim:
            text += f", taking the {_PIECE[victim.piece_type]} on {chess.square_name(r.to_square)}"
        elif b.gives_check(r):
            text += ", with check"
    except ValueError:
        pass
    if len(line) >= 3:
        text += f"; after {line[1]}, {opp} continues {line[2]}"
    return text


def _join(xs: list[str]) -> str:
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def build(fen: str, rating: int, report: dict, likely: list[dict], tempting: dict | None,
          effect: tuple[str | None, str | None], best_san: str, p_best: float,
          threat: dict | None = None, meets: list[dict] | None = None, comparison: str | None = None,
          tempo: dict | None = None) -> list[dict]:
    board = chess.Board(fen)
    me = "White" if board.turn else "Black"
    side_key = "white" if board.turn else "black"
    opp = "Black" if me == "White" else "White"
    out = []

    # 1. the position in a sentence
    ev = report["evaluation"]
    cp_white = ev.get("cp_white")
    if cp_white is None:
        cp_white = ev["cp_stm"] if board.turn else -ev["cp_stm"]
    prof = E.profile(board)
    from .strategic_mutations import is_endgame
    # king safety (pawn shield, open files, attacked squares) is a middlegame idea: in an endgame or a position
    # without pawns the king is a fighting piece, so "safer king" would mislead
    skip_king = is_endgame(board) or not board.pieces(chess.PAWN, chess.WHITE) | board.pieces(chess.PAWN, chess.BLACK)
    better = None if abs(cp_white) < 40 else ("White" if cp_white > 0 else "Black")
    edges, against = [], []
    for el, d in prof.items():
        if d["verdict"] == "level" or (el in ("king_safety", "space") and skip_king):
            continue
        who = "White" if d["edge"] > 0 else "Black"
        (against if better and who != better else edges).append(ELEMENT_PHRASE[el].format(side=who))
    tb = ev.get("tablebase")
    if tb:
        o = tb.get("outcome", "")
        text = ("With perfect play this is a draw." if "draw" in o or "cursed" in o or "blessed" in o
                else f"With perfect play {me if o == 'win' else opp} wins.")
    else:
        text = eval_words(cp_white)
    if edges:
        text += " " + (edges[0][0].upper() + edges[0][1:]) + (f", and {edges[1]}" if len(edges) > 1 else "") + "."
    if against:                                      # the other side's trumps: "although ..." instead of a contradiction
        text = text.rstrip(".") + f", although {against[0]}" + (f" and {against[1]}" if len(against) > 1 else "") + "."
    if not edges and not against:
        text += " Strategically, nothing is clearly out of balance."
    out.append({"title": "The position", "text": f"{me} to move. {text}"})

    # 1b. tactics first: when something tactical is happening, it is the main focus
    th = threat
    if th:
        t = f"{opp} threatens {th['move']}" + (f", {th['words']}" if th["words"] else "")
        if len(th["line"]) > 1:
            t += f" ({' '.join(th['line'][:4])})"
        t += f". {me} has to deal with this before anything else."
        if meets:
            ok = [m["move"] for m in meets if m["stops"]]
            bad = [m["move"] for m in meets if not m["stops"]]
            if ok:
                t += f" {_join(ok)} {'stops' if len(ok) == 1 else 'stop'} it"
                t += f"; {_join(bad)} {'does' if len(bad) == 1 else 'do'} not." if bad else "."
            elif bad:
                t += f" None of the natural moves ({_join(bad)}) stops it."
        out.append({"title": "First, the threat", "text": t,
                    "action": {"label": f"Show it with {opp} to move", "fen": th["pass_fen"]}})
    if tempo:                                        # zugzwang / one tempo decides: the move itself is the subject
        from .zugzwang import sentence
        out.append({"title": "Who wants to move?", "text": sentence(tempo),
                    "action": {"label": f"Show it with {tempo['opp']} to move", "fen": tempo["pass_fen"]}})
    if not th:
        opps = (report.get("tactics") or {}).get("opportunities") or []
        if opps:
            o = opps[0]
            words = material_words(o.get("material_swing") or 0)
            t = (f"{me} has a forcing move: {o['move']}" + (f", {words}" if words else "")
                 + (f" ({' '.join(o['line'][:4])})" if len(o.get("line") or []) > 1 else "")
                 + ". This comes before any plan.")
            out.append({"title": "There is a tactic", "text": t})

    # 2. what the side to move wants, and whether it works yet
    goals = report["goals"]["goals"].get(side_key) or []
    if goals:
        g = goals[0]
        t = goal_sentence(g["name"], me)
        if th:
            t = "Once the threat is met, " + (t if t.startswith(("White", "Black")) else t[0].lower() + t[1:])
        plan = (g.get("hierarchy") or {}).get("plan")
        if plan:
            t += f" The plan: {plan[0].lower() + plan[1:]}."
        ob = next((o for o in report.get("obstacles", []) if o.get("goal") == g["name"]), None)
        same_idea = bool(th and ob and (ob.get("obstacle") or {}).get("refutation", [None])[0] == th["move"])
        if ob and ob.get("status") == "tactically prevented" and not same_idea:
            t += (f" The natural way is {ob['desired_action']}, but it does not work yet: "
                  f"{_answers(fen, ob['desired_action'], ob['obstacle']['refutation'], opp)}.")
            if ob.get("preparation"):
                p = ob["preparation"]
                t += f" First {me} needs {p['move']}; after {p['move']} {p['reply']}, {p['then']} works."
        elif ob and ob.get("status") == "executable now":
            t += f" It can be done right away with {ob['desired_action']}."
        og = report["goals"]["goals"].get("black" if side_key == "white" else "white") or []
        if og and not th:
            t += " " + goal_sentence(og[0]["name"], opp).replace(" wants to ", " in turn wants to ", 1)
        out.append({"title": f"What {me} wants", "text": t})

    # 3. what the students will probably play
    if likely:
        top = likely[:2]
        names = " or ".join(f"{m['move']} ({m['probability']:.0%})" for m in top)
        ok = all(m["loss"] <= 0.05 for m in top)
        t = f"At {rating}, most players choose {names}. " + ("Both are fine." if ok and len(top) > 1 else
                                                              "That is fine." if ok else "Not all of these are good.")
        out.append({"title": "What your students will probably play", "text": t})
    if comparison:
        head, _, body = comparison.partition("? ")
        out.append({"title": head + "?", "text": body})

    # 4. the trap
    if tempting:
        line = tempting.get("refutation") or []
        why = tempting["why"]
        ignores = th and meets and any(m["move"] == tempting["move"] and not m["stops"] for m in meets)
        if ignores:
            why = f"it ignores the threat of {th['move']}"
        elif "no lasting strategic difference" in why:
            why = "it fails for a concrete reason"
        t = (f"{how_often(tempting['probability']).capitalize()} play {tempting['move']} here. It looks natural, "
             f"but {why}.")
        if line:
            t += f" {_answers(fen, tempting['move'], line, opp)}."
        out.append({"title": "Watch out for", "text": t})

    # 5. the hidden idea - only when there is one: with the tablebase showing several moves with the best result,
    # there is no single strongest move to find
    tbm = ((report["evaluation"].get("tablebase") or {}).get("best_moves") or [])
    same = [m["san"] for m in tbm if tbm and m["wdl"] == tbm[0]["wdl"]]
    if len(same) >= 3:
        res = {2: f"{me} wins", 1: f"{me} wins", 0: "it is a draw", -1: f"{opp} wins", -2: f"{opp} wins"}[tbm[0]["wdl"]]
        out.append({"title": "No single best move",
                    "text": f"{', '.join(same[:4]) + ' and other moves' if len(same) > 4 else _join(same)} all keep the same result "
                            f"({res}). Here the lesson is the idea, not one move."})
    elif p_best < 0.15:
        el, st = effect
        t = f"The strongest move is {best_san}, and at this level {finds(p_best)}."
        best_meets = next((m for m in (meets or []) if m["move"] == best_san), None)
        if th and best_meets and best_meets["stops"]:
            t += f" What it does: it stops {th['move']}"
            t += (" in the cleanest way: compare it with the alternative above." if comparison else ".")
        elif st:
            t += f" What it does: {st}."
        out.append({"title": "The hidden idea", "text": t})

    # 6. how to teach it
    decisions = report.get("teaching_decisions") or []
    lvl = report["level"]["name"]
    tips = []
    if th:
        tips.append(f"Make it {opp} to move first (the button above sets this up on the board): ask what {opp} "
                    f"would play. Once they see {th['move']}, go back and ask how {me} should stop it."
                    + (f" Then compare the defences on the board." if meets and sum(m['stops'] for m in meets) > 1 else ""))
    for d in decisions[: 1 if lvl == "beginner" else 2]:
        if th and len(tips) >= 2:
            break
        a = d["approach"]
        if th and a in ("Teach comparative judgement", "Teach preparation and move order", "Teach both sides' goals"):
            continue                                  # strategic plans wait until the threat is dealt with
        if a == "Teach preparation and move order" and goals:
            ob = next((o for o in report.get("obstacles", []) if o.get("status") == "tactically prevented"), None)
            if ob:
                aim = goal_sentence(ob["goal"], me).replace(f"{me} wants to ", "", 1).rstrip(".")
                tips.append(f"{me} would also like to {aim}. Let the students try {ob['desired_action']}, show together "
                            f"why it fails ({_answers(fen, ob['desired_action'], ob['obstacle']['refutation'], opp)}), then ask what has to be "
                            "prepared first.")
        elif a == "Teach recognition of tactical dangers" and tempting:
            tips.append(f"Before revealing anything, ask which move each student would play. If someone picks "
                        f"{tempting['move']}, let them find {opp}'s answer themselves.")
        elif a == "Teach practical decision-making":
            tips.append("This is a hard position to play. Teach a checking routine: what does the opponent threaten, "
                        "what are my candidate moves, what is the best reply to each?")
        elif a == "Teach discovery of hidden resources" and len(same) < 3:   # not when many moves are equally good
            res = (report.get("tactics") or {}).get("resources") or []
            target = res[0]["move"] if res else best_san
            tips.append(f"Ask: is there a strong move nobody has considered yet? Use the hints to guide them towards {target}.")
        elif a == "Teach comparative judgement" and len(goals) > 1:
            g1 = goal_sentence(goals[0]["name"], me).replace(f"{me} wants to ", "", 1).rstrip(".")
            g2 = goal_sentence(goals[1]["name"], me).replace(f"{me} wants to ", "", 1).rstrip(".")
            tips.append(f"There are two good plans: to {g1}, or to {g2}. "
                        "Let the students argue for one, then compare them on the board.")
        elif a == "Teach both sides' goals":
            og = report["goals"]["goals"].get("black" if side_key == "white" else "white") or []
            if goals and og:
                tips.append(f"Ask what each side wants. The lesson is how {me}'s plan and {opp}'s plan "
                            "get in each other's way.")
        elif a == "Teach the mechanism, then the conditions":
            tips.append("There is a concrete tactic here. Show how it works, then change one thing in a contrast "
                        "position to show when it stops working.")
        elif a == "Teach the underlying positional understanding":
            tips.append("Stronger and weaker players choose differently here. Use it to teach the idea behind the "
                        "stronger players' choice.")
        elif a == "Teach through composition and comparison":
            tips.append("Use a contrast position: the same position with one thing changed, where the right move is different.")
    if tips:
        out.append({"title": "How to teach it", "text": " ".join(tips)})
    return out
