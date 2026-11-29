"""The teacher's script: the panel's verified facts said in plain words a teacher can read out.

Every sentence is filled from data the engines already produced (evaluation, goals, obstacles,
likely moves at the rating, traps, hidden resources, the five elements). Nothing is added that
the data does not contain; when a fact is missing, its sentence is left out.
"""
from __future__ import annotations

import chess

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
        return f"{side} wants to stop {opp} from trying to {inner}."
    g = (g.replace("the opponent's", f"{opp}'s").replace("opponent's", f"{opp}'s").replace("the opponent", opp)
          .replace("our own", "its own").replace(" our ", " its "))
    return f"{side} wants to {g}."


def _plain_line(moves: list[str], n: int = 3) -> str:
    return " ".join(moves[:n])


def build(fen: str, rating: int, report: dict, likely: list[dict], tempting: dict | None,
          effect: tuple[str | None, str | None], best_san: str, p_best: float) -> list[dict]:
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
    edges = []
    for el, d in prof.items():
        if d["verdict"] != "level":
            who = "White" if d["edge"] > 0 else "Black"
            edges.append(ELEMENT_PHRASE[el].format(side=who))
    tb = ev.get("tablebase")
    if tb:
        o = tb.get("outcome", "")
        text = ("With perfect play this is a draw." if "draw" in o or "cursed" in o or "blessed" in o
                else f"With perfect play {me if o == 'win' else opp} wins.")
    else:
        text = eval_words(cp_white)
    if edges:
        text += " " + (edges[0][0].upper() + edges[0][1:]) + (f", and {edges[1]}" if len(edges) > 1 else "") + "."
    else:
        text += " Strategically, nothing is clearly out of balance."
    out.append({"title": "The position", "text": f"{me} to move. {text}"})

    # 2. what the side to move wants, and whether it works yet
    goals = report["goals"]["goals"].get(side_key) or []
    if goals:
        g = goals[0]
        t = goal_sentence(g["name"], me)
        plan = (g.get("hierarchy") or {}).get("plan")
        if plan:
            t += f" The plan: {plan[0].lower() + plan[1:]}."
        ob = next((o for o in report.get("obstacles", []) if o.get("goal") == g["name"]), None)
        if ob and ob.get("status") == "tactically prevented":
            t += (f" The natural way is {ob['desired_action']}, but it does not work yet: "
                  f"{opp} answers {_plain_line(ob['obstacle']['refutation'])}.")
            if ob.get("preparation"):
                p = ob["preparation"]
                t += f" First {me} needs {p['move']}; after {p['move']} {p['reply']}, {p['then']} works."
        elif ob and ob.get("status") == "executable now":
            t += f" It can be done right away with {ob['desired_action']}."
        og = report["goals"]["goals"].get("black" if side_key == "white" else "white") or []
        if og:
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

    # 4. the trap
    if tempting:
        line = tempting.get("refutation") or []
        t = (f"{how_often(tempting['probability']).capitalize()} play {tempting['move']} here. It looks natural, "
             f"but {tempting['why']}.")
        if line:
            t += f" {opp} answers {_plain_line(line)}."
        out.append({"title": "Watch out for", "text": t})

    # 5. the hidden idea
    if p_best < 0.15:
        el, st = effect
        t = f"The strongest move is {best_san}, and at this level {finds(p_best)}."
        if st:
            t += f" What it does: {st}."
        out.append({"title": "The hidden idea", "text": t})

    # 6. how to teach it
    decisions = report.get("teaching_decisions") or []
    lvl = report["level"]["name"]
    tips = []
    for d in decisions[: 1 if lvl == "beginner" else 2]:
        a = d["approach"]
        if a == "Teach preparation and move order" and goals:
            ob = next((o for o in report.get("obstacles", []) if o.get("status") == "tactically prevented"), None)
            if ob:
                aim = goal_sentence(ob["goal"], me).replace(f"{me} wants to ", "", 1).rstrip(".")
                tips.append(f"{me} would also like to {aim}. Let the students try {ob['desired_action']}, show together "
                            f"why it fails ({opp} answers {_plain_line(ob['obstacle']['refutation'])}), then ask what has to be "
                            "prepared first.")
        elif a == "Teach recognition of tactical dangers" and tempting:
            tips.append(f"Before revealing anything, ask which move each student would play. If someone picks "
                        f"{tempting['move']}, let them find {opp}'s answer themselves.")
        elif a == "Teach practical decision-making":
            tips.append("This is a hard position to play. Teach a checking routine: what does the opponent threaten, "
                        "what are my candidate moves, what is the best reply to each?")
        elif a == "Teach discovery of hidden resources":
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
