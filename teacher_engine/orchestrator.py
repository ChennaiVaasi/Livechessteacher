"""Teacher Engine orchestrator: interpret · prioritise · explain · demonstrate.

A conventional engine answers "what is the best move?". This answers
"what does a human need to understand to play this position well?" by combining the
Strategic Goal, Tactical Landscape and Practical Value engines and deciding WHAT TO TEACH.
"""
from __future__ import annotations

import chess

from .core import analyse, rt
from .goals import detect_goals
from .practical import practical_value
from .tactics import goal_obstacles, landscape


def _level(rating: int) -> dict:
    if rating < 1300:
        return {"name": "beginner", "max_points": 2, "style": "one idea at a time, concrete and visual"}
    if rating < 1900:
        return {"name": "intermediate", "max_points": 3, "style": "goal first, then the tactical check"}
    return {"name": "advanced", "max_points": 5, "style": "comparative judgement and exceptions"}


def position_report(fen: str, rating: int = 1600) -> dict:
    board = chess.Board(fen)
    side = "white" if board.turn else "black"
    goals = detect_goals(fen, top_n=4)
    tac = landscape(fen, rating)
    obstacles = goal_obstacles(fen, side, goals)
    prac = practical_value(fen, rating, goals=goals, tactics=tac)
    a = analyse(board, rating, top=8)
    decisions = decide(goals, tac, prac, obstacles, a, side)
    lvl = _level(rating)
    my, opp = goals["goals"][side], goals["goals"]["black" if side == "white" else "white"]
    th_against = tac["threats"]["against_us"]["threats"]
    values = {
        "strategic": f"Aim: {my[0]['name']}" + (f"; also {my[1]['name'].lower()}" if len(my) > 1 else ""),
        "tactical": (f"Opportunity: {tac['opportunities'][0]['move']} ({', '.join(tac['opportunities'][0]['motifs'])})"
                     if tac["opportunities"] else "No forcing sequence beats quiet play."),
        "practical": f"{prac['label']} — {prac['p_find_acceptable']:.0%} find an acceptable move at {rating}",
        "move": f"{a['evaluation']['best_move']} ({a['evaluation']['display_stm']})",
        "plan": (my[0].get("hierarchy") or {}).get("plan"),
        "preparatory": next((o["reassessment"] for o in obstacles if o["status"] == "tactically prevented"), None),
        "preventive": (f"Opponent wants: {opp[0]['name']}" + (f"; it threatens {th_against[0]['move']}" if th_against else "")),
        "temporal": next((f"{g['name']}: {g['urgency_evidence']}" for g in my if g["U"] >= 0.7), "No immediate urgency."),
        "risk": (f"Natural mistake {tac['traps']['traps'][0]['move']} loses to {' '.join(tac['traps']['traps'][0]['refutation'][:3])}"
                 if tac["traps"]["traps"] else "No high-probability natural mistake."),
        "comparative": "Use Compose → minimal contrast to show where the same idea fails.",
    }
    acc = set(prac.get("acceptable_moves") or [])
    cmp_name = a["human"].get("compare_model")
    models = {"primary": a["human"]["model"], "compare": cmp_name,
              "rows": [{"move": c["san"], "primary": c["probability"], "compare": c.get("probability_compare"),
                        "loss": round(c["loss"], 3), "tag": c["tag"]} for c in a["candidates"][:8]],
              "p_find_acceptable_compare": (round(sum(c.get("probability_compare") or 0 for c in a["candidates"]
                                                      if c["san"] in acc), 4) if cmp_name else None)}
    return {"fen": fen, "to_move": side, "rating": rating, "level": lvl, "models": models,
            "teaching_decisions": decisions[: lvl["max_points"]], "all_decisions": decisions,
            "values": values, "goals": goals, "tactics": tac, "obstacles": obstacles, "practical": prac,
            "evaluation": a["evaluation"],
            "provenance": {"evaluator": rt().evaluator.name, "human_model": rt().predictor.name},
            "limitation": "The human model predicts behaviour, not reasons; reasons here come from verified lines, "
                          "features and controlled comparisons, and are flagged for coach review."}


def decide(goals, tac, prac, obstacles, a, side) -> list[dict]:
    """Map position characteristics to teaching approaches (PRD §5), ranked by educational weight."""
    out = []
    my = goals["goals"][side]
    prevented = [o for o in obstacles if o["status"] == "tactically prevented"]
    if my and prevented:
        o = prevented[0]
        out.append({"characteristic": "Clear strategic goal but difficult execution",
                    "approach": "Teach preparation and move order", "experience": "guided discovery",
                    "weight": 0.9 + (0.1 if o.get("preparation") else 0),
                    "evidence": f"Goal '{o['goal']}': {o['desired_action']} fails now ({' '.join(o['obstacle']['refutation'][:3])})"
                                + (f"; {o['reassessment']}" if o.get("preparation") else "")})
    traps = tac["traps"]["traps"]
    tempting = [t for t in traps if t["trap_score"] >= 0.01]
    if len(tempting) >= 2 or (tempting and tempting[0]["trap_score"] > 0.03):
        out.append({"characteristic": "Many tempting tactical mistakes", "approach": "Teach recognition of tactical dangers",
                    "experience": "prediction exercise", "weight": 0.6 + min(0.4, sum(t["trap_score"] for t in tempting) * 5),
                    "evidence": "; ".join(f"{t['move']} ({t['probability']:.0%} play it, {t['kind']})" for t in tempting[:3])})
    if prac["ease"] < 0.45:
        out.append({"characteristic": "Difficult position to play", "approach": "Teach practical decision-making",
                    "experience": "comparative lesson", "weight": 0.7 - prac["ease"] / 2,
                    "evidence": "; ".join(prac["reasons_hard"][:3])})
    res = tac["resources"]
    if res:
        r = res[0]
        out.append({"characteristic": "Strong move with low human probability", "approach": "Teach discovery of hidden resources",
                    "experience": "guided discovery", "weight": 0.65 + (0.2 if r["only_move"] else 0),
                    "evidence": f"{r['move']} ({r['kind']}) — only {r['probability']:.0%} of players find it"})
    if len(my) >= 2 and my[0].get("F") and my[1].get("F") and abs(my[0]["G"] - my[1]["G"]) < 0.15 \
            and my[0]["F"] > 0.5 and my[1]["F"] > 0.5:
        out.append({"characteristic": "Multiple viable plans", "approach": "Teach comparative judgement",
                    "experience": "comparative lesson", "weight": 0.6,
                    "evidence": f"'{my[0]['name']}' (G={my[0]['G']}) vs '{my[1]['name']}' (G={my[1]['G']})"})
    if goals["conflicts"]:
        c = goals["conflicts"][0]
        out.append({"characteristic": "Strategic conflict between the players", "approach": "Teach both sides' goals",
                    "experience": "visual explanation", "weight": 0.55,
                    "evidence": f"White: {c['white']} vs Black: {c['black']}. {c['explanation']}"})
    if tac["opportunities"]:
        o = tac["opportunities"][0]
        out.append({"characteristic": "Concrete tactical opportunity", "approach": "Teach the mechanism, then the conditions",
                    "experience": "prediction exercise", "weight": 0.75,
                    "evidence": f"{o['move']}: {', '.join(o['motifs'])} — {'; '.join(o['detail'][:1])}"})
    if a["human"]["expertise_gap"] > 0.35:
        out.append({"characteristic": "Expertise gap", "approach": "Teach the underlying positional understanding",
                    "experience": "comparative lesson", "weight": 0.5,
                    "evidence": f"move preferences differ by {a['human']['expertise_gap']:.0%} between rating bands"})
    out.append({"characteristic": "Small differences change the decision", "approach": "Teach through composition and comparison",
                "experience": "comparative lesson", "weight": 0.35,
                "evidence": "available for any position via minimal-contrast composition"})
    out.sort(key=lambda d: -d["weight"])
    for d in out:
        d["weight"] = round(d["weight"], 3)
    return out
