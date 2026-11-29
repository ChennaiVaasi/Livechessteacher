"""Engines D–G + Teaching Experience Generator:
comparative reasoning, teaching-opportunity detection, plan simulation,
evidence-grounded explanation and lesson/storyboard generation."""
from __future__ import annotations

import io
import random

import chess
import chess.pgn

from . import features as F
from .compose import compose, validate_position
from .core import analyse, concept_from_objective, move_evals, move_matches_concept, rt, win_prob_gap
from .evaluator import expected_score, fmt_cp
from .human import expertise_gap

# ============================================================================ Engine D — compare
def compare_moves(fen: str, moves: list[str], rating: int = 1600) -> dict:
    board = chess.Board(fen)
    evs = {e["uci"]: e for e in move_evals(board)}
    a = analyse(board, rating)
    probs = {c["uci"]: c["probability"] for c in a["candidates"]}
    f0 = F.extract(board)
    out = []
    for mv in moves:
        m = _parse(board, mv)
        b = board.copy()
        san = board.san(m)
        b.push(m)
        f1 = F.extract(b)
        e = evs.get(m.uci())
        out.append({"move": san, "uci": m.uci(), "fen_after": b.fen(), "eval": e["display"] if e else None,
                    "cp": e["cp"] if e else None, "probability": probs.get(m.uci()),
                    "pv": e["pv"] if e else [], "delta": F.delta(f0, f1)})
    out.sort(key=lambda x: -(x["cp"] or -1e9))
    if len(out) >= 2 and out[0]["cp"] is not None and out[-1]["cp"] is not None:
        gap = expected_score(out[0]["cp"]) - expected_score(out[-1]["cp"])
    else:
        gap = None
    return {"type": "move_vs_move", "fen": fen, "moves": out, "expected_score_gap": gap,
            "verdict": _verdict(out, gap), "evaluator": rt().evaluator.name}


def _verdict(out, gap):
    if gap is None:
        return None
    if gap < 0.03:
        return f"{out[0]['move']} and {out[-1]['move']} are objectively close (Δ expected score {gap:.0%})."
    return f"{out[0]['move']} is better than {out[-1]['move']} by {gap:.0%} expected score."


def compare_positions(fens: list[str], rating: int = 1600, concept: str | None = None) -> dict:
    boards = [chess.Board(f) for f in fens]
    feats = [F.extract(b) for b in boards]
    infos = []
    for b, f in zip(boards, feats):
        evs = move_evals(b)
        info = {"fen": b.fen(), "best_move": evs[0]["san"] if evs else None, "best_uci": evs[0]["uci"] if evs else None,
                "eval": evs[0]["display"] if evs else None, "cp": evs[0]["cp"] if evs else None}
        if concept:
            for e in evs:
                if move_matches_concept(b, chess.Move.from_uci(e["uci"]), concept):
                    info["concept_move"] = e["san"]
                    info["concept_move_loss"] = round(expected_score(evs[0]["cp"]) - expected_score(e["cp"]), 4)
                    break
        a = analyse(b, rating, fast=True, top=5)
        info["human_top"] = a["candidates"][0]["san"] if a.get("candidates") else None
        info["human_metrics"] = a.get("human", {}).get("metrics")
        infos.append(info)
    pairs = []
    for i in range(1, len(boards)):
        d = F.delta(feats[0], feats[i])
        board_diff = _board_diff(boards[0], boards[i])
        decision_changed = infos[0]["best_uci"] != infos[i]["best_uci"]
        pairs.append({"from": 0, "to": i, "board_diff": board_diff, "decision_changed": decision_changed,
                      "delta": d, "explanatory_features": d["scalar_changes"][:6],
                      "summary": _pair_summary(infos[0], infos[i], board_diff, d, decision_changed)})
    return {"type": "position_vs_position", "positions": infos, "comparisons": pairs,
            "features": [{k: v for k, v in f.items() if k != "control"} | {"heat": f["control"]["heat"]} for f in feats],
            "evaluator": rt().evaluator.name}


def _board_diff(a: chess.Board, b: chess.Board):
    diff = []
    for s in chess.SQUARES:
        pa, pb = a.piece_at(s), b.piece_at(s)
        if pa != pb:
            diff.append({"square": chess.square_name(s), "before": pa.symbol() if pa else None,
                         "after": pb.symbol() if pb else None})
    if a.turn != b.turn:
        diff.append({"square": "side to move", "before": "white" if a.turn else "black", "after": "white" if b.turn else "black"})
    return diff


def _pair_summary(i0, i1, bd, d, changed):
    changes = ", ".join(f"{x['square']}: {x['before'] or '·'}→{x['after'] or '·'}" for x in bd[:4])
    s = f"Board difference: {changes or 'none'}. "
    if changed:
        s += f"The best move changes from {i0['best_move']} to {i1['best_move']}. "
    else:
        s += f"The best move stays {i0['best_move']}. "
    if d["scalar_changes"]:
        top = d["scalar_changes"][0]
        s += f"Largest feature change: {top['label']} {top['before']}→{top['after']}."
    return s


def _parse(board, mv):
    try:
        m = chess.Move.from_uci(mv)
        if m in board.legal_moves:
            return m
    except ValueError:
        pass
    return board.parse_san(mv)


# ============================================================================ Engine E — detect
def detect(pgn_text: str, rating: int = 1500, perspective: str = "both", max_moments: int = 6,
           max_plies: int = 120, weights: dict | None = None) -> dict:
    game = chess.pgn.read_game(io.StringIO(pgn_text))
    if game is None:
        raise ValueError("Could not parse PGN")
    w = {"alpha": 1.0, "beta": 0.5, "gamma": 0.6, "delta": 0.3, **(weights or {})}
    headers = dict(game.headers)
    node, board = game, game.board()
    moments, ply = [], 0
    prev_feat = F.extract(board)
    while node.variations and ply < max_plies:
        nxt = node.variation(0)
        move = nxt.move
        side = "white" if board.turn else "black"
        if perspective in ("both", side) and not board.is_game_over():
            evs = move_evals(board, fast=True)
            a = analyse(board, rating, fast=True, top=6)
            m = a["human"]["metrics"]
            played = next((e for e in evs if e["uci"] == move.uci()), None)
            loss = expected_score(evs[0]["cp"]) - expected_score(played["cp"]) if played else 0
            b2 = board.copy()
            b2.push(evs[0]["uci"] and chess.Move.from_uci(evs[0]["uci"]))
            vis = min(1.0, F.delta(prev_feat, F.extract(b2))["magnitude"] / 12)
            R = m.get("expected_regret", 0)
            C = min(1.0, win_prob_gap(evs) * 4)
            G = a["human"]["expertise_gap"]
            T = w["alpha"] * R * 4 + w["beta"] * C + w["gamma"] * G + w["delta"] * vis
            detectors = []
            probs = {c["uci"]: c["probability"] for c in a["candidates"]}
            human_top = a["candidates"][0]
            if human_top["uci"] != evs[0]["uci"] and human_top["loss"] > 0.05:
                detectors.append("human–engine disagreement")
            if probs.get(evs[0]["uci"], 0) < 0.08 and C > 0.15:
                detectors.append("hidden opportunity")
            if m.get("temptation_score", 0) > 0.35:
                detectors.append("tempting mistake")
            if G > 0.35:
                detectors.append("expertise gap")
            if loss > 0.1:
                detectors.append("played move lost ground")
            if vis > 0.6:
                detectors.append("strategic transformation")
            moments.append({
                "ply": ply, "move_number": board.fullmove_number, "side": side, "fen": board.fen(),
                "played": board.san(move), "played_uci": move.uci(), "played_loss": round(loss, 4),
                "best_prob": round(probs.get(evs[0]["uci"], 0.0), 4),
                "best": evs[0]["san"], "best_uci": evs[0]["uci"], "best_eval": evs[0]["display"], "pv": evs[0]["pv"],
                "human_top": human_top["san"], "human_top_prob": human_top["probability"],
                "candidates": a["candidates"][:5], "score": round(T, 4),
                "components": {"R": R, "C": round(C, 3), "G": G, "V": round(vis, 3)},
                "detectors": detectors, "original_comment": nxt.comment or None,
                "nags": sorted(nxt.nags), "has_variations": len(node.variations) > 1,
            })
        board.push(move)
        prev_feat = F.extract(board)
        node = nxt
        ply += 1
    ranked = sorted([m for m in moments if m["detectors"]] or moments, key=lambda m: -m["score"])
    picked = []
    for m in ranked:
        if any(abs(m["ply"] - p["ply"]) <= 3 and set(m["detectors"]) == set(p["detectors"]) for p in picked):
            continue
        picked.append(m)
        if len(picked) >= max_moments:
            break
    picked.sort(key=lambda m: m["ply"])
    return {"headers": headers, "plies_scanned": ply, "moments": picked,
            "all_scores": [{"ply": m["ply"], "score": m["score"], "side": m["side"]} for m in moments],
            "scanned": [{k: m[k] for k in ("ply", "move_number", "side", "fen", "played", "played_uci", "played_loss",
                                           "best", "best_uci", "best_eval", "best_prob", "detectors")} for m in moments],
            "evaluator": rt().evaluator.name, "human_model": rt().predictor.name,
            "note": "Scan uses a fast search budget; re-check selected moments with /evaluate before publishing."}


# ============================================================================ Engine F — simulate
def _pick(board, policy, rating, rng, sample):
    if policy == "engine":
        return chess.Move.from_uci(move_evals(board, fast=True)[0]["uci"])
    a = analyse(board, rating, fast=True, top=40)
    cands = a["candidates"]
    if not sample:
        return chess.Move.from_uci(cands[0]["uci"])
    r, acc = rng.random(), 0.0
    for c in cands:
        acc += c["probability"]
        if r <= acc:
            return chess.Move.from_uci(c["uci"])
    return chess.Move.from_uci(cands[0]["uci"])


def simulate(fen: str, mode: str = "maia_vs_stockfish", plies: int = 8, branches: int = 3, rating: int = 1500,
             forced_plan: list[str] | None = None, seed: int = 1) -> dict:
    """mode: maia_vs_maia | stockfish_vs_stockfish | maia_vs_stockfish | stockfish_vs_maia | forced_plan.
    The first named policy plays the side to move."""
    start = chess.Board(fen)
    f0 = F.extract(start)
    pol = {"maia_vs_maia": ("human", "human"), "stockfish_vs_stockfish": ("engine", "engine"),
           "maia_vs_stockfish": ("human", "engine"), "stockfish_vs_maia": ("engine", "human"),
           "forced_plan": ("plan", "engine")}[mode]
    out = []
    for bi in range(branches):
        rng = random.Random(seed + bi)
        b = start.copy()
        line, frames = [], []
        plan = list(forced_plan or [])
        for i in range(plies):
            if b.is_game_over():
                break
            who = pol[i % 2]
            if who == "plan":
                if not plan:
                    who = "engine"
                else:
                    try:
                        m = _parse(b, plan.pop(0))
                    except ValueError:
                        line.append({"error": "plan move illegal here", "ply": i})
                        break
            if who != "plan":
                m = _pick(b, who, rating, rng, sample=bi > 0)
            san = b.san(m)
            b.push(m)
            line.append(san)
            frames.append({"fen": b.fen(), "move": san, "by": who})
        cp, pv = rt().evaluator.evaluate(b)
        cp_white = cp if b.turn else -cp
        out.append({"branch": bi, "moves": line, "frames": frames, "final_fen": b.fen(),
                    "final_eval_white": fmt_cp(cp_white), "final_cp_white": cp_white,
                    "delta": F.delta(f0, F.extract(b))})
    return {"mode": mode, "start_fen": fen, "branches": out, "evaluator": rt().evaluator.name,
            "human_model": rt().predictor.name,
            "caveat": "Simulated human continuations show likely practical outcomes; they are not proof "
                      "that a move is objectively sound."}


# ============================================================================ explain (guardrailed)
def explain(fen: str, move: str | None = None, alternative: str | None = None, rating: int = 1600) -> dict:
    """Evidence-grounded explanation. Every statement carries its evidence source; the engine abstains
    when it cannot support a strategic claim."""
    board = chess.Board(fen)
    evs = move_evals(board)
    by = {e["uci"]: e for e in evs}
    m = _parse(board, move) if move else chess.Move.from_uci(evs[0]["uci"])
    alt = _parse(board, alternative) if alternative else None
    if alt is None:
        a = analyse(board, rating)
        for c in a["candidates"]:
            if c["uci"] != m.uci():
                alt = chess.Move.from_uci(c["uci"])
                break
    statements, flags = [], []
    em = by[m.uci()]
    statements.append({"text": f"{em['san']} evaluates {em['display']} for the side to move; main line {' '.join(em['pv'][:5])}.",
                       "evidence": "engine", "source": rt().evaluator.name})
    tb = rt().tablebase.probe(board)
    if tb:
        statements.append({"text": f"Tablebase: the position is a {tb['outcome']} for the side to move.",
                           "evidence": "tablebase", "source": "syzygy"})
    f0 = F.extract(board)
    b1 = board.copy(); b1.push(m)
    d1 = F.delta(f0, F.extract(b1))
    mover = "white" if board.turn else "black"
    for c in d1["scalar_changes"][:4]:
        if c["key"] == "material_balance":
            continue
        statements.append({"text": f"After {em['san']}: {c['label']} {c['before']} → {c['after']}.",
                           "evidence": "feature", "source": "feature-engine"})
    for k, v in d1["set_changes"].items():
        if v["gained"]:
            statements.append({"text": f"{k.replace('_', ' ')} gained: {', '.join(v['gained'][:4])}.",
                               "evidence": "feature", "source": "feature-engine"})
    if alt is not None:
        ea = by[alt.uci()]
        gap = expected_score(em["cp"]) - expected_score(ea["cp"])
        b2 = board.copy(); b2.push(alt)
        d2 = F.delta(f0, F.extract(b2))
        if abs(gap) < 0.03:
            statements.append({"text": f"{ea['san']} is objectively about as good ({ea['display']}); the difference is a matter of style.",
                               "evidence": "engine", "source": rt().evaluator.name})
        else:
            better, worse = (em, ea) if gap > 0 else (ea, em)
            statements.append({"text": f"{better['san']} is better than {worse['san']} by {abs(gap):.0%} expected score. "
                                       f"After {worse['san']}, a key line is {' '.join(worse['pv'][:5])}.",
                               "evidence": "engine", "source": rt().evaluator.name})
        diff_keys = {c["key"]: c for c in d2["scalar_changes"]}
        for c in d1["scalar_changes"][:6]:
            o = diff_keys.get(c["key"])
            if o is None or o["after"] != c["after"]:
                statements.append({"text": f"Difference: {c['label']} is {c['after']} after {em['san']} "
                                           f"but {o['after'] if o else c['before']} after {ea['san']}.",
                                   "evidence": "feature-contrast", "source": "feature-engine"})
                break
    a = analyse(board, rating, fast=True)
    p = next((c["probability"] for c in a["candidates"] if c["uci"] == m.uci()), None)
    if p is not None:
        statements.append({"text": f"Estimated chance a {rating}-rated player chooses {em['san']}: {p:.0%}.",
                           "evidence": "human-model", "source": rt().predictor.name,
                           "hypothesis": True})
    strategic = [s for s in statements if s["evidence"] in ("feature", "feature-contrast")]
    abstain = False
    if not strategic:
        abstain = True
        flags.append("No measurable strategic feature change supports a positional explanation.")
    if not rt().evaluator.is_strong:
        flags.append("Evaluations come from the fallback searcher, not Stockfish — coach review required.")
    if rt().predictor.source not in ("maia3", "own", "custom"):
        flags.append("Human likelihoods are heuristic estimates, not Maia-3 output.")
    return {"fen": fen, "move": em["san"], "alternative": by[alt.uci()]["san"] if alt else None,
            "statements": statements, "abstain_strategic_claim": abstain, "flags": flags,
            "needs_coach_review": bool(flags),
            "overlays": {"arrows": [[chess.square_name(m.from_square), chess.square_name(m.to_square), "good"]]
                         + ([[chess.square_name(alt.from_square), chess.square_name(alt.to_square), "bad"]] if alt else []),
                         "squares_gained": [x["square"] for x in d1["control_shift"] if x["after"] * (1 if mover == 'white' else -1) > 0][:12]}}


# ============================================================================ lessons / storyboards
PRINCIPLES = {
    "central_pawn_advance": ("Advance a central pawn only when it gains something concrete.",
                             "An advance releases tension and gives up squares behind it permanently."),
    "pawn_break": ("Prepare a pawn break so that, when the position opens, your pieces are the ones that benefit.",
                   "A break played before the pieces are ready often opens lines for the opponent."),
    "development": ("Develop pieces toward the centre before starting operations.",
                    "Concrete tactics can justify breaking the rule."),
    "centralisation": ("Centralised pieces influence both wings.", "A central square is only good if the piece cannot be chased away."),
    "open_file": ("Rooks belong on open files — but only if there is an entry square.", "An open file with no entry point achieves little."),
    "outpost": ("Occupy squares the opponent's pawns can never attack.", "An outpost without targets is just a nice square."),
    "king_safety": ("Count attackers and defenders near the king before committing.", "Pawn moves in front of your king create permanent holes."),
    "passed_pawn": ("In king-and-pawn endings, king activity and the opposition decide the result.", "Tablebases decide exact outcomes."),
    "prophylaxis": ("Ask what your opponent wants before choosing your move.", "Prophylaxis is wasted if there is no real threat."),
    "restriction": ("Reduce the opponent's useful squares before attacking.", "Restriction must be verified against concrete counterplay."),
}


def _arrow(board, uci, kind):
    m = chess.Move.from_uci(uci)
    return [chess.square_name(m.from_square), chess.square_name(m.to_square), kind]


def storyboard(fen: str, moves: list[str]) -> list[dict]:
    """Every frame: exact position, move, changed features, overlays and an explanation (§10)."""
    b = chess.Board(fen)
    frames = [{"index": 0, "fen": b.fen(), "move": None, "changes": [], "overlays": {"heat": F.extract(b)["control"]["heat"]},
               "text": "Starting position."}]
    prev = F.extract(b)
    for i, mv in enumerate(moves, 1):
        try:
            m = _parse(b, mv)
        except ValueError:
            break
        san = b.san(m)
        b.push(m)
        cur = F.extract(b)
        d = F.delta(prev, cur)
        top = [c for c in d["scalar_changes"] if c["key"] != "material_balance"][:3]
        text = f"{san}: " + ("; ".join(f"{c['label']} {c['before']}→{c['after']}" for c in top) if top else "no major structural change.")
        frames.append({"index": i, "fen": b.fen(), "move": san, "uci": m.uci(), "changes": d["scalar_changes"][:6],
                       "set_changes": d["set_changes"],
                       "overlays": {"arrows": [[chess.square_name(m.from_square), chess.square_name(m.to_square), "move"]],
                                    "heat": cur["control"]["heat"],
                                    "highlight": [x["square"] for x in d["control_shift"]][:16]},
                       "text": text})
        prev = cur
    return frames


def _goal_steps(fen: str, rating: int) -> list[dict]:
    """Goal prediction and 'see the destination' — the student sees where to go before the route."""
    from .goals import compose_goal, goal_exercise
    try:
        ex = goal_exercise(fen, rating=rating)
    except Exception:  # noqa: BLE001 - lessons still work without the goal layer
        return []
    g = ex["stages"][0]
    correct = next(o for o in g["options"] if o["correct"])
    steps = [{"kind": "goal", "title": "What are you trying to achieve?", "fen": fen,
              "question": g["question"] + (f" ({g['context']})" if g.get("context") else ""),
              "options": [{"san": o["text"], "uci": None, "correct": o["correct"], "feedback": o["feedback"]}
                          for o in g["options"]]}]
    cg = compose_goal(fen, correct["id"], ex["side"])
    pos = cg["positions"]
    target = pos.get("desired") or {}
    steps.append({"kind": "destination", "title": "See the destination", "fen": target.get("fen") or pos["idealised"]["fen"],
                  "pair_fen": fen, "idealised_fen": pos["idealised"]["fen"],
                  "text": f"Goal: {cg['hierarchy']['goal']}. Plan: {cg['hierarchy']['plan']}. "
                          + (target.get("text") or "") + f" Then: {cg['hierarchy']['exploitation']}.",
                  "classification": target.get("classification", "idealised_composition"),
                  "failed": pos.get("failed"), "route_viable": cg["route_viable"]})
    return steps


def lesson(objective: str | None = None, fen: str | None = None, rating: int = 1600, concept: str | None = None) -> dict:
    """Standard 7-step lesson (§11) with prediction questions and storyboard."""
    concept = concept or concept_from_objective(objective)
    if not fen:
        from .compose import SEEDS
        fen = SEEDS.get(concept, SEEDS["pawn_break"])[0]
    board = chess.Board(fen)
    a = analyse(board, rating)
    best = a["evaluation"]
    cands = a["candidates"]
    natural = next((c for c in cands if c["uci"] != best["best_uci"]), None)
    options = []
    for c in [next(c for c in cands if c["uci"] == best["best_uci"])] + [c for c in cands if c["uci"] != best["best_uci"]][:3]:
        options.append({"san": c["san"], "uci": c["uci"], "correct": c["uci"] == best["best_uci"],
                        "feedback": f"{c['san']}: {c['display']} ({c['tag']}). Chosen by ~{c['probability']:.0%} of {rating}-rated players."})
    random.Random(hash(fen) & 0xffff).shuffle(options)
    steps = [
        {"step": 1, "kind": "present", "title": "Look at the position", "fen": fen,
         "text": f"{a['turn'].capitalize()} to move. No evaluation yet — what is the position about?"},
        *_goal_steps(fen, rating),
        {"step": 2, "kind": "predict", "title": "Predict the move", "fen": fen, "question": "Which move would you play?",
         "options": options},
        {"step": 3, "kind": "reveal", "title": "See the consequences", "fen": fen,
         "frames": storyboard(fen, best["pv"][:6]),
         "text": f"Best is {best['best_move']} ({best['display_stm']} for the side to move)."
                 + (f" The natural {natural['san']} scores {natural['display']}." if natural else "")},
    ]
    comp = compose(objective, fen, rating, "minimal_contrast", {"preserve_material": True, "search_width": 60, "beam": 12}, count=1)
    if comp["positions"]:
        c = comp["positions"][0]
        cb = chess.Board(c["fen"])
        ca = analyse(cb, rating, top=4)
        copt = []
        for cc in ca["candidates"][:4]:
            copt.append({"san": cc["san"], "uci": cc["uci"], "correct": cc["uci"] == ca["evaluation"]["best_uci"],
                         "feedback": f"{cc['san']}: {cc['display']} ({cc['tag']})."})
        if not any(o["correct"] for o in copt):
            copt[-1] = {"san": ca["evaluation"]["best_move"], "uci": ca["evaluation"]["best_uci"], "correct": True,
                        "feedback": f"{ca['evaluation']['best_move']}: best."}
        steps.append({"step": 4, "kind": "contrast", "title": "One thing changes", "fen": c["fen"], "pair_fen": fen,
                      "text": f"Composed position ({c['mutation']}). {c.get('contrast', '')}.",
                      "classification": "artificial_composition",
                      "compare": compare_positions([fen, c["fen"]], rating, concept)["comparisons"][0]["summary"]})
        steps.append({"step": 5, "kind": "predict", "title": "Predict again", "fen": c["fen"],
                      "question": "Does the same idea still work? Choose the best move.", "options": copt})
    else:
        steps.append({"step": 4, "kind": "contrast", "title": "Contrast unavailable", "fen": fen,
                      "text": "The composition engine abstained: no verified minimal contrast was found for this seed.",
                      "abstained": True})
    rule, limit = PRINCIPLES.get(concept, ("", ""))
    steps.append({"step": 6, "kind": "principle", "title": "The principle", "fen": fen,
                  "text": rule, "conditions": limit,
                  "evidence": explain(fen, best["best_uci"], natural["uci"] if natural else None, rating)["statements"]})
    from .compose import SEEDS
    transfer = [s for s in SEEDS.get(concept, []) if s != fen]
    if transfer:
        steps.append({"step": 7, "kind": "transfer", "title": "Transfer", "fen": transfer[0],
                      "question": "Same idea, new position. Find the move.",
                      "answer": move_evals(chess.Board(transfer[0]))[0]["san"]})
    for i, s in enumerate(steps, 1):
        s["step"] = i
    return {"objective": objective, "concept": concept, "rating": rating, "steps": steps,
            "framework": ["understand the position", "identify the problem", "establish a goal", "visualise the desired position",
                          "formulate a plan", "predict the opponent's resistance", "select a move", "reassess the goal"],
            "provenance": {"evaluator": rt().evaluator.name, "human_model": rt().predictor.name},
            "review_status": "draft — requires coach approval"}
