"""Tactical Landscape Engine + strategic/tactical interaction + tactical composition.

This does not hunt for puzzles: it maps the tactical possibilities and dangers of any position:
threats, opportunities, latent tactics, natural-move traps (T = P_human × L × C), poisoned
material, defensive dependencies, constraints on strategic plans, hidden resources, tactical
transformations, move-order traps, illusions and mutual possibilities.

Stockfish verifies consequences; the *mechanism* labels come from custom detectors and are
reported with a confidence, for coach validation.
"""
from __future__ import annotations

import random

import chess

from . import features as F
from .core import analyse, move_evals, rt
from .evaluator import PIECE_VALUE, expected_score, fmt_cp

NAMES = {chess.WHITE: "white", chess.BLACK: "black"}
PNAME = {chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.BISHOP: "bishop", chess.ROOK: "rook",
         chess.QUEEN: "queen", chess.KING: "king"}


def _mat(b: chess.Board, color: bool) -> int:
    return sum(PIECE_VALUE[p.piece_type] * (1 if p.color == color else -1) for p in b.piece_map().values())


def _play(b: chess.Board, sans: list[str]) -> list[chess.Board]:
    out, x = [], b.copy()
    for s in sans:
        try:
            x.push_san(s)
        except ValueError:
            break
        out.append(x.copy())
    return out


def _pname(b, sq):
    p = b.piece_at(sq)
    return f"{PNAME[p.piece_type]} on {chess.square_name(sq)}" if p else chess.square_name(sq)


def _swing(b: chess.Board, color: bool, pv: list[str]) -> int:
    """Material change for `color` along the PV (≤6 plies)."""
    boards = _play(b, pv[:6])
    return (_mat(boards[-1], color) - _mat(b, color)) if boards else 0


# ============================================================================ mechanisms
def mechanism(before: chess.Board, move: chess.Move) -> dict:
    """Classify what a forcing move does: fork, pin, discovered attack, back-rank, removal of the defender…"""
    mover = before.turn
    victim_side = not mover
    after = before.copy()
    after.push(move)
    tags, detail = [], []
    piece = after.piece_at(move.to_square)
    if after.is_checkmate():
        return {"motifs": ["checkmate"], "detail": ["the move mates"], "confidence": 1.0}
    # fork: the moved piece attacks ≥2 valuable targets (king counts)
    targets = [s for s in after.attacks(move.to_square)
               if after.piece_at(s) and after.piece_at(s).color == victim_side
               and (after.piece_at(s).piece_type == chess.KING or
                    PIECE_VALUE[after.piece_at(s).piece_type] >= max(300, PIECE_VALUE[piece.piece_type]) or
                    not after.attackers(victim_side, s))]
    if len(targets) >= 2:
        tags.append("fork")
        detail.append(f"the {PNAME[piece.piece_type]} on {chess.square_name(move.to_square)} hits "
                      + " and ".join(_pname(after, s) for s in targets[:3]))
    # discovered attack: a different piece of the mover newly attacks something valuable
    for s in chess.SquareSet(after.occupied_co[mover]):
        if s == move.to_square:
            continue
        new = after.attacks(s) - before.attacks(s)
        hit = [t for t in new if after.piece_at(t) and after.piece_at(t).color == victim_side
               and after.piece_at(t).piece_type in (chess.KING, chess.QUEEN, chess.ROOK)]
        if hit:
            tags.append("discovered attack")
            detail.append(f"moving away uncovers the {_pname(after, s)} against the {_pname(after, hit[0])}")
            break
    # pin
    pins_before = {s for s in chess.SquareSet(before.occupied_co[victim_side]) if before.is_pinned(victim_side, s)}
    pins_after = {s for s in chess.SquareSet(after.occupied_co[victim_side]) if after.is_pinned(victim_side, s)}
    if pins_after - pins_before:
        s = next(iter(pins_after - pins_before))
        tags.append("pin")
        detail.append(f"the {_pname(after, s)} becomes pinned to the king")
    # back rank
    if after.is_check() and piece.piece_type in (chess.ROOK, chess.QUEEN):
        k = after.king(victim_side)
        if k is not None and F._rel_rank(k, victim_side) == 0 and after.legal_moves.count() <= 3:
            tags.append("back-rank")
            detail.append("the king has no flight squares on the back rank")
    # removal of the defender
    if before.is_capture(move):
        cap = before.piece_at(move.to_square)
        if cap:
            guarded = [t for t in before.attacks(move.to_square)
                       if before.piece_at(t) and before.piece_at(t).color == victim_side
                       and len(before.attackers(victim_side, t)) == 1 and before.attackers(mover, t)]
            if guarded:
                tags.append("removal of the defender")
                detail.append(f"the captured {PNAME[cap.piece_type]} was the only guard of the {_pname(before, guarded[0])}")
    if after.is_check() and not tags:
        tags.append("check")
        detail.append("a forcing check")
    # hanging target (simple capture of a loose piece)
    if before.is_capture(move) and not tags:
        cap = before.piece_at(move.to_square)
        if cap and not before.attackers(victim_side, move.to_square):
            tags.append("loose piece")
            detail.append(f"the {PNAME[cap.piece_type]} on {chess.square_name(move.to_square)} was undefended")
    conf = 0.9 if tags and tags[0] not in ("check",) else (0.6 if tags else 0.3)
    return {"motifs": tags or ["forcing sequence"], "detail": detail, "confidence": conf}


def attraction(b: chess.Board, m: chess.Move) -> str:
    p = b.piece_at(m.from_square)
    if b.is_capture(m):
        cap = b.piece_at(m.to_square) or chess.Piece(chess.PAWN, not b.turn)
        defended = bool(b.attackers(not b.turn, m.to_square))
        return f"it wins a {PNAME[cap.piece_type]} that looks {'defended only once' if defended else 'free'}"
    if b.gives_check(m):
        return "it gives check"
    if b.is_castling(m):
        return "castling is a natural safety move"
    if p.piece_type == chess.PAWN and chess.square_file(m.to_square) in (2, 3, 4, 5):
        return "it gains central space"
    if p.piece_type in (chess.KNIGHT, chess.BISHOP) and F._rel_rank(m.from_square, b.turn) == 0:
        return "it develops a piece"
    return "it looks like a natural improving move"


# ============================================================================ detectors
def threats_for(board: chess.Board, color: bool) -> dict:
    """What `color` threatens right now (null-move test when it is not their turn)."""
    b = board.copy(stack=False)
    if b.turn != color:
        if b.is_check():
            return {"side": NAMES[color], "threats": [], "note": "opponent is in check"}
        b.push(chess.Move.null())
    if b.is_game_over():
        return {"side": NAMES[color], "threats": []}
    evs = move_evals(b, fast=True)
    base = evs[0]["cp"]
    quiet_base = next((e["cp"] for e in evs if not ("x" in e["san"] or "+" in e["san"])), base)
    out = []
    loose = F.weaknesses(b, not color)["en_prise"]
    for e in evs[:6]:
        m = chess.Move.from_uci(e["uci"])
        forcing = b.is_capture(m) or b.gives_check(m)
        gain = e["cp"] - quiet_base
        swing = _swing(b, color, e["pv"])
        if forcing and (gain >= 120 or swing >= 150 or abs(e["cp"]) > 90_000):
            mech = mechanism(b, m)
            out.append({"move": e["san"], "uci": e["uci"], "line": e["pv"][:5], "material_swing": swing,
                        "eval_if_allowed": fmt_cp(e["cp"] if color == chess.WHITE else -e["cp"]),
                        "motifs": mech["motifs"], "detail": mech["detail"], "confidence": mech["confidence"]})
    return {"side": NAMES[color], "threats": out[:3], "loose_targets": loose}


def opportunities(board: chess.Board) -> list[dict]:
    """Forcing sequences available now for the side to move that clearly beat quiet play."""
    if board.is_game_over():
        return []
    evs = move_evals(board)
    quiet = next((e for e in evs if not ("x" in e["san"] or "+" in e["san"])), None)
    out = []
    for e in evs[:5]:
        m = chess.Move.from_uci(e["uci"])
        if not (board.is_capture(m) or board.gives_check(m)):
            continue
        gain = e["cp"] - (quiet["cp"] if quiet else e["cp"])
        if gain < 80 and abs(e["cp"]) < 90_000:
            continue
        mech = mechanism(board, m)
        out.append({"move": e["san"], "uci": e["uci"], "line": e["pv"][:6], "eval": e["display"],
                    "gain_vs_quiet": round(gain), "material_swing": _swing(board, board.turn, e["pv"]),
                    "motifs": mech["motifs"], "detail": mech["detail"], "confidence": mech["confidence"]})
    return out


def latent_tactics(board: chess.Board, k: int = 5) -> list[dict]:
    """Quiet moves that create a tactical threat (what would work if the opponent ignored it)."""
    if board.is_game_over():
        return []
    evs = move_evals(board)
    best = evs[0]["cp"]
    out = []
    for e in evs[:12]:
        m = chess.Move.from_uci(e["uci"])
        if board.is_capture(m) or board.gives_check(m) or expected_score(best) - expected_score(e["cp"]) > 0.06:
            continue
        b = board.copy(stack=False)
        b.push(m)
        th = threats_for(b, board.turn)["threats"]
        if th:
            t = th[0]
            out.append({"preparatory_move": e["san"], "uci": e["uci"], "threatens": t["move"], "line": t["line"],
                        "motifs": t["motifs"], "detail": t["detail"], "eval": e["display"]})
        if len(out) >= k:
            break
    return out


def traps(board: chess.Board, rating: int = 1600, top: int = 6) -> list[dict]:
    """Natural-move traps: T(m) = P_human(m) × L(m) × C(m)."""
    if board.is_game_over():
        return []
    a = analyse(board, rating, top=40)
    evs = {e["uci"]: e for e in move_evals(board)}
    best = a["evaluation"]
    rows = []
    for c in a["candidates"]:
        e = evs.get(c["uci"])
        if not e:
            continue
        L = c["loss"]
        m = chess.Move.from_uci(c["uci"])
        after = board.copy()
        after.push(m)
        refut = e["pv"][1:6]
        C, mech, refut_move = 0.3, {"motifs": [], "detail": []}, None
        if refut:
            try:
                refut_move = after.parse_san(refut[0])
                mech = mechanism(after, refut_move)
                swing = _swing(after, after.turn, refut)
                C = min(1.0, mech["confidence"] * (1.0 if swing >= 150 or abs(e["cp"]) > 90_000 else 0.6))
            except ValueError:
                pass
        T = c["probability"] * L * C
        kind = "sound" if L <= 0.03 else ("poisoned material" if board.is_capture(m) else
                                         "tactical illusion" if board.gives_check(m) else
                                         "premature move" if L > 0.08 else "inaccuracy")
        rows.append({"move": c["san"], "uci": c["uci"], "probability": c["probability"], "loss": L,
                     "eval_loss_pawns": round((best["cp_stm"] - e["cp"]) / 100, 2) if abs(e["cp"]) < 90_000 else None,
                     "confidence": round(C, 2), "trap_score": round(T, 4), "kind": kind,
                     "refutation": refut, "motifs": mech["motifs"],
                     "explanation": explain_trap(board, m, refut, mech) if L > 0.05 else None})
    rows.sort(key=lambda r: -r["trap_score"])
    traps_ = [r for r in rows if r["loss"] > 0.05][:top]
    sound = [r for r in rows if r["loss"] <= 0.03][:3]
    primary = traps_[0] if traps_ and traps_[0]["trap_score"] > 0.005 else None
    return {"rating": rating, "human_model": a["human"]["model"], "traps": traps_, "sound_alternatives": sound,
            "primary_teaching_opportunity": (f"Explain why {primary['move']} fails: {primary['explanation']['hidden_relationship']}"
                                             if primary and primary.get("explanation") else None)}


def explain_trap(board: chess.Board, m: chess.Move, refut: list[str], mech: dict) -> dict:
    """Attraction → hidden relationship → trigger → consequence → refutation → prevention."""
    san = board.san(m)
    after = board.copy()
    after.push(m)
    f0, f1 = F.extract(board), F.extract(after)
    me = NAMES[board.turn]
    loose_new = sorted(set(f1["sides"][me]["weaknesses"]["en_prise"]) - set(f0["sides"][me]["weaknesses"]["en_prise"]))
    duty = [o for o in f0["sides"][me]["dependencies"]["overloaded_defenders"]]
    moved_from = chess.square_name(m.from_square)
    sole_guard = [t for t in board.attacks(m.from_square)
                  if board.piece_at(t) and board.piece_at(t).color == board.turn and len(board.attackers(board.turn, t)) == 1
                  and board.attackers(not board.turn, t)]
    if sole_guard:
        hidden = f"the piece on {moved_from} was the only defender of the {_pname(board, sole_guard[0])}"
    elif loose_new:
        hidden = f"after {san}, {', '.join(loose_new)} {'is' if len(loose_new) == 1 else 'are'} left loose"
    elif mech.get("detail"):
        hidden = mech["detail"][0]
    elif duty:
        hidden = f"the {duty[0]['defender']} piece is overloaded guarding {', '.join(duty[0]['guards'])}"
    else:
        hidden = "a tactical relationship the engine verifies but the detectors could not name (coach review)"
    consequence = ", ".join(mech.get("motifs") or ["forcing sequence"])
    return {"attraction": attraction(board, m), "hidden_relationship": hidden, "trigger": san,
            "consequence": consequence, "refutation": " ".join(refut[:5]),
            "prevention": "check what each of your pieces is defending, and what the opponent's forcing replies are, before moving",
            "detail": mech.get("detail", [])}


def dependencies(board: chess.Board) -> dict:
    out = {}
    for c in (chess.WHITE, chess.BLACK):
        d = F.dependencies(board, c)
        sole = []
        for sq in chess.SquareSet(board.occupied_co[c]):
            p = board.piece_at(sq)
            if p.piece_type == chess.KING:
                continue
            defs = list(board.attackers(c, sq))
            if len(defs) == 1 and board.attackers(not c, sq):
                sole.append({"defender": _pname(board, defs[0]), "guards": _pname(board, sq)})
        out[NAMES[c]] = {"pins": [_pname(board, chess.parse_square(s)) for s in d["absolute_pins"]],
                         "overloaded": d["overloaded_defenders"], "sole_defenders": sole}
    return out


def poisoned(board: chess.Board) -> list[dict]:
    """Captures that look free but lose."""
    if board.is_game_over():
        return []
    evs = move_evals(board)
    best = evs[0]["cp"]
    out = []
    for e in evs:
        m = chess.Move.from_uci(e["uci"])
        if not board.is_capture(m):
            continue
        cap = board.piece_at(m.to_square) or chess.Piece(chess.PAWN, not board.turn)
        att = board.piece_at(m.from_square)
        looks_free = not board.attackers(not board.turn, m.to_square) or PIECE_VALUE[cap.piece_type] > PIECE_VALUE[att.piece_type]
        loss = expected_score(best) - expected_score(e["cp"])
        if looks_free and loss > 0.08:
            after = board.copy()
            after.push(m)
            mech = {"motifs": [], "detail": []}
            if len(e["pv"]) > 1:
                try:
                    mech = mechanism(after, after.parse_san(e["pv"][1]))
                except ValueError:
                    pass
            out.append({"capture": e["san"], "target": f"{PNAME[cap.piece_type]} on {chess.square_name(m.to_square)}",
                        "loss": round(loss, 4), "refutation": e["pv"][1:6], "motifs": mech["motifs"], "detail": mech["detail"]})
    return out


def hidden_resources(board: chess.Board, rating: int = 1600) -> list[dict]:
    """Strong moves humans rarely find: quiet defences, intermediate moves, counterattacks."""
    if board.is_game_over():
        return []
    a = analyse(board, rating, top=40)
    evs = move_evals(board)
    best = evs[0]
    gap = expected_score(best["cp"]) - expected_score(evs[1]["cp"]) if len(evs) > 1 else 0
    out = []
    prob = {c["uci"]: c["probability"] for c in a["candidates"]}
    last = board.peek() if board.move_stack else None
    for e in evs[:3]:
        loss = expected_score(best["cp"]) - expected_score(e["cp"])
        if loss > 0.03 or prob.get(e["uci"], 0) > 0.12:
            continue
        m = chess.Move.from_uci(e["uci"])
        if last and board.is_capture(last) and m.to_square != last.to_square and (board.gives_check(m) or board.is_capture(m)):
            kind = "intermediate move (zwischenzug)"
        elif board.gives_check(m) or board.is_capture(m):
            kind = "counterattack"
        else:
            kind = "quiet resource"
        out.append({"move": e["san"], "uci": e["uci"], "kind": kind, "probability": prob.get(e["uci"], 0),
                    "eval": e["display"], "only_move": e["uci"] == best["uci"] and gap > 0.1, "line": e["pv"][:5]})
    return out


def move_order_traps(board: chess.Board) -> list[dict]:
    """Right idea, wrong sequence: our later PV move played first fails."""
    if board.is_game_over():
        return []
    evs = move_evals(board)
    best = evs[0]
    by = {e["san"]: e for e in evs}
    out = []
    pv = best["pv"]
    if len(pv) >= 3:
        later = pv[2]
        if later in by and later != pv[0]:
            e = by[later]
            loss = expected_score(best["cp"]) - expected_score(e["cp"])
            if loss > 0.08:
                out.append({"correct_order": pv[:3], "wrong_first": later, "loss": round(loss, 4),
                            "refutation": e["pv"][1:5],
                            "text": f"{later} is part of the right plan but only after {pv[0]} {pv[1]}; played first it loses "
                                    f"{loss:.0%} expected score ({' '.join(e['pv'][:4])})."})
    return out


def transformations(board: chess.Board) -> list[dict]:
    """Exchanges or pawn breaks that change the tactical picture."""
    if board.is_game_over():
        return []
    evs = move_evals(board)
    best = evs[0]["cp"]
    out = []
    for e in evs[:15]:
        m = chess.Move.from_uci(e["uci"])
        p = board.piece_at(m.from_square)
        is_break = p.piece_type == chess.PAWN and (board.is_capture(m) or any(
            board.piece_at(t) == chess.Piece(chess.PAWN, not board.turn) for t in chess.SquareSet(chess.BB_PAWN_ATTACKS[board.turn][m.to_square])))
        is_exchange = board.is_capture(m) and board.piece_at(m.to_square) and \
            PIECE_VALUE[board.piece_at(m.to_square).piece_type] == PIECE_VALUE[p.piece_type]
        if not (is_break or is_exchange):
            continue
        loss = expected_score(best) - expected_score(e["cp"])
        if loss > 0.05:
            continue
        after = _play(board, e["pv"][:4])
        if not after:
            continue
        b2 = after[-1]
        opp = opportunities(b2) if b2.turn == board.turn else []
        out.append({"move": e["san"], "type": "pawn break" if is_break else "exchange", "eval": e["display"],
                    "line": e["pv"][:4], "enables": [o["move"] for o in opp][:2]})
    return out[:4]


# ============================================================================ strategic ↔ tactical interaction
def goal_obstacles(fen: str, side: str | None = None, goals: dict | None = None) -> list[dict]:
    """Goal → desired action → tactical obstacle → preparatory action → reassessment → execution."""
    from .goals import BY_ID, detect_goals, _prophylaxis_goal
    board = chess.Board(fen)
    side = side or ("white" if board.turn else "black")
    color = side == "white"
    if board.turn != color:
        return []
    det = goals or detect_goals(fen, [side], top_n=3)
    out = []
    evs = move_evals(board)
    best = evs[0]["cp"]
    by = {e["uci"]: e for e in evs}
    for g in det["goals"][side][:3]:
        gid = g["id"]
        goal = _prophylaxis_goal({"id": gid.split(":", 1)[1]}) if gid.startswith("prevent:") else BY_ID[gid]
        cur = goal.measure(board, color)
        # the most natural goal-advancing move: progress, penalised by how much it loses objectively
        direct = None
        for m in board.legal_moves:
            b2 = board.copy(stack=False)
            b2.push(m)
            gain = goal.measure(b2, color) - cur
            if gain <= 0:
                continue
            l = expected_score(best) - expected_score(by[m.uci()]["cp"])
            score = gain - 3 * l
            if direct is None or score > direct[0]:
                direct = (score, m)
        if not direct:
            continue
        m = direct[1]
        e = by[m.uci()]
        loss = expected_score(best) - expected_score(e["cp"])
        entry = {"goal": g["name"], "desired_action": e["san"], "loss_now": round(loss, 4)}
        if loss <= 0.04:
            entry.update({"status": "executable now", "text": f"{e['san']} pursues '{g['name']}' and is tactically sound."})
            out.append(entry)
            continue
        after = board.copy()
        after.push(m)
        mech = {"motifs": [], "detail": []}
        if len(e["pv"]) > 1:
            try:
                mech = mechanism(after, after.parse_san(e["pv"][1]))
            except ValueError:
                pass
        entry.update({"status": "tactically prevented", "obstacle": {"refutation": e["pv"][1:6], "motifs": mech["motifs"],
                                                                     "detail": mech["detail"]}})
        # preparatory action: a sound quiet move after which (opponent's best reply) the action works
        prep = None
        for pe in evs[:8]:
            if expected_score(best) - expected_score(pe["cp"]) > 0.04 or pe["uci"] == m.uci():
                continue
            b1 = board.copy()
            b1.push(chess.Move.from_uci(pe["uci"]))
            if b1.is_game_over():
                continue
            reply = chess.Move.from_uci(move_evals(b1, fast=True)[0]["uci"])
            rsan = b1.san(reply)
            b1.push(reply)
            if m not in b1.legal_moves:
                continue
            evs2 = move_evals(b1)
            e2 = next((x for x in evs2 if x["uci"] == m.uci()), None)
            if e2 and expected_score(evs2[0]["cp"]) - expected_score(e2["cp"]) <= 0.04:
                prep = {"move": pe["san"], "reply": rsan, "then": e2["san"], "eval_after": e2["display"], "fen": b1.fen()}
                break
        if prep:
            entry["preparation"] = prep
            entry["reassessment"] = f"After {prep['move']} {prep['reply']}, {prep['then']} becomes viable ({prep['eval_after']})."
            entry["execution"] = f"Execute '{g['name']}' under favourable circumstances."
        else:
            entry["reassessment"] = "No single preparatory move found that makes the action sound; the goal may need a different route."
        out.append(entry)
    return out


# ============================================================================ tactical composition
def _mutations_near(board, squares, rng, limit=80):
    from . import legality as L
    allow = any(L.promoted_count(board, c) for c in chess.COLORS)
    seed_issues = set(L.check(board, allow)[1])
    out = []
    for s, p in board.piece_map().items():
        if p.piece_type == chess.KING:
            continue
        near = [e for e in chess.SQUARES if not board.piece_at(e) and min(chess.square_distance(e, q) for q in squares) <= 2
                and chess.square_distance(s, e) <= 3]
        if p.piece_type == chess.BISHOP:  # a bishop never changes square colour
            near = [e for e in near if L._light(e) == L._light(s)]
        for e in rng.sample(near, min(3, len(near))):
            if p.piece_type == chess.PAWN and chess.square_rank(e) in (0, 7):
                continue
            b = board.copy(stack=False)
            b.remove_piece_at(s)
            b.set_piece_at(e, p)
            b.castling_rights = b.clean_castling_rights()
            b.ep_square = None
            if b.is_valid():
                out.append((b, f"{p.symbol()}{chess.square_name(s)}→{chess.square_name(e)}"))
    rng.shuffle(out)
    return out[:limit]


def compose_tactic(fen: str, mode: str, move: str | None = None, rating: int = 1600, count: int = 3, seed: int = 3) -> dict:
    """mode: trap_removal | trap_creation | motif_isolation."""
    from .compose import simplify, validate_position
    board = chess.Board(fen)
    rng = random.Random(seed)
    res = []
    if mode == "motif_isolation":
        if move:
            m = board.parse_san(move) if not len(move) in (4, 5) or move[0].isupper() else chess.Move.from_uci(move)
            after = board.copy()
            after.push(m)
            s = simplify(after.fen())
        else:
            s = simplify(fen)
        return {"mode": mode, "positions": [{"fen": s["final_fen"], "removed": s["removed"], "best": s["final_best"],
                                             "preserved": s["best_move_preserved"], "classification": "artificial_composition"}]}
    if mode == "trap_removal":
        m = board.parse_san(move)
        e0 = next(e for e in move_evals(board) if e["uci"] == m.uci())
        squares = [m.to_square, m.from_square]
        after = board.copy()
        after.push(m)
        for san in e0["pv"][1:3]:
            try:
                r = after.parse_san(san)
                squares += [r.to_square, r.from_square]
                after.push(r)
            except ValueError:
                break
        for b, desc in _mutations_near(board, squares, rng):
            if m not in b.legal_moves:
                continue
            evs = move_evals(b, fast=True)
            e = next((x for x in evs if x["uci"] == m.uci()), None)
            if e and expected_score(evs[0]["cp"]) - expected_score(e["cp"]) <= 0.02 and abs(evs[0]["cp"]) < 600:
                full = move_evals(b)
                ef = next(x for x in full if x["uci"] == m.uci())
                if expected_score(full[0]["cp"]) - expected_score(ef["cp"]) <= 0.03:
                    res.append({"fen": b.fen(), "mutation": desc, "move_now": ef["san"], "eval": ef["display"],
                                "text": f"After {desc}, {ef['san']} becomes sound — the detail that made it a trap is gone.",
                                "classification": "artificial_composition"})
            if len(res) >= count:
                break
    if mode == "trap_creation":
        a = analyse(board, rating, top=3)
        natural = a["candidates"][0]
        m = chess.Move.from_uci(natural["uci"])
        squares = [m.to_square, m.from_square]
        for b, desc in _mutations_near(board, squares, rng):
            if m not in b.legal_moves:
                continue
            evs = move_evals(b, fast=True)
            e = next((x for x in evs if x["uci"] == m.uci()), None)
            if e and expected_score(evs[0]["cp"]) - expected_score(e["cp"]) >= 0.15 and abs(evs[0]["cp"]) < 500:
                res.append({"fen": b.fen(), "mutation": desc, "trap_move": e["san"], "refutation": e["pv"][1:5],
                            "text": f"After {desc}, the natural {e['san']} runs into {' '.join(e['pv'][1:4])}.",
                            "classification": "artificial_composition"})
            if len(res) >= count:
                break
    for r in res:
        r["validation"] = validate_position(chess.Board(r["fen"]), "artificial_composition", deep=False)
    return {"mode": mode, "positions": res, "abstained": not res, "evaluator": rt().evaluator.name}


# ============================================================================ the full landscape
def landscape(fen: str, rating: int = 1600) -> dict:
    board = chess.Board(fen)
    me = board.turn
    return {
        "fen": fen, "to_move": NAMES[me],
        "threats": {"against_us": threats_for(board, not me), "ours": threats_for(board, me)},
        "opportunities": opportunities(board),
        "latent": latent_tactics(board),
        "traps": traps(board, rating),
        "poisoned": poisoned(board),
        "dependencies": dependencies(board),
        "resources": hidden_resources(board, rating),
        "move_order": move_order_traps(board),
        "transformations": transformations(board),
        "evaluator": rt().evaluator.name,
        "note": "Mechanism labels come from detectors (with confidence); consequences are verified by the evaluator.",
    }
