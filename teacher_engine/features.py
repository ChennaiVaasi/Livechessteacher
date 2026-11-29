"""Engine B — Strategic feature extraction and feature change detection (ΔF = F(P2) - F(P1))."""
from __future__ import annotations

import chess

from .evaluator import PIECE_VALUE

COLORS = {chess.WHITE: "white", chess.BLACK: "black"}
CENTER = [chess.D4, chess.E4, chess.D5, chess.E5]
EXT_CENTER = [chess.square(f, r) for f in range(2, 6) for r in range(2, 6)]
MINOR_HOME = {chess.WHITE: [chess.B1, chess.G1, chess.C1, chess.F1],
              chess.BLACK: [chess.B8, chess.G8, chess.C8, chess.F8]}


def _rel_rank(sq: int, color: bool) -> int:
    r = chess.square_rank(sq)
    return r if color == chess.WHITE else 7 - r


def _pawns_on_file(board, color, f):
    return [s for s in board.pieces(chess.PAWN, color) if chess.square_file(s) == f]


def _can_ever_be_attacked_by_pawn(board, sq, by_color) -> bool:
    """Could a pawn of `by_color` (on an adjacent file, behind the square) ever attack `sq`?"""
    f, r = chess.square_file(sq), chess.square_rank(sq)
    for af in (f - 1, f + 1):
        if not 0 <= af <= 7:
            continue
        for p in _pawns_on_file(board, by_color, af):
            pr = chess.square_rank(p)
            if (by_color == chess.WHITE and pr < r) or (by_color == chess.BLACK and pr > r):
                return True
    return False


def pawn_structure(board: chess.Board, color: bool) -> dict:
    pawns = sorted(board.pieces(chess.PAWN, color))
    opp = not color
    files = sorted({chess.square_file(p) for p in pawns})
    islands, prev = 0, -2
    for f in files:
        if f != prev + 1:
            islands += 1
        prev = f
    isolated, doubled, passed, backward, chain = [], [], [], [], []
    for p in pawns:
        f, r = chess.square_file(p), chess.square_rank(p)
        adj = [x for x in (f - 1, f + 1) if 0 <= x <= 7]
        if not any(_pawns_on_file(board, color, a) for a in adj):
            isolated.append(p)
        if len(_pawns_on_file(board, color, f)) > 1:
            doubled.append(p)
        # passed: no enemy pawns ahead on same/adjacent files
        ahead = lambda s: chess.square_rank(s) > r if color == chess.WHITE else chess.square_rank(s) < r
        if not any(ahead(e) for x in [f] + adj for e in _pawns_on_file(board, opp, x)):
            passed.append(p)
        # defended by a pawn -> part of a chain
        if any(board.piece_at(a) == chess.Piece(chess.PAWN, color) for a in board.attackers(color, p)):
            chain.append(p)
        # backward: not isolated, no friendly pawn on adjacent file level-or-behind, stop square hit by enemy pawn
        stop = p + 8 if color == chess.WHITE else p - 8
        if 0 <= stop < 64 and p not in isolated:
            behind_or_level = any(
                (chess.square_rank(q) <= r if color == chess.WHITE else chess.square_rank(q) >= r)
                for a in adj for q in _pawns_on_file(board, color, a))
            stop_hit = any(board.piece_at(a) == chess.Piece(chess.PAWN, opp) for a in board.attackers(opp, stop))
            if not behind_or_level and stop_hit:
                backward.append(p)
    return {
        "count": len(pawns), "islands": islands,
        "isolated": [chess.square_name(s) for s in isolated],
        "doubled": [chess.square_name(s) for s in doubled],
        "passed": [chess.square_name(s) for s in passed],
        "backward": [chess.square_name(s) for s in backward],
        "chain_members": [chess.square_name(s) for s in chain],
    }


def pawn_tension(board: chess.Board) -> dict:
    contacts = []
    for p in board.pieces(chess.PAWN, chess.WHITE):
        for t in board.attacks(p):
            if board.piece_at(t) == chess.Piece(chess.PAWN, chess.BLACK):
                contacts.append([chess.square_name(p), chess.square_name(t)])
    breaks = {"white": [], "black": []}
    for color in (chess.WHITE, chess.BLACK):
        opp_pawn = chess.Piece(chess.PAWN, not color)
        for p in board.pieces(chess.PAWN, color):
            step = 8 if color == chess.WHITE else -8
            dests = [p + step]
            if _rel_rank(p, color) == 1:
                dests.append(p + 2 * step)
            for d in dests:
                if not 0 <= d < 64 or board.piece_at(d):
                    break
                f = chess.square_file(d)
                hits = []
                for df in (-1, 1):
                    if 0 <= f + df <= 7:
                        t = d + step + df
                        if 0 <= t < 64 and board.piece_at(t) == opp_pawn:
                            hits.append(chess.square_name(t))
                if hits:
                    breaks[COLORS[color]].append({"move": chess.square_name(p) + chess.square_name(d),
                                                  "san_hint": chess.square_name(d), "challenges": hits})
    return {"contacts": contacts, "contact_count": len(contacts), "available_breaks": breaks}


def files_info(board: chess.Board) -> dict:
    open_, half = [], {"white": [], "black": []}
    for f in range(8):
        w = bool(_pawns_on_file(board, chess.WHITE, f))
        b = bool(_pawns_on_file(board, chess.BLACK, f))
        name = chess.FILE_NAMES[f]
        if not w and not b:
            open_.append(name)
        elif not w:
            half["white"].append(name)
        elif not b:
            half["black"].append(name)
    rooks = {}
    for color in (chess.WHITE, chess.BLACK):
        rooks[COLORS[color]] = [chess.square_name(s) for s in board.pieces(chess.ROOK, color) | board.pieces(chess.QUEEN, color)
                                if chess.FILE_NAMES[chess.square_file(s)] in open_ + half[COLORS[color]]]
    return {"open_files": open_, "half_open_files": half, "heavy_pieces_on_open_lines": rooks}


def mobility(board: chess.Board, color: bool) -> dict:
    per_piece, restricted, total = {}, [], 0
    for sq in chess.SquareSet(board.occupied_co[color]):
        p = board.piece_at(sq)
        if p.piece_type in (chess.PAWN, chess.KING):
            continue
        dests = [d for d in board.attacks(sq) if not board.piece_at(d) or board.piece_at(d).color != color]
        # "useful" = not attacked by an enemy pawn
        safe = [d for d in dests if not any(board.piece_at(a) == chess.Piece(chess.PAWN, not color)
                                            for a in board.attackers(not color, d))]
        name = f"{p.symbol()}{chess.square_name(sq)}"
        per_piece[name] = {"geometric": len(dests), "useful": len(safe),
                           "destinations": [chess.square_name(d) for d in safe]}
        total += len(safe)
        if p.piece_type != chess.QUEEN and len(safe) <= 2:
            restricted.append(name)
    bad_bishops = []
    for b in board.pieces(chess.BISHOP, color):
        sq_color = (chess.square_file(b) + chess.square_rank(b)) % 2
        same = sum(1 for p in board.pieces(chess.PAWN, color)
                   if (chess.square_file(p) + chess.square_rank(p)) % 2 == sq_color)
        if same >= 4:
            bad_bishops.append(chess.square_name(b))
    return {"total_useful": total, "per_piece": per_piece, "restricted": restricted, "bad_bishops": bad_bishops}


def square_control(board: chess.Board) -> dict:
    heat = []  # +n = white controls more, -n = black
    w_ctrl = b_ctrl = 0
    w_center = b_center = 0
    w_enemy_half = b_enemy_half = 0
    for sq in chess.SQUARES:
        w = len(board.attackers(chess.WHITE, sq))
        b = len(board.attackers(chess.BLACK, sq))
        heat.append(w - b)
        w_ctrl += w > 0
        b_ctrl += b > 0
        if sq in EXT_CENTER:
            w_center += w
            b_center += b
        if chess.square_rank(sq) >= 4:
            w_enemy_half += w > 0
        if chess.square_rank(sq) <= 3:
            b_enemy_half += b > 0
    return {"heat": heat, "white_squares": w_ctrl, "black_squares": b_ctrl,
            "white_center_pressure": w_center, "black_center_pressure": b_center,
            "white_squares_in_enemy_half": w_enemy_half, "black_squares_in_enemy_half": b_enemy_half}


def weaknesses(board: chess.Board, color: bool) -> dict:
    """Holes in `color`'s camp and outposts available to the opponent / to `color`."""
    opp = not color
    holes, outposts = [], []
    for sq in chess.SQUARES:
        rr = _rel_rank(sq, color)
        f = chess.square_file(sq)
        if rr in (2, 3) and 1 <= f <= 6 and not _can_ever_be_attacked_by_pawn(board, sq, color):
            holes.append(chess.square_name(sq))
        if rr in (3, 4, 5) and not _can_ever_be_attacked_by_pawn(board, sq, opp) and \
                any(board.piece_at(a) == chess.Piece(chess.PAWN, color) for a in board.attackers(color, sq)):
            outposts.append(chess.square_name(sq))
    hanging = []
    for sq in chess.SquareSet(board.occupied_co[color]):
        p = board.piece_at(sq)
        if p.piece_type == chess.KING:
            continue
        attackers = board.attackers(opp, sq)
        if not attackers:
            continue
        defenders = board.attackers(color, sq)
        min_att = min(PIECE_VALUE[board.piece_at(a).piece_type] or 10_000 for a in attackers)
        if not defenders or min_att < PIECE_VALUE[p.piece_type]:
            hanging.append(f"{p.symbol()}{chess.square_name(sq)}")
    return {"holes": holes, "outposts": outposts, "en_prise": hanging}


def king_safety(board: chess.Board, color: bool) -> dict:
    k = board.king(color)
    if k is None:
        return {}
    zone = board.attacks(k) | chess.SquareSet([k])
    attacked = sum(1 for s in zone if board.attackers(not color, s))
    shield = 0
    step = 8 if color == chess.WHITE else -8
    for df in (-1, 0, 1):
        f = chess.square_file(k) + df
        if not 0 <= f <= 7:
            continue
        for dist in (1, 2):
            s = k + step * dist + df
            if 0 <= s < 64 and board.piece_at(s) == chess.Piece(chess.PAWN, color):
                shield += 1
                break
    open_near = [chess.FILE_NAMES[f] for f in range(max(0, chess.square_file(k) - 1), min(7, chess.square_file(k) + 1) + 1)
                 if not _pawns_on_file(board, color, f)]
    return {"king": chess.square_name(k), "zone_squares_attacked": attacked, "pawn_shield": shield,
            "open_files_near_king": open_near, "in_check": board.is_check() and board.turn == color,
            "castling_rights": board.has_castling_rights(color)}


def dependencies(board: chess.Board, color: bool) -> dict:
    pins = [chess.square_name(s) for s in chess.SquareSet(board.occupied_co[color]) if board.is_pinned(color, s)]
    # overloaded: a defender that is the *only* defender of 2+ attacked pieces
    duty: dict[int, list[str]] = {}
    for sq in chess.SquareSet(board.occupied_co[color]):
        p = board.piece_at(sq)
        if p.piece_type == chess.KING or not board.attackers(not color, sq):
            continue
        defs = list(board.attackers(color, sq))
        if len(defs) == 1:
            duty.setdefault(defs[0], []).append(chess.square_name(sq))
    overloaded = [{"defender": chess.square_name(d), "guards": g} for d, g in duty.items() if len(g) >= 2]
    defended = sum(1 for sq in chess.SquareSet(board.occupied_co[color]) if board.attackers(color, sq))
    # shared targets: enemy pieces attacked by >= 2 of our pieces
    shared = [chess.square_name(sq) for sq in chess.SquareSet(board.occupied_co[not color])
              if len(board.attackers(color, sq)) >= 2]
    return {"absolute_pins": pins, "overloaded_defenders": overloaded,
            "defended_pieces": defended, "shared_targets": shared}


def development(board: chess.Board, color: bool) -> dict:
    home = MINOR_HOME[color]
    undeveloped = [chess.square_name(s) for s in home
                   if board.piece_at(s) and board.piece_at(s).color == color
                   and board.piece_at(s).piece_type in (chess.KNIGHT, chess.BISHOP)]
    return {"undeveloped_minors": undeveloped, "count": len(undeveloped)}


def material(board: chess.Board) -> dict:
    out = {}
    for color in (chess.WHITE, chess.BLACK):
        out[COLORS[color]] = sum(PIECE_VALUE[p.piece_type] for p in board.piece_map().values() if p.color == color)
    out["balance"] = out["white"] - out["black"]
    return out


def extract(board: chess.Board) -> dict:
    side = {}
    for color in (chess.WHITE, chess.BLACK):
        side[COLORS[color]] = {
            "pawn_structure": pawn_structure(board, color),
            "mobility": mobility(board, color),
            "weaknesses": weaknesses(board, color),
            "king_safety": king_safety(board, color),
            "dependencies": dependencies(board, color),
            "development": development(board, color),
        }
    return {
        "fen": board.fen(),
        "turn": COLORS[board.turn],
        "material": material(board),
        "control": square_control(board),
        "tension": pawn_tension(board),
        "lines": files_info(board),
        "sides": side,
    }


def scalar_vector(f: dict) -> dict[str, float]:
    """Flatten to comparable numeric scalars, used for deltas and similarity."""
    v = {"material_balance": f["material"]["balance"],
         "center_pressure_white": f["control"]["white_center_pressure"],
         "center_pressure_black": f["control"]["black_center_pressure"],
         "space_white": f["control"]["white_squares_in_enemy_half"],
         "space_black": f["control"]["black_squares_in_enemy_half"],
         "pawn_contacts": f["tension"]["contact_count"],
         "open_files": len(f["lines"]["open_files"])}
    for c, s in f["sides"].items():
        ps = s["pawn_structure"]
        v[f"{c}_pawn_islands"] = ps["islands"]
        v[f"{c}_isolated_pawns"] = len(ps["isolated"])
        v[f"{c}_doubled_pawns"] = len(ps["doubled"])
        v[f"{c}_passed_pawns"] = len(ps["passed"])
        v[f"{c}_backward_pawns"] = len(ps["backward"])
        v[f"{c}_mobility"] = s["mobility"]["total_useful"]
        v[f"{c}_restricted_pieces"] = len(s["mobility"]["restricted"])
        v[f"{c}_bad_bishops"] = len(s["mobility"]["bad_bishops"])
        v[f"{c}_holes"] = len(s["weaknesses"]["holes"])
        v[f"{c}_outposts"] = len(s["weaknesses"]["outposts"])
        v[f"{c}_en_prise"] = len(s["weaknesses"]["en_prise"])
        v[f"{c}_king_zone_attacked"] = s["king_safety"].get("zone_squares_attacked", 0)
        v[f"{c}_king_shield"] = s["king_safety"].get("pawn_shield", 0)
        v[f"{c}_pins"] = len(s["dependencies"]["absolute_pins"])
        v[f"{c}_overloaded"] = len(s["dependencies"]["overloaded_defenders"])
        v[f"{c}_shared_targets"] = len(s["dependencies"]["shared_targets"])
        v[f"{c}_undeveloped"] = s["development"]["count"]
    return v


# Human-readable descriptions used by delta / explanation code. (sign: +1 good for that colour)
LABELS = {
    "material_balance": ("material balance (White - Black)", 0),
    "center_pressure_white": ("White's pressure on the centre", 1), "center_pressure_black": ("Black's pressure on the centre", 1),
    "space_white": ("White's control of Black's half", 1), "space_black": ("Black's control of White's half", 1),
    "pawn_contacts": ("pawn tension (contact points)", 0), "open_files": ("open files", 0),
    "pawn_islands": ("pawn islands", -1), "isolated_pawns": ("isolated pawns", -1), "doubled_pawns": ("doubled pawns", -1),
    "passed_pawns": ("passed pawns", 1), "backward_pawns": ("backward pawns", -1), "mobility": ("useful piece mobility", 1),
    "restricted_pieces": ("restricted pieces", -1), "bad_bishops": ("bad bishops", -1), "holes": ("holes in its camp", -1),
    "outposts": ("outposts available", 1), "en_prise": ("pieces en prise", -1), "king_zone_attacked": ("attacked king-zone squares", -1),
    "king_shield": ("king pawn shield", 1), "pins": ("pinned pieces", -1), "overloaded": ("overloaded defenders", -1),
    "shared_targets": ("enemy pieces hit twice", 1), "undeveloped": ("undeveloped minor pieces", -1),
}


def describe_key(k: str) -> tuple[str, int, str | None]:
    for c in ("white", "black"):
        if k.startswith(c + "_"):
            label, sign = LABELS.get(k[len(c) + 1:], (k, 0))
            return f"{c.capitalize()}: {label}", sign, c
    label, sign = LABELS.get(k, (k, 0))
    owner = "white" if k.endswith("_white") else "black" if k.endswith("_black") else None
    return label, sign, owner


def _set_diff(a: list, b: list):
    return {"gained": sorted(set(b) - set(a)), "lost": sorted(set(a) - set(b))}


def delta(f1: dict, f2: dict) -> dict:
    v1, v2 = scalar_vector(f1), scalar_vector(f2)
    changes = []
    for k in v1:
        d = v2[k] - v1[k]
        if d:
            label, sign, owner = describe_key(k)
            changes.append({"key": k, "label": label, "before": v1[k], "after": v2[k], "delta": d,
                            "favours": (owner if sign * d > 0 else ("black" if owner == "white" else "white")) if sign and owner else None})
    changes.sort(key=lambda c: -abs(c["delta"]) / (100 if c["key"] == "material_balance" else 1))
    heat1, heat2 = f1["control"]["heat"], f2["control"]["heat"]
    control_shift = [{"square": chess.square_name(s), "before": heat1[s], "after": heat2[s]}
                     for s in chess.SQUARES if (heat1[s] > 0) != (heat2[s] > 0) or (heat1[s] < 0) != (heat2[s] < 0)]
    sets = {
        "open_files": _set_diff(f1["lines"]["open_files"], f2["lines"]["open_files"]),
        "pawn_contacts": _set_diff(["-".join(c) for c in f1["tension"]["contacts"]], ["-".join(c) for c in f2["tension"]["contacts"]]),
    }
    for c in ("white", "black"):
        s1, s2 = f1["sides"][c], f2["sides"][c]
        sets[f"{c}_outposts"] = _set_diff(s1["weaknesses"]["outposts"], s2["weaknesses"]["outposts"])
        sets[f"{c}_holes"] = _set_diff(s1["weaknesses"]["holes"], s2["weaknesses"]["holes"])
        sets[f"{c}_passed"] = _set_diff(s1["pawn_structure"]["passed"], s2["pawn_structure"]["passed"])
        sets[f"{c}_restricted"] = _set_diff(s1["mobility"]["restricted"], s2["mobility"]["restricted"])
        sets[f"{c}_en_prise"] = _set_diff(s1["weaknesses"]["en_prise"], s2["weaknesses"]["en_prise"])
    sets = {k: v for k, v in sets.items() if v["gained"] or v["lost"]}
    return {"scalar_changes": changes, "set_changes": sets, "control_shift": control_shift,
            "magnitude": round(sum(abs(c["delta"]) / (100 if c["key"] == "material_balance" else 1) for c in changes), 2)}


def pawn_signature(board: chess.Board) -> list[int]:
    """128-dim pawn-placement vector for structural similarity retrieval."""
    v = [0] * 128
    for s in board.pieces(chess.PAWN, chess.WHITE):
        v[s] = 1
    for s in board.pieces(chess.PAWN, chess.BLACK):
        v[64 + s] = 1
    return v
