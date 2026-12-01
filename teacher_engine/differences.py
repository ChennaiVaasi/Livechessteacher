"""Strategic differences between two positions, each tagged with one of the five elements:
king safety, material, pawn structure, space, piece activity."""
from __future__ import annotations

import chess

from . import features as F
from .strategic_mutations import NAME, PIECE_NAME, _STRUCTURAL, _piece_label, camp_holes, half_open_files

PS, KS, MAT, SP, ACT = "pawn_structure", "king_safety", "material", "space", "activity"
PTS = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


def _points(board: chess.Board, color: bool) -> int:
    return sum(PTS[p.piece_type] for p in board.piece_map().values() if p.color == color)


_NOUN = {"king_shield": "pawns in the king's shield", "king_zone_attacked": "attacked squares around the king",
         "bad_bishops": "bad bishops", "undeveloped": "undeveloped minor pieces"}


def _sentence(c: dict) -> str:
    """A scalar feature change as a sentence: "Black has 3 undeveloped minor pieces (was 2)"."""
    who = "White" if c["key"].startswith("white") else "Black"
    noun = next((v for k, v in _NOUN.items() if k in c["key"]), c["label"])
    return f"{who} has {c['after']:g} {noun} (was {c['before']:g})"


def tagged_difference(seed: chess.Board, comp: chess.Board) -> list[tuple[str, str]]:
    """(element, statement) pairs for the strategic facts that differ (seed → composed)."""
    from .strategic_mutations import is_endgame
    # in an endgame the king is a fighting piece: its "shield" and the holes around it are not the point
    endgame = is_endgame(seed) and is_endgame(comp)
    f1, f2 = F.extract(seed), F.extract(comp)
    d = F.delta(f1, f2)
    out: list[tuple[str, str]] = []
    sets = d["set_changes"]

    # ---- pawn structure: files, tension, pawn weaknesses, holes away from the king
    of = sets.get("open_files")
    if of:
        out += [(PS, f"the {x}-file opens") for x in of["gained"]] + [(PS, f"the {x}-file closes") for x in of["lost"]]
    pc = sets.get("pawn_contacts")
    if pc:
        out += [(PS, f"the {x.replace('-', '–')} pawn tension is released") for x in pc["lost"]]
        out += [(PS, f"new pawn tension appears on {x.replace('-', '–')}") for x in pc["gained"]]
    for color in (chess.WHITE, chess.BLACK):
        who, king = NAME[color], comp.king(color)
        opened = (of or {}).get("gained", [])
        out += [(PS, f"{who} gets the half-open {x}-file")
                for x in sorted(half_open_files(comp, color) - half_open_files(seed, color)) if x not in opened]
        out += [(PS, f"{who} loses the half-open {x}-file")
                for x in sorted(half_open_files(seed, color) - half_open_files(comp, color)) if x not in opened]
        new_holes = sorted(camp_holes(comp, color) - camp_holes(seed, color))
        near = [h for h in new_holes if not endgame and king is not None
                and chess.square_distance(chess.parse_square(h), king) <= 2]
        far = [h for h in new_holes if h not in near]
        if near:
            out.append((KS, f"the squares around {who}'s king weaken (holes on {', '.join(near)})"))
        if far:
            out.append((PS, f"holes appear in {who}'s camp on {', '.join(far)}"))
        fixed = sorted(camp_holes(seed, color) - camp_holes(comp, color))
        if fixed:
            out.append((PS, f"{who}'s camp no longer has hole(s) on {', '.join(fixed)}"))
    for side in ("white", "black"):
        ps1, ps2 = f1["sides"][side]["pawn_structure"], f2["sides"][side]["pawn_structure"]
        for k in _STRUCTURAL:
            gained, lost = sorted(set(ps2[k]) - set(ps1[k])), sorted(set(ps1[k]) - set(ps2[k]))
            if gained:
                out.append((PS, f"{side.capitalize()} gets {'an' if k[0] in 'aeiou' else 'a'} {k} pawn on {', '.join(gained)}"))
            if lost:
                out.append((PS, f"{side.capitalize()} no longer has {'an' if k[0] in 'aeiou' else 'a'} {k} pawn on {', '.join(lost)}"))

    # ---- material: balance, exchanges, bishop pair
    bal1 = _points(seed, chess.WHITE) - _points(seed, chess.BLACK)
    bal2 = _points(comp, chess.WHITE) - _points(comp, chess.BLACK)
    if bal1 != bal2:
        now = "material is level" if bal2 == 0 else f"{'White' if bal2 > 0 else 'Black'} is {abs(bal2)} point(s) up"
        out.append((MAT, f"{now} (seed: {'level' if bal1 == 0 else ('White' if bal1 > 0 else 'Black') + f' +{abs(bal1)}'})"))
    traded = [PIECE_NAME[pt] for pt in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT)
              if all(len(comp.pieces(pt, c)) < len(seed.pieces(pt, c)) for c in chess.COLORS)]
    if "queen" in traded:
        out.append((MAT, "the queens are off the board"))
        out.append((KS, "with the queens gone, both kings are far safer from attack"))
    elif traded:
        out.append((MAT, f"a pair of {traded[0]}s is off the board"))
    for color in (chess.WHITE, chess.BLACK):
        bp1, bp2 = len(seed.pieces(chess.BISHOP, color)) >= 2, len(comp.pieces(chess.BISHOP, color)) >= 2
        if bp1 != bp2:
            out.append((MAT, f"{NAME[color]} {'now has' if bp2 else 'gives up'} the bishop pair"))

    # ---- king safety and activity from scalar features
    material_changed = chess.popcount(seed.occupied) != chess.popcount(comp.occupied)
    for c in d["scalar_changes"]:
        k = c["key"]
        if ("king_shield" in k or "king_zone_attacked" in k) and endgame:
            continue
        if "king_shield" in k:
            out.append((KS, _sentence(c)))
        elif "king_zone_attacked" in k and abs(c["delta"]) >= 2:
            out.append((KS, _sentence(c)))
        elif "bad_bishops" in k or ("undeveloped" in k and not material_changed):
            out.append((ACT, _sentence(c)))

    # ---- endgame: where the kings stand relative to the passed pawns
    if endgame:
        for color in (chess.WHITE, chess.BLACK):
            k1, k2 = seed.king(color), comp.king(color)
            if k1 == k2 or k1 is None or k2 is None:
                continue
            passers = [chess.parse_square(x) for side in ("white", "black")
                       for x in f2["sides"][side]["pawn_structure"]["passed"]]
            if passers:
                d1 = min(chess.square_distance(k1, q) for q in passers)
                d2 = min(chess.square_distance(k2, q) for q in passers)
                if d1 != d2:
                    out.append((ACT, f"{NAME[color]}'s king is {'closer to' if d2 < d1 else 'further from'} the passed pawn "
                                     f"({d2} squares instead of {d1})"))

    # ---- activity: a single piece moved
    moved_from = [sq for sq in chess.SQUARES if seed.piece_at(sq) and seed.piece_at(sq) != comp.piece_at(sq)]
    moved_to = [sq for sq in chess.SQUARES if comp.piece_at(sq) and comp.piece_at(sq) != seed.piece_at(sq)]
    if len(moved_from) == 1 and len(moved_to) == 1 and seed.piece_at(moved_from[0]) == comp.piece_at(moved_to[0]) \
            and comp.piece_type_at(moved_to[0]) not in (chess.PAWN, chess.KING):
        a, b = moved_from[0], moved_to[0]
        p = comp.piece_at(b)
        who, label, side = NAME[p.color], _piece_label(comp, b), ("white" if p.color else "black")
        if F._rel_rank(b, p.color) >= 4 and not F._can_ever_be_attacked_by_pawn(comp, b, not p.color):
            out.append((ACT, f"{label} sits on an outpost on {chess.square_name(b)}: no enemy pawn can drive it away"))
        elif F._rel_rank(b, p.color) >= 4:
            out.append((ACT, f"{label} is advanced to {chess.square_name(b)} but can be driven back by a pawn"))
        ek = comp.king(not p.color)
        if ek is not None and chess.square_distance(b, ek) <= 3 and chess.square_distance(b, ek) < chess.square_distance(a, ek):
            out.append((KS, f"{label} moves closer to {NAME[not p.color]}'s king"))
        m1 = f1["sides"][side]["mobility"]["total_useful"]
        m2 = f2["sides"][side]["mobility"]["total_useful"]
        if abs(m2 - m1) >= 2:
            out.append((ACT, f"{who}'s pieces are {'more' if m2 > m1 else 'less'} active (useful mobility {m1} → {m2})"))
        r0 = sets.get(f"{side}_restricted")
        if r0:
            fa, fb = f"{p.symbol()}{chess.square_name(a)}", f"{p.symbol()}{chess.square_name(b)}"
            if fa in r0["lost"] and fb not in r0["gained"]:
                out.append((ACT, f"the {PIECE_NAME[p.piece_type]} is no longer restricted"))
            elif fb in r0["gained"]:
                out.append((ACT, f"the {PIECE_NAME[p.piece_type]} is restricted on {chess.square_name(b)}"))
            for word, key in (("no longer has", "lost"), ("now has", "gained")):
                others = [x for x in r0[key] if x not in (fa, fb)]
                if others:
                    out.append((ACT, f"{who} {word} restricted piece(s): {', '.join(others)}"))
        if comp.is_attacked_by(not p.color, b) and not seed.is_attacked_by(not p.color, a):
            out.append((ACT, f"on {chess.square_name(b)} it can be challenged or exchanged"))
    for side in ("white", "black"):
        g = sets.get(f"{side}_outposts")
        if g and g["gained"]:
            out.append((ACT, f"{side.capitalize()} gains outpost(s) on {', '.join(g['gained'])}"))

    # ---- space: control of the enemy half
    for side in ("white", "black"):
        a1, a2 = f1["control"][f"{side}_squares_in_enemy_half"], f2["control"][f"{side}_squares_in_enemy_half"]
        if abs(a2 - a1) >= 2:
            out.append((SP, f"{side.capitalize()} {'gains' if a2 > a1 else 'loses'} space "
                            f"(squares controlled in the enemy half {a1} → {a2})"))
    return out
