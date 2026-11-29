"""Strategic mutations for the composition engine.

Random relocations ("Ra1→a4") change a position without changing what it is *about*. A coach
builds a contrast by altering one strategic fact: how the pawn tension was resolved (...cxd4 exd4
or dxc5), whether a pawn has advanced (...h6 hook, c5–c4 lock), where a minor piece stands
(bishop on c8 instead of d7), or which pieces have been exchanged. Every mutation here is one of
those, is built from legal moves where possible, and is described by the strategic features it
changes.
"""
from __future__ import annotations

import random

import chess

from . import features as F
from . import legality as L

NAME = {chess.WHITE: "White", chess.BLACK: "Black"}
PIECE_NAME = {chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.BISHOP: "bishop", chess.ROOK: "rook",
              chess.QUEEN: "queen", chess.KING: "king"}
HOME = {chess.WHITE: {chess.KNIGHT: [chess.B1, chess.G1], chess.BISHOP: [chess.C1, chess.F1]},
        chess.BLACK: {chess.KNIGHT: [chess.B8, chess.G8], chess.BISHOP: [chess.C8, chess.F8]}}


def _san_as(board: chess.Board, move: chess.Move, color: bool) -> str:
    b = board.copy(stack=False)
    b.turn = color
    san = b.san(move)
    return san if color == chess.WHITE else "..." + san


def _piece_label(board: chess.Board, sq: int) -> str:
    p = board.piece_at(sq)
    name = PIECE_NAME[p.piece_type]
    if p.piece_type == chess.BISHOP:
        name = ("light" if L._light(sq) else "dark") + "-squared bishop"
    return f"{NAME[p.color]}'s {name}"


def _finish(b: chess.Board, turn: bool) -> chess.Board:
    b.turn = turn
    b.ep_square = None
    b.castling_rights = b.clean_castling_rights()
    b.clear_stack()
    return b


# ----------------------------------------------------------------------------- operators
def tension_resolutions(board: chess.Board) -> list[tuple]:
    """Either side resolves pawn tension: the capture alone (the opponent must now decide how to
    recapture) and capture + each sensible recapture (the resulting structure)."""
    out = []
    for mover in (chess.WHITE, chess.BLACK):
        t = board.copy(stack=False)
        t.turn = mover
        t.ep_square = None
        for m in list(t.legal_moves):
            if not (t.piece_type_at(m.from_square) == chess.PAWN and t.piece_type_at(m.to_square) == chess.PAWN):
                continue
            cap_san = _san_as(t, m, mover)
            a = t.copy(stack=False)
            a.push(m)
            if mover != board.turn:   # capture only: side to move now chooses the recapture
                out.append((_finish(a.copy(stack=False), board.turn),
                            f"tension resolved: {cap_san} played (recapture is the decision)", "tension"))
            recaps = sorted([r for r in a.legal_moves if r.to_square == m.to_square],
                            key=lambda r: a.piece_type_at(r.from_square))[:3]
            for r in recaps:
                rec_san = _san_as(a, r, not mover)
                c = a.copy(stack=False)
                c.push(r)
                out.append((_finish(c, board.turn), f"tension resolved: {cap_san} {rec_san.lstrip('.')}", "tension"))
    return out


def pawn_advances(board: chess.Board) -> list[tuple]:
    """A pawn one step further (or one step less advanced): hooks, locks, space, central advances."""
    out = []
    for color in (chess.WHITE, chess.BLACK):
        step = 8 if color == chess.WHITE else -8
        king = board.king(color)
        for s in board.pieces(chess.PAWN, color):
            f, r = chess.square_file(s), F._rel_rank(s, color)
            for direction, label in ((1, "advanced"), (-1, "not yet advanced")):
                e = s + step * direction
                if not (0 <= e < 64) or board.piece_at(e):
                    continue
                if direction == -1 and r <= 1:      # cannot sit behind its start rank
                    continue
                if direction == 1 and F._rel_rank(e, color) == 7:
                    continue
                b = board.copy(stack=False)
                b.remove_piece_at(s)
                b.set_piece_at(e, chess.Piece(chess.PAWN, color))
                ahead = e + step
                kind = "space"
                if king is not None and abs(chess.square_file(king) - f) <= 1 and F._rel_rank(king, color) == 0 \
                        and chess.square_file(king) in (0, 1, 2, 5, 6, 7):
                    kind = "king-side weakening" if direction == 1 else "intact king shield"
                elif direction == 1 and 0 <= ahead < 64 and board.piece_at(ahead) == chess.Piece(chess.PAWN, not color):
                    kind = "structure locked"
                elif 2 <= f <= 5:
                    kind = "central advance" if direction == 1 else "central pawn held back"
                pre = "" if color == chess.WHITE else "..."
                desc = (f"{kind}: {pre}{chess.square_name(e)} instead of {chess.square_name(s)}")
                out.append((_finish(b, board.turn), desc, "pawn"))
    return out


def piece_placements(board: chess.Board, rng: random.Random, per_piece: int = 3) -> list[tuple]:
    """A minor piece (or queen) on another square it could reach in one move, or back home;
    a rook on a different file of its back rank. Captures are excluded: material stays."""
    out = []
    for s, p in board.piece_map().items():
        if p.piece_type in (chess.KING, chess.PAWN):
            continue
        t = board.copy(stack=False)
        t.turn = p.color
        targets = [m.to_square for m in t.pseudo_legal_moves if m.from_square == s and not t.piece_at(m.to_square)]
        if p.piece_type == chess.ROOK:
            back = 0 if p.color == chess.WHITE else 7
            if chess.square_rank(s) != back:
                targets = [e for e in targets if chess.square_rank(e) == chess.square_rank(s)]
            else:
                targets = [e for e in targets if chess.square_rank(e) == back]
        homes = [h for h in HOME[p.color].get(p.piece_type, []) if not board.piece_at(h) and h != s
                 and (L._light(h) == L._light(s) if p.piece_type == chess.BISHOP
                      else (chess.square_file(h) < 4) == (chess.square_file(s) < 4))]
        if p.piece_type == chess.KNIGHT:
            homes = [h for h in homes if chess.square_distance(h, s) <= 2]
        if p.piece_type == chess.BISHOP:
            targets = [e for e in targets if L._light(e) == L._light(s)]
        picks = homes + rng.sample([e for e in targets if e not in homes], min(per_piece, len(targets)))
        for e in picks:
            b = board.copy(stack=False)
            b.remove_piece_at(s)
            b.set_piece_at(e, p)
            where = "back on its home square " + chess.square_name(e) if e in homes else "on " + chess.square_name(e)
            out.append((_finish(b, board.turn),
                        f"piece placement: {_piece_label(board, s)} {where} instead of {chess.square_name(s)}", "placement"))
    return out


def exchanges(board: chess.Board) -> list[tuple]:
    """Remove one piece of each side, of equal value: which pieces have been traded off."""
    out = []
    pairs = [(chess.BISHOP, chess.BISHOP), (chess.KNIGHT, chess.KNIGHT), (chess.ROOK, chess.ROOK),
             (chess.QUEEN, chess.QUEEN)]
    # bishop for knight only where it decides who keeps the bishop pair
    if len(board.pieces(chess.BISHOP, chess.WHITE)) == 2:
        pairs.append((chess.BISHOP, chess.KNIGHT))
    if len(board.pieces(chess.BISHOP, chess.BLACK)) == 2:
        pairs.append((chess.KNIGHT, chess.BISHOP))
    for wt, bt in pairs:
        for ws in board.pieces(wt, chess.WHITE):
            for bs in board.pieces(bt, chess.BLACK):
                if wt == bt == chess.BISHOP and L._light(ws) != L._light(bs):
                    continue    # opposite-coloured bishops cannot exchange each other
                b = board.copy(stack=False)
                wl, bl = _piece_label(board, ws), _piece_label(board, bs)
                b.remove_piece_at(ws)
                b.remove_piece_at(bs)
                prio = {chess.QUEEN: 0, chess.BISHOP: 1, chess.KNIGHT: 2, chess.ROOK: 4}[wt] + (wt != bt) * 2
                out.append((prio, _finish(b, board.turn), f"exchange: {wl} ({chess.square_name(ws)}) and "
                                                          f"{bl} ({chess.square_name(bs)}) traded off", "exchange"))
    # at most two of each kind: queens, same-coloured bishops, knights, bishop-for-knight, one rook pair
    out.sort(key=lambda t: t[0])
    keep, per = [], {}
    for prio, b, d, c in out:
        cap = 1 if prio == 4 else 2
        if per.get(prio, 0) < cap:
            per[prio] = per.get(prio, 0) + 1
            keep.append((b, d, c))
    return keep


def material_changes(board: chess.Board, rng: random.Random, per_side: int = 3) -> list[tuple]:
    """One side has a pawn less, or a minor piece instead of a rook (down the exchange)."""
    out = []
    for color in (chess.WHITE, chess.BLACK):
        pawns = list(board.pieces(chess.PAWN, color))
        for s in rng.sample(pawns, min(per_side, len(pawns))):
            b = board.copy(stack=False)
            b.remove_piece_at(s)
            out.append((_finish(b, board.turn),
                        f"material: {NAME[color]} is a pawn down (no pawn on {chess.square_name(s)})", "material"))
        for s in board.pieces(chess.ROOK, color):
            b = board.copy(stack=False)
            b.set_piece_at(s, chess.Piece(chess.KNIGHT, color))
            out.append((_finish(b, board.turn),
                        f"material: {NAME[color]} is down the exchange (knight instead of the rook on "
                        f"{chess.square_name(s)})", "material"))
    return out


# which mutation kinds can move each element (used when a target element is requested)
ELEMENT_CATEGORIES = {
    "king_safety": ("pawn", "placement", "exchange", "king"),
    "material": ("material", "exchange"),
    "pawn_structure": ("tension", "pawn"),
    "space": ("pawn", "tension"),
    "activity": ("placement", "exchange", "tension", "king"),
}


def is_endgame(board: chess.Board) -> bool:
    """No queens, or very little material: king placement and tempo become strategic variables."""
    pts = {chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
    non_pawn = sum(pts.get(p.piece_type, 0) for p in board.piece_map().values())
    return non_pawn <= 13 or len(board.piece_map()) <= 7


def king_placements(board: chess.Board) -> list[tuple]:
    """Endgames: the same position with one king on a nearby square (opposition, key squares, the square of the pawn)."""
    out = []
    for color in (chess.WHITE, chess.BLACK):
        k = board.king(color)
        other = board.king(not color)
        for e in chess.SQUARES:
            if e == k or board.piece_at(e) or chess.square_distance(e, k) > 2 or chess.square_distance(e, other) <= 1:
                continue
            b = board.copy(stack=False)
            b.remove_piece_at(k)
            b.set_piece_at(e, chess.Piece(chess.KING, color))
            out.append((_finish(b, board.turn),
                        f"king placement: {NAME[color]}'s king on {chess.square_name(e)} instead of {chess.square_name(k)}", "king"))
    return out


def tempo_change(board: chess.Board) -> list[tuple]:
    """Endgames: the other side to move (who has the opposition / is in zugzwang)."""
    b = board.copy(stack=False)
    return [(_finish(b, not board.turn), f"side to move: {NAME[not board.turn]} to move instead of {NAME[board.turn]}", "tempo")]


def pawn_shifts(board: chess.Board) -> list[tuple]:
    """Endgames: a pawn on a neighbouring file (rook pawn vs centre pawn) or two squares further."""
    out = []
    for color in (chess.WHITE, chess.BLACK):
        step = 8 if color == chess.WHITE else -8
        for s in board.pieces(chess.PAWN, color):
            cands = []
            for df in (-1, 1):
                f = chess.square_file(s) + df
                if 0 <= f <= 7:
                    cands.append((chess.square(f, chess.square_rank(s)), f"on the {chess.FILE_NAMES[f]}-file instead of the {chess.FILE_NAMES[chess.square_file(s)]}-file"))
            e2 = s + 2 * step
            if 0 <= e2 < 64 and F._rel_rank(e2, color) < 7:
                cands.append((e2, f"two squares further ({chess.square_name(e2)})"))
            for e, words in cands:
                if board.piece_at(e):
                    continue
                b = board.copy(stack=False)
                b.remove_piece_at(s)
                b.set_piece_at(e, chess.Piece(chess.PAWN, color))
                out.append((_finish(b, board.turn), f"pawn placement: {NAME[color]}'s pawn {words}", "pawn"))
    return out


def generate(board: chess.Board, rng: random.Random, limit: int = 60, allow_promotions: bool = False,
             categories: tuple = ("tension", "pawn", "placement", "exchange")) -> list[tuple]:
    """(board, description, n_changes, category). Balanced across categories, legality-filtered."""
    allow = allow_promotions or any(L.promoted_count(board, c) for c in chess.COLORS)
    seed_issues = set(L.check(board, allow)[1])
    pools = {"tension": tension_resolutions(board) if "tension" in categories else [],
             "pawn": pawn_advances(board) if "pawn" in categories else [],
             "placement": piece_placements(board, rng) if "placement" in categories else [],
             "exchange": exchanges(board) if "exchange" in categories else [],
             "material": material_changes(board, rng) if "material" in categories else []}
    if is_endgame(board):   # endgame variables: king squares, the move, pawn files
        pools["king"] = king_placements(board) if "king" in categories or "placement" in categories else []
        pools["tempo"] = tempo_change(board)
        if "pawn" in categories:
            pools["pawn"] = pools["pawn"] + pawn_shifts(board)
    seen, valid = {board.epd()}, {}
    for cat, items in pools.items():
        rng.shuffle(items)
        keep = []
        for b, desc, _ in items:
            k = b.epd()
            if k in seen or not b.is_valid() or (set(L.check(b, allow)[1]) - seed_issues):
                continue
            seen.add(k)
            keep.append((b, desc, 1, cat))
        valid[cat] = keep
    # tension resolutions and tempo changes are few and the most meaningful: keep them all, then round-robin
    res = list(valid.pop("tension", [])) + list(valid.pop("tempo", []))
    queues = [q for q in valid.values() if q]
    while queues and len(res) < limit:
        for q in list(queues):
            if q:
                res.append(q.pop(0))
            if not q:
                queues.remove(q)
            if len(res) >= limit:
                break
    return res[:limit]


# ----------------------------------------------------------------------------- description
_STRUCTURAL = ("isolated", "doubled", "passed", "backward")


def half_open_files(board: chess.Board, color: bool) -> set[str]:
    own, opp = board.pieces(chess.PAWN, color), board.pieces(chess.PAWN, not color)
    return {chess.FILE_NAMES[f] for f in range(8)
            if not any(chess.square_file(s) == f for s in own) and any(chess.square_file(s) == f for s in opp)}


def camp_holes(board: chess.Board, color: bool) -> set[str]:
    """Squares on this side's 3rd/4th rank (c-f files, or next to its king) no own pawn can ever guard."""
    king = board.king(color)
    out = set()
    for s in chess.SQUARES:
        r, f = F._rel_rank(s, color), chess.square_file(s)
        near_king = king is not None and chess.square_distance(s, king) <= 2
        if r in (2, 3) and (2 <= f <= 5 or near_king) and not F._can_ever_be_attacked_by_pawn(board, s, color):
            out.add(chess.square_name(s))
    return out


def strategic_difference(seed: chess.Board, comp: chess.Board) -> list[str]:
    """Plain statements (untagged); see differences.tagged_difference for the element of each."""
    from .differences import tagged_difference
    return [t for _, t in tagged_difference(seed, comp)][:8]
