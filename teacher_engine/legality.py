"""Legality and reachability checks for composed positions.

`board.is_valid()` only covers the rules a FEN parser can see (kings, pawns on the back rank,
impossible checks, castling and en-passant flags). A composed teaching position must also be
*reachable*: a real game could have produced it. These checks are necessary conditions for
that (a proof game is not searched), and every one names the rule it broke.
"""
from __future__ import annotations

import chess

NAME = {chess.WHITE: "White", chess.BLACK: "Black"}


def _light(sq: int) -> bool:
    return (chess.square_file(sq) + chess.square_rank(sq)) % 2 == 1


def bishop_colours(board: chess.Board, color: bool) -> tuple[int, int]:
    """(light-squared, dark-squared) bishop counts."""
    bs = board.pieces(chess.BISHOP, color)
    light = sum(1 for s in bs if _light(s))
    return light, len(bs) - light


def promoted_count(board: chess.Board, color: bool) -> int:
    """Minimum number of pieces that must have come from promotion."""
    light, dark = bishop_colours(board, color)
    return (max(0, len(board.pieces(chess.QUEEN, color)) - 1)
            + max(0, len(board.pieces(chess.ROOK, color)) - 2)
            + max(0, len(board.pieces(chess.KNIGHT, color)) - 2)
            + max(0, light - 1) + max(0, dark - 1))


def min_pawn_captures(board: chess.Board, color: bool) -> int:
    """Lower bound on captures this side's pawns made: pawns start one per file, and each file
    change is a capture. Order-preserving assignment of sorted files is optimal (DP)."""
    files = sorted(chess.square_file(s) for s in board.pieces(chess.PAWN, color))
    k = len(files)
    INF = 10 ** 9
    # dp[i][j]: first i pawns assigned among the first j start files
    dp = [[INF] * 9 for _ in range(k + 1)]
    for j in range(9):
        dp[0][j] = 0
    for i in range(1, k + 1):
        for j in range(1, 9):
            dp[i][j] = min(dp[i][j - 1], dp[i - 1][j - 1] + abs(files[i - 1] - (j - 1)))
    return dp[k][8]


# home square of each bishop, and the two pawns that wall it in while unmoved
_BISHOP_CAGES = {
    chess.WHITE: [(chess.C1, chess.B2, chess.D2), (chess.F1, chess.E2, chess.G2)],
    chess.BLACK: [(chess.C8, chess.B7, chess.D7), (chess.F8, chess.E7, chess.G7)],
}


def check(board: chess.Board, allow_promotions: bool = False) -> tuple[bool, list[str]]:
    """Return (ok, issues). `allow_promotions=False` (the default for composed middlegame
    positions) rejects any piece that could only exist through promotion, e.g. two
    light-squared bishops."""
    issues: list[str] = []
    if not board.is_valid():
        st = board.status()
        flags = [n[7:].lower().replace("_", " ") for n in dir(chess)
                 if n.startswith("STATUS_") and n != "STATUS_VALID" and st & getattr(chess, n)]
        issues.append("invalid board: " + ", ".join(flags))
    for color in (chess.WHITE, chess.BLACK):
        who, opp = NAME[color], not color
        pawns = len(board.pieces(chess.PAWN, color))
        light, dark = bishop_colours(board, color)
        promo = promoted_count(board, color)
        if (light > 1 or dark > 1) and not allow_promotions:
            shade = "light" if light > 1 else "dark"
            issues.append(f"{who} has two {shade}-squared bishops")
        if pawns + promo > 8:
            issues.append(f"{who} has more promoted pieces than missing pawns")
        elif promo and not allow_promotions:
            if not (light > 1 or dark > 1):
                issues.append(f"{who} has a piece that could only come from promotion")
        units = chess.popcount(board.occupied_co[color])
        if units > 16:
            issues.append(f"{who} has more than 16 units")
        # pawn captures need missing enemy units
        caps = min_pawn_captures(board, color)
        missing_enemy = 16 - chess.popcount(board.occupied_co[opp])
        if caps > max(0, missing_enemy):
            issues.append(f"{who}'s pawn files need at least {caps} captures, but Black/White has only lost "
                          f"{missing_enemy} unit(s)".replace("Black/White", NAME[opp]))
        # a bishop cannot be off its home square while both cage pawns are unmoved
        for home, p1, p2 in _BISHOP_CAGES[color]:
            caged = all(board.piece_at(p) == chess.Piece(chess.PAWN, color) for p in (p1, p2))
            if not caged:
                continue
            same_shade = [s for s in board.pieces(chess.BISHOP, color) if _light(s) == _light(home)]
            if any(s != home for s in same_shade):
                issues.append(f"{who}'s bishop left {chess.square_name(home)} although "
                              f"{chess.square_name(p1)} and {chess.square_name(p2)} have not moved")
    return not issues, issues
