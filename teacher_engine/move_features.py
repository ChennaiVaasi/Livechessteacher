"""Per-move features for the custom probability engine.

Depends only on python-chess, so the same code runs in Chess Lab (prediction) and in the
Maia virtualenv (fitting). Every feature is a number for one legal move in one position;
the model adds  sum(w_i * feature_i)  to  alpha * log p_base(move).
"""
from __future__ import annotations

import math

import chess

VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}

# name -> human description (order matters: it is the weight-vector order)
FEATURES = {
    "capture": "the move captures",
    "recapture": "captures on the square the opponent just moved to",
    "check": "the move gives check",
    "castle": "castling",
    "king_move": "a king move other than castling",
    "pawn_move": "a pawn move",
    "retreat": "a piece moves back towards its own side",
    "hangs": "the moved piece can be taken for free or by a cheaper piece",
    "wins_material": "captures an undefended piece or a more valuable one",
    "promotion": "promotes a pawn",
    "engine_loss": "expected-score loss vs the best move (0–1; 0 when no engine evaluation is given)",
    "lowclk_x_logp": "time trouble (<30 s) × log p_base: lets the model flatten choices under time pressure",
}
NAMES = list(FEATURES)


def expected_score(cp: float) -> float:
    return 1 / (1 + math.exp(-cp / 400))


def _hangs(after: chess.Board, sq: int, color: bool) -> bool:
    piece = after.piece_at(sq)
    if piece is None or piece.piece_type == chess.KING:
        return False
    attackers = after.attackers(not color, sq)
    if not attackers:
        return False
    if not after.attackers(color, sq):
        return True
    cheapest = min(VALUE[after.piece_type_at(a)] or 100 for a in attackers)
    return cheapest < VALUE[piece.piece_type]


def move_features(board: chess.Board, move: chess.Move, evals: dict[str, float] | None = None,
                  best_cp: float | None = None, clock_s: float | None = None, logp: float = 0.0) -> list[float]:
    """Feature vector (order = NAMES). `evals` = {uci: cp after move, mover's POV}."""
    color = board.turn
    piece = board.piece_at(move.from_square)
    victim = board.piece_at(move.to_square) if not board.is_en_passant(move) else chess.Piece(chess.PAWN, not color)
    capture = board.is_capture(move)
    last_to = board.peek().to_square if board.move_stack else None
    after = board.copy(stack=False)
    after.push(move)
    dr = chess.square_rank(move.to_square) - chess.square_rank(move.from_square)
    retreat = piece.piece_type not in (chess.PAWN, chess.KING) and (dr < 0 if color == chess.WHITE else dr > 0)
    wins = False
    if capture and victim is not None:
        defended = bool(board.attackers(not color, move.to_square))
        wins = (not defended) or VALUE[victim.piece_type] > VALUE[piece.piece_type]
    loss = 0.0
    if evals and move.uci() in evals and best_cp is not None:
        loss = max(0.0, expected_score(best_cp) - expected_score(evals[move.uci()]))
    low = 1.0 if clock_s is not None and clock_s < 30 else 0.0
    return [
        float(capture),
        float(capture and move.to_square == last_to),
        float(board.gives_check(move)),
        float(board.is_castling(move)),
        float(piece.piece_type == chess.KING and not board.is_castling(move)),
        float(piece.piece_type == chess.PAWN),
        float(retreat),
        float(_hangs(after, move.to_square, color)),
        float(wins),
        float(move.promotion is not None),
        loss,
        low * logp,
    ]


def position_features(board: chess.Board, base: dict[str, float], evals: dict[str, float] | None = None,
                      clock_s: float | None = None) -> tuple[list[str], list[float], list[list[float]]]:
    """(ucis, log p_base, feature rows) for every legal move with a base probability."""
    best = max(evals.values()) if evals else None
    ucis, logps, rows = [], [], []
    for m in board.legal_moves:
        u = m.uci()
        lp = math.log(max(base.get(u, 0.0), 1e-6))
        ucis.append(u)
        logps.append(lp)
        rows.append(move_features(board, m, evals, best, clock_s, lp))
    return ucis, logps, rows
