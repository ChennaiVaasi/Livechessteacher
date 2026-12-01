"""Board and move encoding for the CircleChess human-move model (own code, no Maia code).

Everything is seen from the side to move: when Black is to move the board is mirrored
(rank flip, colours swapped), so the network always "plays up the board".

Stored per position (compact, expanded to planes on the GPU at training time):
  boards : int8 [H, 64]   piece codes 0 empty, 1..6 own PNBRQK, 7..12 opponent pnbrqk
                          H = current position + H-1 previous ones (padded by repetition)
  meta   : int16 [META]   see META_FIELDS
Moves: from*64+to (queen promotions included) and 72 extra slots for under-promotions.
"""
from __future__ import annotations

import chess

HISTORY = 4
N_MOVES = 64 * 64 + 8 * 3 * 3          # 4168
# clock fields are seconds, -1 = unknown. "spent" (time used on this move) is a training target, not an input.
META_FIELDS = ["elo_self", "elo_oppo", "castling", "ep_file", "rule50", "clock", "result", "move", "ply",
               "clock_oppo", "base", "inc", "opp_spent", "spent", "pool"]
META = len(META_FIELDS)
M = {k: i for i, k in enumerate(META_FIELDS)}
# rating pool: which scale elo_self / elo_oppo are on. A Lichess 2600 (online, mostly blitz) is a different
# player from a FIDE 2600 (over-the-board grandmaster). Older shards have no "pool" column: train.py adds it
# from the shard's source tag (POOL_OF_SOURCE).
POOL_UNKNOWN, POOL_LICHESS, POOL_FIDE = 0, 1, 2
POOLS = {"unknown": POOL_UNKNOWN, "lichess": POOL_LICHESS, "fide": POOL_FIDE}
POOL_OF_SOURCE = {"lichess": POOL_LICHESS, "gm": POOL_FIDE, "online": POOL_FIDE, "broadcast": POOL_FIDE}
UNDER = {chess.KNIGHT: 0, chess.BISHOP: 1, chess.ROOK: 2}
UNDER_INV = {v: k for k, v in UNDER.items()}


def _sq(sq: int, turn: bool) -> int:
    return sq if turn == chess.WHITE else chess.square_mirror(sq)


def board_codes(board: chess.Board, persp: bool) -> list[int]:
    """64 piece codes from `persp`'s point of view (persp = colour to move in the current position)."""
    out = [0] * 64
    for sq, p in board.piece_map().items():
        code = p.piece_type + (0 if p.color == persp else 6)
        out[_sq(sq, persp)] = code
    return out


def castling_bits(board: chess.Board) -> int:
    me, op = board.turn, not board.turn
    return (int(board.has_kingside_castling_rights(me)) | int(board.has_queenside_castling_rights(me)) << 1
            | int(board.has_kingside_castling_rights(op)) << 2 | int(board.has_queenside_castling_rights(op)) << 3)


def move_index(move: chess.Move, turn: bool) -> int:
    f, t = _sq(move.from_square, turn), _sq(move.to_square, turn)
    if move.promotion and move.promotion != chess.QUEEN:
        df = chess.square_file(t) - chess.square_file(f) + 1          # 0,1,2
        return 4096 + (chess.square_file(f) * 3 + df) * 3 + UNDER[move.promotion]
    return f * 64 + t


def index_move(idx: int, board: chess.Board) -> chess.Move | None:
    """Inverse of move_index for the side to move; None if not legal here."""
    turn = board.turn
    if idx < 4096:
        f, t = idx // 64, idx % 64
        f, t = _sq(f, turn), _sq(t, turn)
        promo = None
        p = board.piece_at(f)
        if p and p.piece_type == chess.PAWN and chess.square_rank(t) in (0, 7):
            promo = chess.QUEEN
        m = chess.Move(f, t, promo)
    else:
        k = idx - 4096
        piece = UNDER_INV[k % 3]
        k //= 3
        df, ff = k % 3 - 1, k // 3
        f = chess.square(ff, 6)
        t = chess.square(ff + df, 7)
        m = chess.Move(_sq(f, turn), _sq(t, turn), piece)
    return m if m in board.legal_moves else None


def legal_indices(board: chess.Board) -> list[int]:
    return [move_index(m, board.turn) for m in board.legal_moves]


def _sec(x) -> int:
    return -1 if x is None or x < 0 else int(min(x, 30000))


def encode(board: chess.Board, history: list[chess.Board], elo_self: int, elo_oppo: int,
           clock: float | None = None, result: int = 0, move: chess.Move | None = None, ply: int = 0,
           clock_oppo: float | None = None, base: float | None = None, inc: float | None = None,
           opp_spent: float | None = None, spent: float | None = None, pool: int = POOL_UNKNOWN):
    """(boards [H][64], meta [META]) for the position `board` (history = earlier boards, oldest first).
    Times in seconds: clock / clock_oppo = remaining before this move, base + inc = time control,
    opp_spent = time the opponent used on their last move, spent = time used on this move (target)."""
    persp = board.turn
    seq = (history + [board])[-HISTORY:]
    seq = [seq[0]] * (HISTORY - len(seq)) + seq
    boards = [board_codes(b, persp) for b in reversed(seq)]       # index 0 = current position
    ep = chess.square_file(board.ep_square) + 1 if board.ep_square is not None and board.has_legal_en_passant() else 0
    meta = [0] * META
    meta[M["elo_self"]], meta[M["elo_oppo"]] = int(elo_self), int(elo_oppo)
    meta[M["castling"]] = castling_bits(board)
    meta[M["ep_file"]] = ep
    meta[M["rule50"]] = min(board.halfmove_clock, 100)
    meta[M["clock"]] = _sec(clock)
    meta[M["clock_oppo"]] = _sec(clock_oppo)
    meta[M["base"]] = _sec(base)
    meta[M["inc"]] = _sec(inc)
    meta[M["opp_spent"]] = _sec(opp_spent)
    meta[M["spent"]] = _sec(spent)
    meta[M["result"]] = result
    meta[M["move"]] = move_index(move, persp) if move is not None else -1
    meta[M["ply"]] = min(ply, 30000)
    meta[M["pool"]] = int(pool)
    return boards, meta
