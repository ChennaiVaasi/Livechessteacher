"""Objective evaluation (Engine: Stockfish / Syzygy, with a built-in fallback).

All scores are centipawns from the *side to move's* perspective unless the key says
`_white`. Mates are mapped to +/- (MATE - plies). Losses are expressed on the
expected-score scale (0..1) so that they are comparable across positions.
"""
from __future__ import annotations

import math
import os
import shutil
import threading
from dataclasses import dataclass, field

import chess
import chess.engine

MATE = 100_000
PIECE_VALUE = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
               chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}


def expected_score(cp: float) -> float:
    """Logistic win-expectancy for the side whose score this is (0..1)."""
    if cp >= MATE - 1000:
        return 1.0
    if cp <= -(MATE - 1000):
        return 0.0
    return 1.0 / (1.0 + 10 ** (-cp / 400.0))


def fmt_cp(cp: float) -> str:
    if abs(cp) >= MATE - 1000:
        plies = MATE - abs(cp)
        return f"{'' if cp > 0 else '-'}M{max(1, math.ceil(plies / 2))}"
    return f"{cp / 100:+.2f}"


@dataclass
class MoveEval:
    uci: str
    san: str
    cp: float              # after the move, from the mover's perspective
    pv: list[str] = field(default_factory=list)

    def as_dict(self):
        return {"uci": self.uci, "san": self.san, "cp": round(self.cp),
                "display": fmt_cp(self.cp), "expected_score": round(expected_score(self.cp), 4),
                "pv": self.pv}


# --------------------------------------------------------------------------- fallback
# Small piece-square tables (white's point of view, a8..h8 first row like a diagram).
_PST = {
    chess.PAWN: [0, 0, 0, 0, 0, 0, 0, 0, 50, 50, 50, 50, 50, 50, 50, 50, 10, 10, 20, 30, 30, 20, 10, 10,
                 5, 5, 10, 25, 25, 10, 5, 5, 0, 0, 0, 20, 20, 0, 0, 0, 5, -5, -10, 0, 0, -10, -5, 5,
                 5, 10, 10, -20, -20, 10, 10, 5, 0, 0, 0, 0, 0, 0, 0, 0],
    chess.KNIGHT: [-50, -40, -30, -30, -30, -30, -40, -50, -40, -20, 0, 0, 0, 0, -20, -40, -30, 0, 10, 15, 15, 10, 0, -30,
                   -30, 5, 15, 20, 20, 15, 5, -30, -30, 0, 15, 20, 20, 15, 0, -30, -30, 5, 10, 15, 15, 10, 5, -30,
                   -40, -20, 0, 5, 5, 0, -20, -40, -50, -40, -30, -30, -30, -30, -40, -50],
    chess.BISHOP: [-20, -10, -10, -10, -10, -10, -10, -20, -10, 0, 0, 0, 0, 0, 0, -10, -10, 0, 5, 10, 10, 5, 0, -10,
                   -10, 5, 5, 10, 10, 5, 5, -10, -10, 0, 10, 10, 10, 10, 0, -10, -10, 10, 10, 10, 10, 10, 10, -10,
                   -10, 5, 0, 0, 0, 0, 5, -10, -20, -10, -10, -10, -10, -10, -10, -20],
    chess.ROOK: [0, 0, 0, 0, 0, 0, 0, 0, 5, 10, 10, 10, 10, 10, 10, 5, -5, 0, 0, 0, 0, 0, 0, -5, -5, 0, 0, 0, 0, 0, 0, -5,
                 -5, 0, 0, 0, 0, 0, 0, -5, -5, 0, 0, 0, 0, 0, 0, -5, -5, 0, 0, 0, 0, 0, 0, -5, 0, 0, 0, 5, 5, 0, 0, 0],
    chess.QUEEN: [-20, -10, -10, -5, -5, -10, -10, -20, -10, 0, 0, 0, 0, 0, 0, -10, -10, 0, 5, 5, 5, 5, 0, -10,
                  -5, 0, 5, 5, 5, 5, 0, -5, 0, 0, 5, 5, 5, 5, 0, -5, -10, 5, 5, 5, 5, 5, 0, -10,
                  -10, 0, 5, 0, 0, 0, 0, -10, -20, -10, -10, -5, -5, -10, -10, -20],
    chess.KING: [-30, -40, -40, -50, -50, -40, -40, -30, -30, -40, -40, -50, -50, -40, -40, -30,
                 -30, -40, -40, -50, -50, -40, -40, -30, -30, -40, -40, -50, -50, -40, -40, -30,
                 -20, -30, -30, -40, -40, -30, -30, -20, -10, -20, -20, -20, -20, -20, -20, -10,
                 20, 20, 0, 0, 0, 0, 20, 20, 20, 30, 10, 0, 0, 10, 30, 20],
}
_KING_END = [-50, -40, -30, -20, -20, -30, -40, -50, -30, -20, -10, 0, 0, -10, -20, -30, -30, -10, 20, 30, 30, 20, -10, -30,
             -30, -10, 30, 40, 40, 30, -10, -30, -30, -10, 30, 40, 40, 30, -10, -30, -30, -10, 20, 30, 30, 20, -10, -30,
             -30, -30, 0, 0, 0, 0, -30, -30, -50, -30, -30, -30, -30, -30, -30, -50]


def _pst(piece_type: int, color: bool, sq: int, endgame: bool) -> int:
    idx = (7 - chess.square_rank(sq)) * 8 + chess.square_file(sq) if color == chess.WHITE \
        else chess.square_rank(sq) * 8 + chess.square_file(sq)
    if piece_type == chess.KING and endgame:
        return _KING_END[idx]
    return _PST[piece_type][idx]


def static_eval(board: chess.Board) -> int:
    """Material + PST from side-to-move perspective."""
    if board.is_checkmate():
        return -MATE
    if board.is_stalemate() or board.is_insufficient_material():
        return 0
    non_pawn = sum(PIECE_VALUE[p.piece_type] for p in board.piece_map().values()
                   if p.piece_type not in (chess.PAWN, chess.KING))
    endgame = non_pawn <= 1300
    score = 0
    for sq, p in board.piece_map().items():
        v = PIECE_VALUE[p.piece_type] + _pst(p.piece_type, p.color, sq, endgame)
        score += v if p.color == chess.WHITE else -v
    # bishop pair
    for color, sign in ((chess.WHITE, 1), (chess.BLACK, -1)):
        if len(board.pieces(chess.BISHOP, color)) >= 2:
            score += 30 * sign
    return score if board.turn == chess.WHITE else -score


class FallbackEvaluator:
    """Small alpha-beta searcher. Clearly weaker than Stockfish; used so the
    service works out of the box. Every result is labelled with its source."""

    name = "fallback-alphabeta"
    is_strong = False

    def __init__(self, depth: int = 2):
        self.depth = depth
        self._nodes = 0

    def _order(self, board: chess.Board):
        def key(m):
            s = 0
            if board.is_capture(m):
                victim = board.piece_at(m.to_square)
                attacker = board.piece_at(m.from_square)
                vv = PIECE_VALUE[victim.piece_type] if victim else 100
                s += 10_000 + vv - (PIECE_VALUE[attacker.piece_type] // 10 if attacker else 0)
            if m.promotion:
                s += 9_000
            return -s
        return sorted(board.legal_moves, key=key)

    def _quiesce(self, board, alpha, beta, qdepth=0):
        self._nodes += 1
        stand = static_eval(board)
        if stand >= beta:
            return beta
        if alpha < stand:
            alpha = stand
        if qdepth > 6:
            return stand
        for m in self._order(board):
            if not (board.is_capture(m) or m.promotion):
                break
            board.push(m)
            score = -self._quiesce(board, -beta, -alpha, qdepth + 1)
            board.pop()
            if score >= beta:
                return beta
            if score > alpha:
                alpha = score
        return alpha

    def _search(self, board, depth, alpha, beta, ply):
        if board.is_checkmate():
            return -(MATE - ply), []
        if board.is_stalemate() or board.is_insufficient_material() or board.can_claim_fifty_moves() \
                or board.is_repetition(2):
            return 0, []
        if depth <= 0:
            return self._quiesce(board, alpha, beta), []
        best_pv: list[chess.Move] = []
        for m in self._order(board):
            board.push(m)
            score, pv = self._search(board, depth - 1, -beta, -alpha, ply + 1)
            score = -score
            board.pop()
            if score >= beta:
                return beta, [m] + pv
            if score > alpha:
                alpha, best_pv = score, [m] + pv
        return alpha, best_pv

    def analyse_moves(self, board: chess.Board, depth: int | None = None, **_) -> list[MoveEval]:
        depth = self.depth if depth is None else depth
        out = []
        for m in board.legal_moves:
            san = board.san(m)
            board.push(m)
            score, pv = self._search(board, depth - 1, -MATE - 1, MATE + 1, 1)
            # pv in SAN
            pv_san, b2 = [], board.copy()
            for pm in pv[:6]:
                pv_san.append(b2.san(pm))
                b2.push(pm)
            board.pop()
            out.append(MoveEval(m.uci(), san, -score, [san] + pv_san))
        out.sort(key=lambda e: -e.cp)
        return out

    def evaluate(self, board: chess.Board, depth: int | None = None, **_) -> tuple[float, list[str]]:
        if board.is_game_over():
            return (-MATE if board.is_checkmate() else 0), []
        moves = self.analyse_moves(board, depth)
        return moves[0].cp, moves[0].pv

    def close(self):
        pass


class StockfishEvaluator:
    name = "stockfish"
    is_strong = True

    def __init__(self, path: str, nodes: int = 120_000, threads: int = 4, hash_mb: int = 256):
        self.path = path
        self.nodes = nodes
        self._lock = threading.Lock()
        self.engine = chess.engine.SimpleEngine.popen_uci(path)
        opts = {"Threads": threads, "Hash": hash_mb}
        tb = syzygy_path()
        if tb:
            opts["SyzygyPath"] = tb   # Stockfish also searches with perfect endgame knowledge
        self.engine.configure(opts)
        self.name = f"stockfish ({self.engine.id.get('name', 'unknown')})"

    @staticmethod
    def _cp(score: chess.engine.PovScore, color: bool) -> float:
        s = score.pov(color)
        return s.score(mate_score=MATE)

    def analyse_moves(self, board: chess.Board, nodes: int | None = None, **_) -> list[MoveEval]:
        n = len(list(board.legal_moves))
        if n == 0:
            return []
        with self._lock:
            infos = self.engine.analyse(board, chess.engine.Limit(nodes=(nodes or self.nodes) * max(1, n // 4)),
                                        multipv=n)
        out = []
        for info in infos:
            pv = info.get("pv") or []
            if not pv:
                continue
            b2, pv_san = board.copy(), []
            for pm in pv[:7]:
                pv_san.append(b2.san(pm))
                b2.push(pm)
            out.append(MoveEval(pv[0].uci(), pv_san[0], self._cp(info["score"], board.turn), pv_san))
        out.sort(key=lambda e: -e.cp)
        return out

    def evaluate(self, board: chess.Board, nodes: int | None = None, **_) -> tuple[float, list[str]]:
        if board.is_game_over():
            return (-MATE if board.is_checkmate() else 0), []
        with self._lock:
            info = self.engine.analyse(board, chess.engine.Limit(nodes=nodes or self.nodes))
        pv = info.get("pv") or []
        b2, pv_san = board.copy(), []
        for pm in pv[:7]:
            pv_san.append(b2.san(pm))
            b2.push(pm)
        return self._cp(info["score"], board.turn), pv_san

    def close(self):
        try:
            self.engine.quit()
        except Exception:
            pass


def syzygy_path() -> str | None:
    """SYZYGY_PATH if set, else engines/syzygy when it holds table files."""
    path = os.environ.get("SYZYGY_PATH")
    if path:
        return path
    local = os.path.join(os.path.dirname(os.path.dirname(__file__)), "engines", "syzygy")
    if os.path.isdir(local) and any(f.endswith(".rtbw") for f in os.listdir(local)):
        return local
    return None


class Tablebase:
    def __init__(self, path: str | None):
        self.tb = None
        if path and os.path.isdir(path):
            import chess.syzygy
            self.tb = chess.syzygy.open_tablebase(path)

    @property
    def available(self):
        return self.tb is not None

    @property
    def max_pieces(self) -> int:
        if not self.tb:
            return 0
        names = list(getattr(self.tb, "wdl", {}).keys())
        return max((len(n.replace("v", "")) for n in names), default=0)

    def best_moves(self, board: chess.Board) -> list[dict] | None:
        """Every legal move with its tablebase result (mover's perspective), best first."""
        if not self.tb or len(board.piece_map()) > self.max_pieces:
            return None
        out = []
        for m in board.legal_moves:
            b = board.copy(stack=False)
            b.push(m)
            try:
                if b.is_checkmate():
                    wdl, dtz = 2, 1
                else:
                    wdl, dtz = -self.tb.probe_wdl(b), -self.tb.probe_dtz(b)
            except Exception:
                return None
            out.append({"uci": m.uci(), "san": board.san(m), "wdl": wdl, "dtz": dtz,
                        "outcome": {2: "win", 1: "cursed win", 0: "draw", -1: "blessed loss", -2: "loss"}[wdl]})
        # wins: fastest conversion first; losses: longest resistance first
        out.sort(key=lambda r: (-r["wdl"], abs(r["dtz"]) if r["wdl"] > 0 else -abs(r["dtz"])))
        return out

    def probe(self, board: chess.Board):
        if not self.tb or len(board.piece_map()) > self.max_pieces:
            return None
        try:
            wdl = self.tb.probe_wdl(board)
            dtz = self.tb.probe_dtz(board)
        except Exception:
            return None
        return {"wdl": wdl, "dtz": dtz,
                "outcome": {2: "win", 1: "cursed win", 0: "draw", -1: "blessed loss", -2: "loss"}[wdl],
                "perspective": "side to move", "source": "syzygy"}


def make_evaluator():
    path = os.environ.get("STOCKFISH_PATH") or shutil.which("stockfish") or shutil.which("stockfish.exe")
    local = os.path.join(os.path.dirname(os.path.dirname(__file__)), "engines")
    if not path and os.path.isdir(local):
        for root, _, files in os.walk(local):
            for f in files:
                if f.lower().startswith("stockfish") and (f.lower().endswith(".exe") or "." not in f):
                    path = os.path.join(root, f)
                    break
            if path:
                break
    if path:
        try:
            return StockfishEvaluator(path)
        except Exception as e:  # pragma: no cover
            print(f"[teacher-engine] Stockfish at {path} failed to start: {e}; using fallback")
    return FallbackEvaluator()
