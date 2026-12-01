"""Who wants to move? Zugzwang and tempo in the endgame.

The teacher's question "what if it were the other side's move?" turned into facts:

  * mutual zugzwang   the side to move would rather pass: with the opponent to move the result is better for it
                      (whoever has to move loses ground - opposition, trebuchet, corresponding squares)
  * the move matters  the side to move uses the move: with the opponent to move the result would be worse for it
                      (one tempo decides - take the opposition or the key square now)
  * losing a tempo    the best line brings the same position back with the opponent to move (triangulation)

Results are wins, draws and losses, never numbers: the tablebase when the position is small enough (exact), otherwise
a deeper Stockfish search, and a result that is not clear either way is never used to claim zugzwang.
"""
from __future__ import annotations

import chess

from .core import move_evals, rt
from .strategic_mutations import is_endgame

NAMES = {chess.WHITE: "White", chess.BLACK: "Black"}
WIN_CP, DRAW_CP = 300, 60          # engine scores clear enough to call a win / a draw (working choices)
NODES = 600_000                    # a deeper search than the panel's: tempo questions need it


def _result(board: chess.Board, me: chess.Color) -> tuple[int | None, str]:
    """+1 `me` wins, 0 draw, -1 `me` loses, None not clear; and where the result comes from."""
    if board.is_game_over():
        o = board.outcome()
        return (0 if o.winner is None else (1 if o.winner == me else -1)), "rules"
    r = rt()
    tb = r.tablebase.probe(board)
    if tb:
        w = tb["wdl"]
        v = 1 if w == 2 else -1 if w == -2 else 0          # a cursed win / blessed loss is a draw in practice
        return (v if board.turn == me else -v), "tablebase"
    if not getattr(r.evaluator, "is_strong", False):
        return None, "engine"
    cp, _ = r.evaluator.evaluate(board, nodes=NODES)
    v = 1 if cp >= WIN_CP else -1 if cp <= -WIN_CP else 0 if abs(cp) <= DRAW_CP else None
    if v is None:
        return None, "engine"
    return (v if board.turn == me else -v), "engine"


def _words(v: int, me: chess.Color) -> str:
    return {1: f"{NAMES[me]} wins", 0: "it is a draw", -1: f"{NAMES[not me]} wins"}[v]


def _best_line(board: chess.Board, plies: int = 16) -> list[str]:
    """Best play for both sides, move by move (the engine's own line is too short to show a triangle):
    the tablebase when the position is small enough (fastest win, longest defence), otherwise the engine."""
    r = rt()
    b, line = board.copy(stack=False), []
    for _ in range(plies):
        if b.is_game_over():
            break
        tbm = r.tablebase.best_moves(b) if r.tablebase.probe(b) else None
        uci = tbm[0]["uci"] if tbm else move_evals(b)[0]["uci"]
        m = chess.Move.from_uci(uci)
        line.append(b.san(m))
        b.push(m)
    return line


def _tempo_loss(board: chess.Board, pv: list[str], me: chess.Color) -> list[str] | None:
    """The best line, cut where a position comes back with the other side to move (a tempo lost on purpose)."""
    b = board.copy(stack=False)
    seen = {(b.board_fen(), b.turn): 0}
    for i, san in enumerate(pv[:16]):
        try:
            m = b.parse_san(san)
        except ValueError:
            return None
        b.push(m)
        if b.board_fen() == board.board_fen() and b.turn != board.turn:
            return pv[: i + 1]                              # the starting position, with the opponent to move
        if (b.board_fen(), not b.turn) in seen and b.turn != me:
            return pv[: i + 1]                              # a position from the line, now with the opponent to move
        seen[(b.board_fen(), b.turn)] = i + 1
    return None


def _forcing(board: chess.Board, m: chess.Move) -> bool:
    return board.is_capture(m) or board.gives_check(m) or m.promotion is not None


def analyse(board: chess.Board) -> dict | None:
    """The tempo facts of an endgame position, or None when the move does not change the result."""
    if not is_endgame(board) or board.is_check() or board.is_game_over():
        return None
    me, opp = board.turn, not board.turn
    passed = board.copy(stack=False)
    passed.push(chess.Move.null())
    passed = chess.Board(passed.fen())                      # a clean position: the opponent to move
    now, src = _result(board, me)
    if now is None:
        return None
    then, src2 = _result(passed, me)
    base = {"me": NAMES[me], "opp": NAMES[opp], "now": _words(now, me), "pass_fen": passed.fen(),
            "source": "tablebase" if "tablebase" in (src, src2) else "engine"}
    if then is not None and then > now:
        return {**base, "kind": "mutual", "pass": _words(then, me)}
    if then is not None and then < now:
        # one tempo decides - but only when it is about the move itself: if the best move wins something, or the
        # opponent with the move would simply save or take something, it is tactics, not tempo
        best = chess.Move.from_uci(move_evals(board)[0]["uci"])
        if _forcing(board, best):
            return None
        if not passed.is_game_over() and _forcing(passed, chess.Move.from_uci(move_evals(passed)[0]["uci"])):
            return None
        piece = board.piece_type_at(best.from_square)
        return {**base, "kind": "move_matters", "pass": _words(then, me),
                "how": "king" if piece == chess.KING else "pawn" if piece == chess.PAWN else "piece"}
    if now == 1:                                            # winning either way: is the win a matter of losing a move?
        line = _tempo_loss(board, _best_line(board), me)
        if line:
            return {**base, "kind": "tempo_loss", "pass": _words(then if then is not None else now, me), "line": line}
    return None


# ---------------------------------------------------------------------------- in words
def sentence(z: dict) -> str:
    """The teacher's script: one paragraph."""
    me, opp = z["me"], z["opp"]
    if z["kind"] == "mutual":
        return (f"With {me} to move, {z['now']}; if it were {opp}'s move, {z['pass']}. This is a mutual zugzwang: "
                f"whoever has to move loses ground, and {me} would like to pass. Find the move that gives away the least.")
    if z["kind"] == "move_matters":
        return (f"With {me} to move, {z['now']}; if it were {opp}'s move, {z['pass']}. One tempo decides: {me} must use "
                f"the move now{_how(z)}.")
    return (f"{me} wins, but not by going straight ahead: {me} wins by losing a move. {' '.join(z['line'])} brings the "
            f"position back with {opp} to move, and then {opp} has to give way.")


def _how(z: dict) -> str:
    opp = z["opp"]
    return {"king": f": with the king, taking the opposition or a key square, so that {opp} is the one who has to give way",
            "pawn": f": with the pawns, where every move counts, before {opp} gets the tempo",
            }.get(z.get("how"), f", before {opp} gets the tempo")


def questions(z: dict) -> list[dict]:
    """The framework's questions (ask, answer, likely wrong answer, follow-up, board action)."""
    me, opp = z["me"], z["opp"]
    show = {"label": f"Show it with {opp} to move", "fen": z["pass_fen"]}
    q = lambda ask, ans, likely=None, follow=None, action=None: {  # noqa: E731
        "ask": ask, "answer": ans, "likely_wrong": likely, "follow_up": follow, "action": action}
    if z["kind"] == "mutual":
        return [q(f"Imagine it were {opp}'s move here. Would that be better or worse for {me}?",
                  f"Better: with {opp} to move, {z['pass']}; with {me} to move, {z['now']}.",
                  "Having the move is always an advantage.", f"So would {me} like to pass?", show),
                q(f"{me} cannot pass. What does that mean for choosing a move?",
                  f"It is zugzwang: every {me} move gives something up. Look for the move that gives away the least, "
                  f"or one that keeps the same position type with {opp} to move.")]
    if z["kind"] == "move_matters":
        return [q(f"Imagine it were {opp}'s move here. What would happen?",
                  f"{z['pass'][0].upper() + z['pass'][1:]}. With {me} to move, {z['now']}: one tempo decides.",
                  "It does not matter whose move it is.", f"So how must {me} use the move?", show),
                q(f"How does {me} use the move?", f"Now{_how(z)}.")]
    return [q(f"{me} would win at once if this position came back with {opp} to move. How can {me} lose a move?",
              f"By walking a triangle (or another detour): {' '.join(z['line'])}, and the same position is back with "
              f"{opp} to move.", "Go straight ahead with the king.", f"Why can {opp} not copy the detour?", show)]
