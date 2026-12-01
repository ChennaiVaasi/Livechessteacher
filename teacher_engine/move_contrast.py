"""Move-focused contrast positions: the same position with one piece placed differently, chosen so that the
move being taught changes its value.

Example: White's dxc5 is fine when Black can only recapture with the bishop, but with Black's knight on d7
(instead of f6) or the pawn on b6 (instead of b7), Black recaptures with a better unit and dxc5 is no longer good.

Mutations are relocations of the opponent's own units (material stays equal), aimed at the move's target square:
    * a knight, bishop, rook or queen moved to a square from which it recaptures there
    * a pawn on a neighbouring file moved one or two squares so that it recaptures there
    * a unit that recaptures there now moved away
Each candidate is checked for legality and judged by the evaluator (fast screen, then a full search).
"""
from __future__ import annotations

import chess

from . import legality as LG
from .core import move_evals
from .evaluator import expected_score

PNAME = {chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.BISHOP: "bishop", chess.ROOK: "rook",
         chess.QUEEN: "queen", chess.KING: "king"}
NAMES = {chess.WHITE: "White", chess.BLACK: "Black"}


def _loss(board: chess.Board, move: chess.Move, fast: bool) -> tuple[float, dict, dict | None]:
    evs = move_evals(board, fast=fast)
    best = evs[0]
    ev = next((e for e in evs if e["uci"] == move.uci()), None)
    if ev is None:
        return 1.0, best, None
    return max(0.0, expected_score(best["cp"]) - expected_score(ev["cp"])), best, ev


def _relocated(board: chess.Board, frm: int, to: int) -> chess.Board | None:
    b = board.copy(stack=False)
    piece = b.remove_piece_at(frm)
    if piece is None or b.piece_at(to) is not None:
        return None
    b.set_piece_at(to, piece)
    b.castling_rights = b.clean_castling_rights()
    b.ep_square = None
    return b


def _from(sq: int, p: chess.Piece) -> chess.Board:
    """A board with only `p` on `sq` (and kings off-board): its moves = the squares it reaches in one move."""
    b = chess.Board(None)
    b.set_piece_at(sq, p)
    b.turn = p.color
    return b


def _hanging(b: chess.Board, sq: int) -> bool:
    """Is the unit on sq simply en prise (attacked by something cheaper, or attacked and undefended)?"""
    p = b.piece_at(sq)
    if p is None:
        return False
    att = b.attackers(not p.color, sq)
    if not att:
        return False
    val = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 100}
    cheapest = min(val[b.piece_at(a).piece_type] for a in att)
    return cheapest < val[p.piece_type] or not b.attackers(p.color, sq)


def _candidates(board: chess.Board, move: chess.Move):
    """(board, description) relocations of the recapturing side's units around the move's target square."""
    sq = move.to_square
    side = not board.turn                 # the side that answers the move (e.g. recaptures)
    after = board.copy(stack=False)
    after.push(move)
    seen = set()

    mover = board.copy(stack=False)
    mover.turn = side                     # the unit must be one move away from where it stands now

    def reachable(frm, to):
        p = board.piece_at(frm)
        if p.piece_type == chess.PAWN:    # a pawn one or two squares along its file, either way in time
            return chess.square_file(frm) == chess.square_file(to) and abs(chess.square_rank(frm) - chess.square_rank(to)) <= 2
        return chess.Move(frm, to) in mover.pseudo_legal_moves      # a real move from where it stands (no jumping)

    def emit(frm, to, why):
        if not reachable(frm, to):
            return None
        b = _relocated(board, frm, to)
        if b is None or (frm, to) in seen:
            return None
        seen.add((frm, to))
        p = board.piece_at(frm)
        if _hanging(b, to):
            return None
        return b, f"the {PNAME[p.piece_type]} on {chess.square_name(to)} instead of {chess.square_name(frm)}", why

    out = []
    # 1. pieces moved to a square that attacks the target square
    for frm, p in board.piece_map().items():
        if p.color != side or p.piece_type in (chess.KING, chess.PAWN):
            continue
        for to in chess.SQUARES:
            if to == frm or board.piece_at(to) is not None or to == sq:
                continue
            probe = after.copy(stack=False)
            probe.remove_piece_at(frm)
            probe.set_piece_at(to, p)
            if sq in probe.attacks(to):
                r = emit(frm, to, "recaptures")
                if r:
                    out.append(r)
    # 2. pawns on the neighbouring files, one or two squares along their own file
    for frm in board.pieces(chess.PAWN, side):
        if abs(chess.square_file(frm) - chess.square_file(sq)) != 1:
            continue
        for dr in (-2, -1, 1, 2):
            rank = chess.square_rank(frm) + dr
            if not 1 <= rank <= 6:
                continue
            to = chess.square(chess.square_file(frm), rank)
            probe = chess.Board(None)
            probe.set_piece_at(to, chess.Piece(chess.PAWN, side))
            if sq in probe.attacks(to):
                r = emit(frm, to, "recaptures with a pawn")
                if r:
                    out.append(r)
    # 3. a current recapturer moved away (to a nearby empty square that no longer covers the target)
    for frm in after.attackers(side, sq):
        p = board.piece_at(frm)
        if p is None or p.piece_type == chess.KING:
            continue
        for to in board.attacks(frm) if p.piece_type != chess.PAWN else []:
            if board.piece_at(to) is None and chess.square_distance(frm, to) <= 2:
                probe = after.copy(stack=False)
                probe.remove_piece_at(frm)
                probe.set_piece_at(to, p)
                if sq not in probe.attacks(to):
                    r = emit(frm, to, "can no longer recapture")
                    if r:
                        out.append(r)
    return out


def move_contrast(fen: str, move: str, rating: int = 1400, count: int = 3, screen: int = 40) -> dict:
    board = chess.Board(fen)
    try:
        m = chess.Move.from_uci(move)
        if m not in board.legal_moves:
            raise ValueError
    except ValueError:
        m = board.parse_san(move)
    san = board.san(m)
    seed_loss, seed_best, _ = _loss(board, m, fast=False)
    seed_good = seed_loss <= 0.03
    found = []
    for b, desc, why in _candidates(board, m)[: screen * 3]:
        ok, _issues = LG.check(b)
        if not ok or m not in b.legal_moves or b.is_check() or b.was_into_check():
            continue
        loss, best, _ = _loss(b, m, fast=True)
        flips = (loss >= 0.06) if seed_good else (loss <= 0.03)
        if flips:
            found.append((abs(loss - seed_loss), b, desc, why))
        if len(found) >= screen:
            break
    found.sort(key=lambda t: -t[0])
    results = []
    for _, b, desc, why in found[: count * 2]:
        loss, best, ev = _loss(b, m, fast=False)                 # confirm with a full search
        flips = (loss >= 0.06) if seed_good else (loss <= 0.03)
        if not flips:
            continue
        after = b.copy(stack=False)
        after.push(m)
        reply = move_evals(after)[0] if not after.is_game_over() else None
        if best["uci"] != m.uci() and b.piece_at(chess.Move.from_uci(best["uci"]).to_square) is not None                 and b.piece_at(chess.Move.from_uci(best["uci"]).to_square).color != b.turn                 and chess.Move.from_uci(best["uci"]).to_square == chess.parse_square(desc.split(" on ")[1].split(" ")[0]):
            continue                                   # the contrast only works because the moved unit can be taken
        if "recaptures" in why and seed_good and not (reply and chess.Move.from_uci(reply["uci"]).to_square == m.to_square):
            continue                                   # the point is the recapture: it must actually happen
        who = NAMES[not board.turn]
        if seed_good:
            text = (f"With {desc}, {san} is no longer good (it gives away about {loss:.0%}): "
                    f"{who} answers {reply['san'] if reply else '—'}"
                    + (f" ({' '.join(reply['pv'][1:4])})" if reply and len(reply.get('pv', [])) > 1 else "")
                    + f". Better there: {best['san']}.")
        else:
            text = (f"With {desc}, {san} works: it is {'the best move' if loss <= 0.005 else 'a good move'} there"
                    + (f" ({who} answers {reply['san']})" if reply else "") + ".")
        results.append({"fen": b.fen(), "change": desc, "mechanism": why, "move": san,
                        "loss_in_question": round(seed_loss, 3), "loss_in_contrast": round(loss, 3),
                        "best_in_contrast": best["san"], "reply": reply["san"] if reply else None,
                        "explanation": text})
        if len(results) >= count:
            break
    return {"fen": fen, "move": san, "loss_in_question": round(seed_loss, 3),
            "verdict_in_question": "good" if seed_good else "not good", "best_in_question": seed_best["san"],
            "contrasts": results,
            "abstain_reason": None if results else
            f"No single relocation of {NAMES[not board.turn]}'s units near {chess.square_name(m.to_square)} "
            f"changes whether {san} is good."}
