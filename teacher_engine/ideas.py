"""Ideas and their conditions, for contrast positions: show where an idea works and where it does not.

A contrast changes exactly ONE condition the idea depends on, with a position one natural move away
(a unit stands one legal move from where it is, so it could have come from a different move order).
The engine is the judge: a pair is shown only if the idea works in the question and fails in the contrast.

Idea 1 - release the tension to gain a tempo and prepare a freeing break
    e.g. dxc5 Bxc5: the bishop moves a second time (tempo), and the tension is gone, so e3-e4 comes
    without White getting an isolated d-pawn.
    Conditions                                  contrast (one move different)
    tempo       the recapture costs a move      the recapturing piece is still undeveloped (Bf8)
    recapturer  only a piece that loses time    another knight recaptures (Nd7 instead of Nf6)
    pawn        no pawn can recapture           a pawn recaptures (b6 instead of b7)
    pressure    the break square is not covered an opponent unit covers the break square
    support     the break is supported          one of our supporting units stands elsewhere
"""
from __future__ import annotations

import chess

from . import legality as LG
from .core import move_evals
from .evaluator import expected_score
from .words import how_much_worse

NAMES = {chess.WHITE: "White", chess.BLACK: "Black"}
PNAME = {chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.BISHOP: "bishop", chess.ROOK: "rook",
         chess.QUEEN: "queen", chess.KING: "king"}
HOME = {(chess.WHITE, chess.BISHOP): [chess.C1, chess.F1], (chess.WHITE, chess.KNIGHT): [chess.B1, chess.G1],
        (chess.BLACK, chess.BISHOP): [chess.C8, chess.F8], (chess.BLACK, chess.KNIGHT): [chess.B8, chess.G8]}
VAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 100}
WORKS, FAILS = 0.03, 0.05          # expected-score loss: the idea works / clearly fails


# ---------------------------------------------------------------------------- helpers
def _loss(board: chess.Board, move: chess.Move, fast: bool = False) -> float:
    evs = move_evals(board, fast=fast)
    ev = next((e for e in evs if e["uci"] == move.uci()), None)
    return 1.0 if ev is None else max(0.0, expected_score(evs[0]["cp"]) - expected_score(ev["cp"]))


def _reply(board: chess.Board) -> dict | None:
    return None if board.is_game_over() else move_evals(board)[0]


def _recapture(board: chess.Board, sq: int, tol: float = 0.04) -> dict | None:
    """The best recapture on sq, if it is about as good as the best move (the natural answer)."""
    if board.is_game_over():
        return None
    evs = move_evals(board)
    top = expected_score(evs[0]["cp"])
    caps = [e for e in evs if chess.Move.from_uci(e["uci"]).to_square == sq
            and board.is_capture(chess.Move.from_uci(e["uci"])) and top - expected_score(e["cp"]) <= tol]
    return caps[0] if caps else None


def _hanging(b: chess.Board, sq: int) -> bool:
    p = b.piece_at(sq)
    att = b.attackers(not p.color, sq) if p else []
    if not att:
        return False
    return min(VAL[b.piece_at(a).piece_type] for a in att) < VAL[p.piece_type] or not b.attackers(p.color, sq)


def _one_move(board: chess.Board, frm: int, to: int) -> bool:
    """Could the unit on frm have stood on `to` instead, one legal move away (no jumping over pieces)?"""
    p = board.piece_at(frm)
    if p is None or board.piece_at(to) is not None:
        return False
    b = board.copy(stack=False)
    b.turn = p.color
    if p.piece_type == chess.PAWN:      # a pawn: one or two squares along its own file, either way in time
        if chess.square_file(frm) != chess.square_file(to) or not 1 <= chess.square_rank(to) <= 6:
            return False
        step = 1 if chess.square_rank(to) > chess.square_rank(frm) else -1
        r = chess.square_rank(frm) + step
        while r != chess.square_rank(to):
            if board.piece_at(chess.square(chess.square_file(frm), r)):
                return False
            r += step
        return abs(chess.square_rank(to) - chess.square_rank(frm)) <= 2
    return chess.Move(frm, to) in b.pseudo_legal_moves or chess.Move(to, frm) in _alone(board, frm, to).pseudo_legal_moves


def _alone(board: chess.Board, frm: int, to: int) -> chess.Board:
    """The board with the unit standing on `to`: can it move back to frm (the other direction in time)?"""
    b = board.copy(stack=False)
    p = b.remove_piece_at(frm)
    b.set_piece_at(to, p)
    b.turn = p.color
    return b


def _relocate(board: chess.Board, frm: int, to: int) -> chess.Board | None:
    if not _one_move(board, frm, to):
        return None
    b = board.copy(stack=False)
    p = b.remove_piece_at(frm)
    b.set_piece_at(to, p)
    b.castling_rights = b.clean_castling_rights()
    b.ep_square = None
    ok, _ = LG.check(b)
    if not ok or b.was_into_check() or _hanging(b, to):
        return None
    return b


def _contact_push(board: chess.Board, move: chess.Move) -> bool:
    """A pawn push that meets an enemy pawn (attacks one or can be taken by one): a pawn break."""
    p = board.piece_at(move.from_square)
    if p is None or p.piece_type != chess.PAWN or board.is_capture(move):
        return False
    b = chess.Board(None)
    b.set_piece_at(move.to_square, p)
    hits = b.attacks(move.to_square) & board.pieces(chess.PAWN, not p.color)
    return bool(hits) or bool(board.attackers(not p.color, move.to_square) & board.pieces(chess.PAWN, not p.color))


# ---------------------------------------------------------------------------- idea 1: release tension
def detect_release(board: chess.Board, m: chess.Move) -> dict | None:
    """Pawn takes pawn; the opponent's best answer recaptures with a piece; the mover then has a pawn break."""
    p, cap = board.piece_at(m.from_square), board.piece_at(m.to_square)
    if not (p and cap and p.piece_type == chess.PAWN and cap.piece_type == chess.PAWN):
        return None
    after = board.copy(stack=False)
    after.push(m)
    rep = _recapture(after, m.to_square)
    if not rep:
        return None
    rm = chess.Move.from_uci(rep["uci"])
    if after.piece_at(rm.from_square).piece_type == chess.PAWN:
        return None
    rpiece = after.piece_at(rm.from_square)
    after2 = after.copy(stack=False)
    after2.push(rm)
    brk = None
    for e in move_evals(after2)[:4]:                 # a pawn break among the mover's best answers
        bm = chess.Move.from_uci(e["uci"])
        if _contact_push(after2, bm):
            brk = {"san": e["san"], "uci": e["uci"], "square": bm.to_square}
            break
    second_move = rm.from_square not in HOME.get((rpiece.color, rpiece.piece_type), [])
    return {"idea": "release_tension", "title": "Release the tension to gain a tempo and prepare a break",
            "move": board.san(m), "uci": m.uci(), "capture_sq": m.to_square,
            "recapture": {"san": rep["san"], "uci": rep["uci"], "from": rm.from_square, "piece": rpiece.piece_type},
            "tempo": second_move, "break": brk}


def _release_mutations(board: chess.Board, info: dict):
    """(condition, board, facts) for every one-move-different position that changes one condition."""
    me, opp = board.turn, not board.turn
    sq, rfrom, rtype = info["capture_sq"], info["recapture"]["from"], info["recapture"]["piece"]
    out = []
    # tempo: the recapturing piece is still on its home square
    if info["tempo"]:
        for home in HOME.get((opp, rtype), []):
            b = _relocate(board, rfrom, home)
            if b:
                out.append(("tempo", b, {"frm": rfrom, "to": home, "piece": rtype}))
    # recapturer: another knight (one move away) recaptures instead
    for frm in board.pieces(chess.KNIGHT, opp):
        if frm == rfrom:
            continue
        for to in chess.SquareSet(chess.BB_KNIGHT_ATTACKS[sq]):
            b = _relocate(board, frm, to)
            if b:
                out.append(("recapturer", b, {"frm": frm, "to": to, "piece": chess.KNIGHT}))
    # pawn: a pawn on a neighbouring file stands one square further, so it recaptures
    for frm in board.pieces(chess.PAWN, opp):
        if abs(chess.square_file(frm) - chess.square_file(sq)) != 1:
            continue
        probe_rank = chess.square_rank(sq) + (1 if opp == chess.BLACK else -1)
        to = chess.square(chess.square_file(frm), probe_rank)
        if to != frm:
            b = _relocate(board, frm, to)
            if b:
                out.append(("pawn", b, {"frm": frm, "to": to, "piece": chess.PAWN}))
    brk = info["break"]
    if brk:
        bsq = brk["square"]
        # pressure: an opponent unit one move away covers the break square
        for frm, p in board.piece_map().items():
            if p.color != opp or p.piece_type in (chess.KING, chess.PAWN) or frm == rfrom:
                continue
            for to in chess.SQUARES:
                if to == frm or board.piece_at(to) is not None:
                    continue
                b = _relocate(board, frm, to) if bsq in _alone(board, frm, to).attacks(to) else None
                if b and bsq not in board.attacks(frm):
                    out.append(("pressure", b, {"frm": frm, "to": to, "piece": p.piece_type}))
        # support: one of our units that covers the break square stands one move away from it
        for frm in board.attackers(me, bsq):
            p = board.piece_at(frm)
            if p.piece_type in (chess.KING, chess.PAWN):
                continue
            for to in chess.SQUARES:
                if to == frm or board.piece_at(to):
                    continue
                if bsq in _alone(board, frm, to).attacks(to):
                    continue
                b = _relocate(board, frm, to)
                if b:
                    out.append(("support", b, {"frm": frm, "to": to, "piece": p.piece_type}))
    return out


def _explain_release(board: chess.Board, info: dict, cond: str, f: dict, recap: str | None, brk_now: str | None) -> str:
    me, opp = NAMES[board.turn], NAMES[not board.turn]
    unit = PNAME[f["piece"]]
    frm, to = chess.square_name(f["frm"]), chess.square_name(f["to"])
    mv = info["move"]
    brk = info["break"]["san"] if info["break"] else None
    if cond == "tempo":
        return (f"Here {opp}'s {unit} is still on {to}, so {recap or 'the recapture'} develops it instead of moving it "
                f"a second time. {me} gains no tempo, and {mv} only helps {opp} develop.")
    if cond == "recapturer":
        return (f"Here {opp}'s knight stands on {to} instead of {frm}. {opp} recaptures {recap or 'with the knight'} "
                f"without losing a move" + (f", and the knight on {chess.square_name(info['capture_sq'])} watches "
                f"{chess.square_name(info['break']['square'])}" if brk and info['break']['square'] in
                chess.SquareSet(chess.BB_KNIGHT_ATTACKS[info['capture_sq']]) else "") + ".")
    if cond == "pawn":
        return (f"Here {opp}'s pawn is on {to} instead of {frm}, so {opp} recaptures {recap or 'with the pawn'}: "
                f"no tempo is lost, and {opp} keeps a pawn on {chess.square_name(info['capture_sq'])}"
                + (f", so {brk} no longer frees {me}'s game." if brk else "."))
    if cond == "pressure":
        return (f"Here {opp}'s {unit} stands on {to} instead of {frm} and covers {chess.square_name(info['break']['square'])}. "
                f"After {mv} {recap or ''}, {brk} does not work, so the tempo has nothing to be used for.")
    return (f"Here {me}'s {unit} stands on {to} instead of {frm}, so {chess.square_name(info['break']['square'])} "
            f"is not supported. After {mv} {recap or ''}, {brk} is not ready, so the tempo has nothing to be used for.")


# ---------------------------------------------------------------------------- public
def idea_contrasts(fen: str, move: str, per_condition: int = 1, screen: int = 60) -> dict | None:
    """Contrast pairs for the idea behind `move`, or None when no known idea fits the move."""
    board = chess.Board(fen)
    try:
        m = chess.Move.from_uci(move)
        if m not in board.legal_moves:
            raise ValueError
    except ValueError:
        m = board.parse_san(move)
    info = detect_release(board, m)
    if info is None:
        return None
    me, opp = NAMES[board.turn], NAMES[not board.turn]
    seed_loss = _loss(board, m)
    brk = info["break"]
    rec = info["recapture"]
    works_text = (f"In the question, {info['move']} works: {opp} recaptures {rec['san']}"
                  + (f", so the {PNAME[rec['piece']]} moves a second time ({me} gains a tempo)" if info["tempo"] else "")
                  + (f", and the tension is gone, so {me} can follow with {brk['san']}" if brk else "") + ".")
    if seed_loss > WORKS:
        return {**_public(info), "works_in_question": False, "seed_loss": round(seed_loss, 3),
                "question_text": f"Here {info['move']} is not good (it is {how_much_worse(seed_loss)} than the best move), "
                                 "so there is no 'works' position to contrast with.", "contrasts": []}
    by_cond: dict[str, list] = {}
    cands = _release_mutations(board, info)
    screened = 0
    for cond, b, f in cands:
        if m not in b.legal_moves:
            continue
        screened += 1
        if screened > screen:
            break
        evs_fast = move_evals(b, fast=True)
        top = chess.Move.from_uci(evs_fast[0]["uci"])
        if top.to_square == f["to"] and b.is_capture(top):
            continue                                      # the moved unit can simply be taken: not a contrast
        l_fast = _loss(b, m, fast=True)
        if l_fast >= WORKS:                               # loose screen; the full search below decides
            by_cond.setdefault(cond, []).append((l_fast, b, f))
    contrasts = []
    for cond in ("tempo", "recapturer", "pawn", "pressure", "support"):
        for l_fast, b, f in sorted(by_cond.get(cond, []), key=lambda t: -t[0])[:3]:
            loss = _loss(b, m)                            # confirm with a full search
            if loss < FAILS:
                continue
            best = move_evals(b)[0]
            bm0 = chess.Move.from_uci(best["uci"])
            if bm0.to_square == f["to"] and b.is_capture(bm0):
                continue                                  # it only "works" because the moved unit can be taken
            after = b.copy(stack=False)
            after.push(m)
            rep = _recapture(after, info["capture_sq"], tol=0.06) or _reply(after)
            recap = rep["san"] if rep and chess.Move.from_uci(rep["uci"]).to_square == info["capture_sq"] else None
            # the condition must really be what changed: the new unit recaptures / the break fails
            if cond in ("recapturer", "pawn") and not (rep and chess.Move.from_uci(rep["uci"]).from_square == f["to"]
                                                     and recap):
                continue
            brk_now = None
            if cond in ("pressure", "support"):
                if not (brk and rep and recap):
                    continue                              # the idea's first part (the recapture) must still happen
                after2 = after.copy(stack=False)
                after2.push(chess.Move.from_uci(rep["uci"]))
                bm = chess.Move.from_uci(brk["uci"])
                if bm in after2.legal_moves and _loss(after2, bm) < FAILS:
                    continue                              # the break still works: not this condition
            better = (f" Better there: {best['san']}"
                      + (f" at once: with the {PNAME[f['piece']]} gone from {chess.square_name(f['frm'])}, "
                         f"{best['san']} needs no preparation." if brk and best["uci"] == brk["uci"] else ".")
                      + f" (There {info['move']} is {how_much_worse(loss)}.)")
            contrasts.append({"condition": cond, "fen": b.fen(), "loss_in_contrast": round(loss, 3),
                              "best_in_contrast": best["san"], "recapture": recap,
                              "changed": {"unit": PNAME[f["piece"]], "from": chess.square_name(f["frm"]),
                                          "to": chess.square_name(f["to"])},
                              "explanation": _explain_release(board, info, cond, f, recap, brk_now) + better})
            if sum(1 for c in contrasts if c["condition"] == cond) >= per_condition:
                break
    return {**_public(info), "works_in_question": True, "seed_loss": round(seed_loss, 3),
            "question_text": works_text, "contrasts": contrasts,
            "abstain_reason": None if contrasts else "No one-move-different position changes a condition of this idea."}


def _public(info: dict) -> dict:
    return {"idea": info["idea"], "idea_title": info["title"], "move": info["move"],
            "recapture": info["recapture"]["san"], "break": info["break"]["san"] if info["break"] else None,
            "tempo": info["tempo"]}
