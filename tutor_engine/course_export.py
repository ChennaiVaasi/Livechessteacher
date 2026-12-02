"""Course positions as truncated puzzle PGNs (the workspace's puzzle PGN rule).

Each position starts ONE half-move before the solving position: SetUp/FEN is the position before the opponent's
lead-in move, the lead-in is the first move, then the solution and everything the source has after it (main line,
side lines, comments, NAGs). Earlier game history is removed; move numbers and the side to move are kept. When the
source has no move before the question, the question itself is the start and no lead-in is invented. The solving
side's prompt goes after the lead-in move. The original files are never changed.

    python -m tutor_engine.course_export [out_dir]     # every course, one PGN per module, plus a report
"""
from __future__ import annotations

import csv
import io
import os
import re
import sys

import chess
import chess.pgn

from . import courses as C

NAMES = {chess.WHITE: "White", chess.BLACK: "Black"}
DEFAULT_OUT = os.path.join(C.HERE, "Course PGN exports - truncated")


def _copy(src, dst):
    for v in src.variations:
        d = dst.add_variation(v.move, comment=v.comment, starting_comment=v.starting_comment, nags=set(v.nags))
        _copy(v, d)


def _question_node(game: chess.pgn.Game, fen: str):
    target = chess.Board(fen)
    for n in [game, *game.mainline()]:
        b = n.board()
        if b.board_fen() == target.board_fen() and b.turn == target.turn:
            return n
    return None


def truncate(pgn_text: str, question_fen: str, solution_uci: str | None) -> tuple[chess.pgn.Game, dict]:
    """The truncated game for one course position, and a check of it against the source."""
    src = chess.pgn.read_game(io.StringIO(pgn_text))
    q = _question_node(src, question_fen)
    if q is None:
        raise ValueError("the question position is not on the source's main line")
    lead = q if q.parent is not None else None          # the move that led to the question
    start = (lead.parent if lead else q).board()
    out = chess.pgn.Game()
    for k, v in src.headers.items():
        if k not in ("FEN", "SetUp", "PlyCount", "Result"):
            out.headers[k] = v
    out.headers["Result"] = src.headers.get("Result", "*")
    out.setup(start)
    keep_root = [c for c in (src.comment,) if c and "lead-in" in c.lower()]
    me = NAMES[chess.Board(question_fen).turn]
    if lead:
        out.headers["PuzzleLeadIn"] = "1"
        out.comment = keep_root[0] if keep_root else "Play the lead-in move, then solve."
        prompt = lead.comment or ""
        if not re.search(r"\bto move\b", prompt, re.I):        # the solving side's prompt, after the lead-in
            prompt = (f"{me} to move. " + prompt).strip()
        node = out.add_variation(lead.move, comment=prompt, nags=set(lead.nags))
    else:
        node = out
        if not re.search(r"\bto move\b", src.comment or "", re.I):
            out.comment = (f"{me} to move. " + (src.comment or "")).strip()
        else:
            out.comment = src.comment
    _copy(q, node)

    # check: the lead-in reaches the question, the next move is the solution, the rest matches the source
    b = out.board()
    moves = list(out.mainline_moves())
    i = 0
    if lead:
        b.push(moves[0])
        i = 1
    reaches = b.board_fen() == chess.Board(question_fen).board_fen() and b.turn == chess.Board(question_fen).turn
    sol_ok = solution_uci is None or (len(moves) > i and moves[i].uci() == solution_uci)
    src_rest = [n.move for n in q.mainline()]
    rest_ok = moves[i:] == src_rest
    check = {"lead_in": bool(lead), "reaches_question": reaches, "solution_second": sol_ok, "rest_matches": rest_ok,
             "plies_removed": len(list(src.mainline_moves())) - len(moves),
             "start_fen": start.fen(), "question_fen": question_fen}
    return out, check


def position_pgn(cid: str, mid: str, index: int) -> tuple[str, dict]:
    """One course position as a truncated PGN (for the teacher panel)."""
    games = C._games(cid, mid)
    p = C.position(cid, mid, index)
    if p["kind"] != "position":
        return games[index], {"kind": "game"}
    g, check = truncate(games[index], p["fen"], p.get("solution_uci"))
    return str(g), check


# a second selection of the same 1990 tactics database: not exported (the strict set is)
SKIP = {"1990-tactics-puzzles-by-theme-looser-rule"}


def export_all(out_dir: str = DEFAULT_OUT, skip: set[str] = SKIP) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    rows, totals = [], {"positions": 0, "with_lead_in": 0, "no_preceding_move": 0, "failed_checks": 0,
                        "errors": 0, "games_skipped": 0}
    for c in C.courses():
        if c["id"] in skip:
            continue
        cdir = os.path.join(out_dir, re.sub(r'[<>:"/\\|?*]', "_", c["name"]))
        os.makedirs(cdir, exist_ok=True)
        for m in c["modules"]:
            if m["kind"] != "positions":
                totals["games_skipped"] += m["positions"]
                continue
            games = C._games(c["id"], m["id"])
            parts = []
            for i in range(len(games)):
                try:
                    p = C.position(c["id"], m["id"], i)
                    if p["kind"] != "position" or (p["fen"].split(" ")[0] == chess.STARTING_BOARD_FEN
                                                   and not p.get("prev_fen")):
                        totals["games_skipped"] += 1        # a complete game kept in a positions module
                        continue
                    g, ck = truncate(games[i], p["fen"], p.get("solution_uci"))
                except Exception as e:  # noqa: BLE001
                    totals["errors"] += 1
                    rows.append({"course": c["name"], "module": m["name"], "index": i + 1, "status": f"error: {e}"})
                    continue
                totals["positions"] += 1
                if not list(g.mainline_moves()):
                    totals["study_positions_without_moves"] = totals.get("study_positions_without_moves", 0) + 1
                totals["with_lead_in" if ck["lead_in"] else "no_preceding_move"] += 1
                ok = ck["reaches_question"] and ck["solution_second"] and ck["rest_matches"]
                if not ok:
                    totals["failed_checks"] += 1
                rows.append({"course": c["name"], "module": m["name"], "index": i + 1,
                             "status": "ok" if ok else "check failed", "lead_in": ck["lead_in"],
                             "reaches_question": ck["reaches_question"], "solution_second": ck["solution_second"],
                             "rest_matches": ck["rest_matches"], "plies_removed": ck["plies_removed"]})
                parts.append(str(g))
            name = re.sub(r'[<>:"/\\|?*]', "_", m["name"]) + ".pgn"
            with open(os.path.join(cdir, name), "w", encoding="utf-8", newline="\n") as fh:
                fh.write("\n\n".join(parts) + "\n")
    with open(os.path.join(out_dir, "report.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["course", "module", "index", "status", "lead_in", "reaches_question",
                                           "solution_second", "rest_matches", "plies_removed"])
        w.writeheader()
        w.writerows(rows)
    return totals


if __name__ == "__main__":
    print(export_all(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_OUT))
