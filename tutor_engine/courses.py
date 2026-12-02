"""Course library: the CircleChess courses and puzzle sets (PGN files) as practice material for the tutor.

A course is a folder under one of the course roots (default: the folder this project lives in, i.e. C:\\CC content;
set TUTOR_COURSE_ROOTS to change it, several folders separated by ';'). A folder counts as a course when its name
contains "Course" or "puzzles" and it holds PGN files, either directly or in "Module ..." subfolders.

Each PGN game is one position:
  * with PuzzleFEN / PuzzleMove tags (the course format): the question is PuzzleFEN, the solution PuzzleMove, and the
    game's first move is the opponent's move that led there (so the tutor can ask "what changed?")
  * otherwise: the question is the start position (FEN tag), the solution the first move of the main line
The comments are the coach's own explanation; Lesson / Theme / Phase tags are kept.
"""
from __future__ import annotations

import io
import os
import re
from functools import lru_cache

import chess
import chess.pgn

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOTS = [p for p in os.environ.get("TUTOR_COURSE_ROOTS", HERE).split(";") if p]
# big game collections, not courses (TUTOR_COURSE_EXCLUDE: folder names separated by ';')
EXCLUDE = {re.sub(r"[^a-z0-9]+", "-", n.lower()).strip("-") for n in os.environ.get(
    "TUTOR_COURSE_EXCLUDE", "CC endgame course;K and P - Stockfish only-move puzzles").split(";") if n}


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def _num(name: str) -> tuple:
    m = re.search(r"(\d+)", name)
    return (int(m.group(1)) if m else 10_000, name)


def _kind(path: str) -> str:
    """'positions' (puzzles: PuzzleFEN tags or short lines from a set-up position) or 'games' (complete games)."""
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            head = fh.read(20000)
    except OSError:
        return "positions"
    if "[PuzzleFEN " in head or "[PuzzleMove " in head:
        return "positions"
    game = chess.pgn.read_game(io.StringIO(head))
    if game is None:
        return "positions"
    plies = len(list(game.mainline_moves()))
    return "games" if plies >= 30 and "FEN" not in game.headers else "positions"


def _pgns(folder: str) -> list[str]:
    try:
        return sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(".pgn"))
    except OSError:
        return []


@lru_cache(maxsize=1)
def library() -> list[dict]:
    """All courses with their modules (cached; restart the server after adding a course)."""
    out = []
    for root in ROOTS:
        try:
            names = sorted(os.listdir(root))
        except OSError:
            continue
        for name in names:
            path = os.path.join(root, name)
            if not os.path.isdir(path) or not re.search(r"course|puzzles", name, re.I) or _slug(name) in EXCLUDE:
                continue
            modules = []
            subs = sorted((d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))
                           and d.lower().startswith("module")), key=_num)
            for d in subs:
                files = _pgns(os.path.join(path, d))
                # positions: the module's "all positions" file (otherwise every puzzle PGN in the folder);
                # complete games (e.g. "model games.pgn") become a module of their own, walked through as games
                allf = [f for f in files if "all positions" in os.path.basename(f).lower()]
                games = [f for f in files if f not in allf and _kind(f) == "games"]
                pos = allf or [f for f in files if f not in games]
                if pos:
                    modules.append({"id": _slug(d), "name": d, "files": pos, "kind": "positions"})
                if games:
                    modules.append({"id": _slug(d) + "-games", "name": d + " · complete games", "files": games, "kind": "games"})
            if not modules:                                          # a flat set: one module per PGN file
                for f in _pgns(path):
                    base = os.path.splitext(os.path.basename(f))[0]
                    if "all " in base.lower() and len(_pgns(path)) > 1:
                        continue
                    modules.append({"id": _slug(base), "name": base, "files": [f], "kind": _kind(f)})
            if modules:
                out.append({"id": _slug(name), "name": name, "path": path, "modules": modules})
    return out


def _course(cid: str) -> dict:
    c = next((c for c in library() if c["id"] == cid), None)
    if not c:
        raise ValueError(f"unknown course: {cid}")
    return c


def _module(cid: str, mid: str) -> tuple[dict, dict]:
    c = _course(cid)
    m = next((m for m in c["modules"] if m["id"] == mid), None)
    if not m:
        raise ValueError(f"unknown module: {mid}")
    return c, m


@lru_cache(maxsize=256)
def _games(cid: str, mid: str) -> tuple:
    """The PGN text of every game in a module (cached)."""
    _, m = _module(cid, mid)
    texts = []
    for f in m["files"]:
        with open(f, encoding="utf-8", errors="replace") as fh:
            cur = []
            for line in fh:
                if line.startswith("[Event ") and cur:
                    texts.append("".join(cur))
                    cur = []
                cur.append(line)
            if cur:
                texts.append("".join(cur))
    return tuple(t for t in texts if t.strip())


def courses() -> list[dict]:
    """The course list for a picker: courses, their modules and how many positions each has."""
    return [{"id": c["id"], "name": c["name"],
             "modules": [{"id": m["id"], "name": m["name"], "kind": m.get("kind", "positions"),
                          "positions": len(_games(c["id"], m["id"]))}
                         for m in c["modules"]]}
            for c in library()]


def _comment_text(game: chess.pgn.Game) -> str:
    parts = [game.comment] if game.comment else []
    for node in game.mainline():
        if node.comment:
            parts.append(node.comment)
    parts = [p for p in parts if p and "lead-in" not in p.lower()]     # an instruction to the solver, not a note
    text = " ".join(p.strip() for p in parts if p and p.strip())
    return re.sub(r"\[%[^\]]*\]", "", text).strip()


def _lead_in(game: chess.pgn.Game) -> bool:
    """A puzzle PGN that starts one half-move early: the first move is the opponent's lead-in, said so in the
    comment before it ("Play the lead-in move, then solve") or in a PuzzleLeadIn tag."""
    if game.headers.get("PuzzleLeadIn", "").lower() in ("1", "yes", "true"):
        return True
    first = game.variations[0] if game.variations else None
    text = " ".join(c for c in (game.comment, first.starting_comment if first else "") if c)
    return "lead-in" in text.lower()


def _clean(c: str | None) -> str | None:
    c = re.sub(r"\[%[^\]]*\]", "", c or "").strip()
    return c or None


def _walk(node) -> list[dict]:
    """A line from `node` (its own move first) down that branch's main continuation, with the author's comments."""
    out, cur = [], node
    while cur is not None:
        out.append({"san": cur.san(), "uci": cur.move.uci(), "comment": _clean(cur.comment)})
        cur = cur.variations[0] if cur.variations else None
    return out


def pgn_lines(game: chess.pgn.Game, fen: str) -> dict | None:
    """The author's own lines around the question position `fen`: the main line from the solution on, the side lines
    for other moves at the question (the student's wrong tries, with the author's refutation), and the side lines for
    the opponent's other replies to the solution (the defences the author analysed). None if the PGN has no moves
    from the question position."""
    target = chess.Board(fen)
    node = None
    for n in [game, *game.mainline()]:
        b = n.board()
        if b.board_fen() == target.board_fen() and b.turn == target.turn:
            node = n
            break
    if node is None or not node.variations:
        return None
    sol = node.variations[0]
    main = _walk(sol)
    # the critical moments the author marked ("Critical moment 2 ...") on the solver's own moves; the first move
    # always counts. A calculation puzzle asks for each of them in turn.
    moments = [0] + [i for i, x in enumerate(main) if i > 0 and i % 2 == 0
                     and re.match(r"\s*critical moment\s*\d", x.get("comment") or "", re.I)]
    return {"main": main, "moments": moments,
            "tries": {v.move.uci(): _walk(v) for v in node.variations[1:]},
            "replies": [_walk(v) for v in sol.variations]}


def position(cid: str, mid: str, index: int) -> dict:
    """One course position, ready for the tutor: question FEN, the move that led there, the solution, the coach's
    note, lesson and theme. The solution stays on the server (it is part of the session, never sent up front)."""
    c, m = _module(cid, mid)
    games = _games(cid, mid)
    if not 0 <= index < len(games):
        raise ValueError(f"position {index} does not exist (the module has {len(games)})")
    game = chess.pgn.read_game(io.StringIO(games[index]))
    if game is None:
        raise ValueError("could not read this position")
    h = game.headers
    complete = (not h.get("PuzzleFEN") and game.board().board_fen() == chess.STARTING_BOARD_FEN
                and len(list(game.mainline_moves())) > 20)      # a complete game kept among the positions
    if m.get("kind") == "games" or complete:           # a complete game: the tutor walks through it
        return {"kind": "game", "course": cid, "course_name": c["name"], "module": mid, "module_name": m["name"],
                "index": index, "total": len(games), "pgn": games[index],
                "white": h.get("White"), "black": h.get("Black"), "lesson": h.get("Lesson") or h.get("Event")}
    board = game.board()
    moves = list(game.mainline_moves())
    prev_fen = last_move = None
    if h.get("PuzzleFEN"):
        fen = h["PuzzleFEN"]
        if moves:                                               # the opponent's move that led to the puzzle
            prev_fen, last_move = board.fen(), moves[0].uci()
            after = board.copy()
            after.push(moves[0])
            if after.board_fen() != chess.Board(fen).board_fen():
                prev_fen = last_move = None
        q = chess.Board(fen)
        sol = h.get("PuzzleMove") or h.get("Solution")
        # without a tag: the move after the lead-in, or the first move when the PGN starts at the question
        nth = 1 if prev_fen else 0
        try:
            sol_uci = q.parse_san(sol).uci() if sol else (moves[nth].uci() if len(moves) > nth else None)
        except ValueError:
            sol_uci = None
    elif moves and len(moves) >= 2 and _lead_in(game):
        # the puzzle format: the opponent's lead-in move first, then the solution (the student plays after it)
        prev_fen, last_move = board.fen(), moves[0].uci()
        board.push(moves[0])
        fen, sol_uci = board.fen(), moves[1].uci()
    else:
        fen = board.fen()
        sol_uci = moves[0].uci() if moves else None
    lesson = h.get("Lesson") or (h.get("Black") if h.get("White") == "Study" else None)
    return {"kind": "position", "course": cid, "course_name": c["name"], "module": mid, "module_name": m["name"], "index": index,
            "total": len(games), "fen": fen, "prev_fen": prev_fen, "last_move": last_move,
            "solution_uci": sol_uci, "comment": _comment_text(game) or None,
            "lesson": re.sub(r"^\d+\.\s*", "", lesson) if lesson else None,
            "theme": h.get("Theme"), "phase": h.get("Phase"), "ref": h.get("CourseId"),
            "lines": pgn_lines(game, fen)}
