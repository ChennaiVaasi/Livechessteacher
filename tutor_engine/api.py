"""The tutor engine's HTTP API, version 1 (mounted at /v1 by app.py; any CircleChess app can call it).

Rules every endpoint keeps:
  * the server holds the answers; a client receives a solution only after the student found it or asked for it
  * student-facing text never contains engine numbers or engine terms
  * ratings are FIDE ratings unless the server is configured otherwise (RATING_POOL)
"""
from __future__ import annotations

import chess
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from . import API_VERSION, courses as C, sessions as S, students as ST

router = APIRouter(prefix="/v1", tags=["tutor engine v1"])


def _call(fn, *a, **k):
    try:
        return fn(*a, **k)
    except ValueError as e:
        raise HTTPException(400, str(e))


# ---------------------------------------------------------------------------- engine
@router.get("/tutor/info")
def info():
    from teacher_engine.core import rt
    st = rt().status()
    return {"engine": "CircleChess tutor engine", "api_version": API_VERSION,
            "human_model": st["human_model"], "evaluator": st["evaluator"], "tablebase": st["tablebase"]}


# ---------------------------------------------------------------------------- sessions
class StartIn(BaseModel):
    fen: str
    rating: int = 1400
    base: int = 600
    prev_fen: str | None = None
    last_move: str | None = None
    student: str | None = Field(None, description="any stable id from the calling app; enables progress")


class SessionIn(BaseModel):
    session: str


class MoveIn(SessionIn):
    move: str
    seconds: float | None = None


class TourIn(SessionIn):
    step: int = 0
    reveal: bool = False


@router.post("/tutor/sessions")
def start(body: StartIn):
    """Practise any position: questions, nudge times; answers stay on the server."""
    return _call(S.start, body.fen, body.rating, body.base, body.prev_fen, body.last_move, body.student)


@router.post("/tutor/nudge")
def nudge(body: SessionIn):
    return _call(S.nudge, body.session)


@router.post("/tutor/move")
def move(body: MoveIn):
    return _call(S.move, body.session, body.move, body.seconds)


@router.post("/tutor/why-not")
def why_not(body: MoveIn):
    return _call(S.why_not, body.session, body.move)


@router.post("/tutor/solution")
def solution(body: SessionIn):
    return _call(S.solution, body.session)


@router.post("/tutor/defences")
def defences(body: SessionIn):
    """After solving: the opponent's best defences against the solution, each played until its point is clear."""
    return _call(S.defences, body.session)


@router.post("/tutor/heat")
def heat(body: SessionIn):
    return _call(S.heat, body.session)


@router.post("/tutor/tour")
def tour(body: TourIn):
    return _call(S.tour, body.session, body.step, body.reveal)


# ---------------------------------------------------------------------------- game walkthrough
class WalkIn(BaseModel):
    pgn: str
    rating: int = 1400
    side: str = Field("both", pattern="^(white|black|both)$")
    max_moments: int = 6


class WalkRevealIn(BaseModel):
    walk: str
    index: int


@router.post("/tutor/walks")
def walk(body: WalkIn):
    return _call(S.walk_game, body.pgn, body.rating, body.side, min(body.max_moments, 10))


@router.post("/tutor/walks/reveal")
def walk_reveal(body: WalkRevealIn):
    return _call(S.walk_reveal, body.walk, body.index)


# ---------------------------------------------------------------------------- courses
@router.get("/courses")
def course_list():
    """Every course and module found in the course folders, with the number of positions."""
    return {"courses": C.courses()}


class CourseStartIn(BaseModel):
    course: str
    module: str
    index: int | None = Field(None, description="omit to continue with the student's next unsolved position")
    rating: int = 1400
    student: str | None = None


@router.post("/courses/sessions")
def course_start(body: CourseStartIn):
    """Practise a course position (the next unsolved one for this student when index is omitted)."""
    idx = body.index
    if idx is None:
        total = next((m["positions"] for c in C.courses() if c["id"] == body.course
                      for m in c["modules"] if m["id"] == body.module), 0)
        idx = (ST.next_position(body.student, body.course, body.module, total) if body.student else 0)
        if idx is None:
            return {"finished": True, "message": "Every position in this module is solved. Well done!"}
    pos = _call(C.position, body.course, body.module, idx)
    course = {k: pos[k] for k in ("course", "module", "index", "total", "lesson") if k in pos}
    if pos["kind"] == "game":                           # a complete game: walk through it, stopping at key moments
        walk = _call(S.walk_game, pos["pgn"], body.rating, "both", 6)
        return {"kind": "game", "walk": walk, "course": course}
    return {"kind": "position", **_call(S.start, pos["fen"], body.rating, 600, pos["prev_fen"], pos["last_move"],
                                         body.student, pos)}


@router.get("/courses/{course}/{module}/{index}/pgn")
def course_pgn(course: str, module: str, index: int):
    """One course position as a truncated puzzle PGN: one half-move before the solving position (the opponent's
    lead-in move first), then the solution and the rest of the source. For the teacher panel."""
    from . import course_export as X
    pgn, check = _call(X.position_pgn, course, module, index)
    return {"pgn": pgn, "check": check}


# ---------------------------------------------------------------------------- students
@router.get("/students/{student}/progress")
def student_progress(student: str, course: str | None = None):
    return ST.progress(student, course)


# ---------------------------------------------------------------------------- board helpers
class LinesIn(BaseModel):
    fen: str
    lines: list[list[str]]


@router.post("/board/lines")
def lines(body: LinesIn):
    """Moves written in a message -> playable lines (by the side to move, or by the opponent as a threat)."""
    try:
        start_board = chess.Board(body.fen)
    except ValueError:
        raise HTTPException(400, "invalid FEN")
    out = []
    for sans in body.lines[:40]:
        best = None
        for side in ("us", "them"):
            b0 = start_board.copy(stack=False)
            if side == "them":
                if start_board.is_check():
                    continue
                b0.push(chess.Move.null())
            b, steps = b0.copy(stack=False), []
            for san in sans[:12]:
                try:
                    m = b.parse_san(san)
                except ValueError:
                    break
                steps.append({"san": b.san(m), "uci": m.uci(), "fen_before": b.fen()})
                b.push(m)
                steps[-1]["fen"] = b.fen()
            if steps and (best is None or len(steps) > len(best["steps"])):
                best = {"side": side, "start": b0.fen(), "steps": steps}
            if best and len(best["steps"]) == len(sans):
                break
        out.append(best)
    return {"lines": out}
