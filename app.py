"""CircleChess Teacher Engine — API service + Chess Lab UI.

Run:  .venv/Scripts/python -m uvicorn app:app --port 8000
"""
from __future__ import annotations

import os

import chess
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from teacher_engine import features as F
from teacher_engine import store
from teacher_engine.compose import compose, simplify, validate_position
from teacher_engine.core import analyse, board_from, concept_from_objective, move_evals, rt
from teacher_engine.teach import (compare_moves, compare_positions, detect, explain, lesson, simulate,
                                  storyboard)

app = FastAPI(title="CircleChess Teacher Engine", version="1.0-mvp")


@app.middleware("http")
async def no_stale_front_end(request: Request, call_next):
    """The test bench changes often: make the browser revalidate the page and its scripts every time."""
    resp = await call_next(request)
    if request.url.path in ("/", "/tutor") or request.url.path.startswith("/static"):
        resp.headers["Cache-Control"] = "no-cache"
    return resp
STATIC = os.path.join(os.path.dirname(__file__), "static")


@app.exception_handler(ValueError)
async def _value_error(_: Request, exc: ValueError):
    return JSONResponse(status_code=400, content={"error": str(exc)})


class PositionIn(BaseModel):
    fen: str | None = None
    moves: list[str] | None = None


class PredictIn(PositionIn):
    rating: int = 1500
    opponent_rating: int | None = None
    bands: list[int] | None = None


class CompareIn(BaseModel):
    fen: str | None = None
    moves: list[str] | None = None          # move vs move
    fens: list[str] | None = None           # position vs position
    rating: int = 1600
    concept: str | None = None


class ComposeIn(BaseModel):
    objective: str | None = None
    seed_fen: str | None = None
    target_rating: int = 1600
    mode: str = "minimal_contrast"
    concept: str | None = None
    style: str | None = None                # sketch | practical
    weights: dict | None = None
    constraints: dict = Field(default_factory=dict)
    output: dict = Field(default_factory=dict)
    seed: int = 7


class SimulateIn(BaseModel):
    fen: str
    mode: str = "maia_vs_stockfish"
    plies: int = 8
    branches: int = 3
    rating: int = 1500
    forced_plan: list[str] | None = None


class DetectIn(BaseModel):
    pgn: str
    rating: int = 1500
    perspective: str = "both"
    max_moments: int = 6
    ingest: bool = False


class ExplainIn(BaseModel):
    fen: str
    move: str | None = None
    alternative: str | None = None
    rating: int = 1600


class LessonIn(BaseModel):
    objective: str | None = None
    fen: str | None = None
    rating: int = 1600
    concept: str | None = None


class ValidateIn(BaseModel):
    fen: str
    source_type: str = "artificial_composition"
    line: list[str] | None = None


class RetrieveIn(BaseModel):
    fen: str
    k: int = 5


class IngestIn(BaseModel):
    pgn: str
    every: int = 2
    concept_tags: list[str] | None = None


class FeedbackIn(BaseModel):
    item_type: str                      # lesson | composition | explanation | moment
    decision: str                       # approve | reject | correct
    fen: str | None = None
    payload: dict | None = None
    note: str | None = None
    reviewer: str | None = None


class StoryboardIn(BaseModel):
    fen: str
    moves: list[str]


class MoveIn(BaseModel):
    fen: str
    move: str | None = None        # uci or san
    from_sq: str | None = None
    to_sq: str | None = None


@app.post("/move")
def play_move(body: MoveIn):
    """Helper for the Chess Lab board: apply one move, return the new FEN (or 400 if illegal)."""
    b = chess.Board(body.fen)
    if body.move:
        try:
            m = chess.Move.from_uci(body.move)
            if m not in b.legal_moves:
                raise ValueError
        except ValueError:
            m = b.parse_san(body.move)
    else:
        cands = [m for m in b.legal_moves if chess.square_name(m.from_square) == body.from_sq
                 and chess.square_name(m.to_square) == body.to_sq]
        if not cands:
            raise HTTPException(400, "illegal move")
        m = next((c for c in cands if c.promotion in (None, chess.QUEEN)), cands[0])
    san = b.san(m)
    b.push(m)
    return {"fen": b.fen(), "san": san, "uci": m.uci(), "valid": b.is_valid(), "game_over": b.is_game_over()}


@app.post("/legal")
def legal(body: PositionIn):
    b = board_from(body.fen, body.moves)
    return {"valid": b.is_valid(), "moves": [m.uci() for m in b.legal_moves],
            "status": [n for n in dir(chess) if n.startswith("STATUS_") and b.status() & getattr(chess, n)]}


@app.get("/status")
def status():
    return {**rt().status(), "database": store.stats()}


@app.post("/predict")
def predict(body: PredictIn):
    b = board_from(body.fen, body.moves)
    return analyse(b, body.rating, body.opponent_rating, body.bands)


@app.post("/evaluate")
def evaluate(body: PositionIn):
    b = board_from(body.fen, body.moves)
    evs = move_evals(b)
    return {"fen": b.fen(), "moves": evs, "source": rt().evaluator.name,
            "is_strong": rt().evaluator.is_strong, "tablebase": rt().tablebase.probe(b)}


@app.post("/features")
def features(body: PositionIn):
    from teacher_engine import elements as E
    b = board_from(body.fen, body.moves)
    f = F.extract(b)
    f["elements"] = E.profile(b, f)
    return f


@app.post("/delta")
def delta(body: CompareIn):
    if not body.fens or len(body.fens) != 2:
        raise HTTPException(400, "provide exactly two fens")
    return F.delta(F.extract(chess.Board(body.fens[0])), F.extract(chess.Board(body.fens[1])))


@app.post("/compare")
def compare(body: CompareIn):
    if body.fens:
        return compare_positions(body.fens, body.rating, body.concept)
    if body.fen and body.moves:
        return compare_moves(body.fen, body.moves, body.rating)
    raise HTTPException(400, "provide fens (position vs position) or fen + moves (move vs move)")


@app.post("/compose")
def compose_ep(body: ComposeIn):
    c = body.constraints
    return compose(body.objective, body.seed_fen, body.target_rating, body.mode, c,
                   body.output.get("position_count", 5), body.style, body.weights, body.seed, body.concept)


@app.post("/simplify")
def simplify_ep(body: LessonIn):
    if not body.fen:
        raise HTTPException(400, "fen required")
    return simplify(body.fen, body.concept or (concept_from_objective(body.objective) if body.objective else None))


@app.post("/simulate")
def simulate_ep(body: SimulateIn):
    return simulate(body.fen, body.mode, min(body.plies, 20), min(body.branches, 5), body.rating, body.forced_plan)


@app.post("/retrieve")
def retrieve(body: RetrieveIn):
    return store.retrieve(body.fen, body.k)


@app.post("/ingest")
def ingest(body: IngestIn):
    return store.ingest_pgn(body.pgn, body.every, body.concept_tags)


@app.post("/detect")
def detect_ep(body: DetectIn):
    res = detect(body.pgn, body.rating, body.perspective, body.max_moments)
    if body.ingest:
        res["ingest"] = store.ingest_pgn(body.pgn)
    return res


@app.post("/explain")
def explain_ep(body: ExplainIn):
    return explain(body.fen, body.move, body.alternative, body.rating)


@app.post("/lesson")
def lesson_ep(body: LessonIn):
    return lesson(body.objective, body.fen, body.rating, body.concept)


@app.post("/storyboard")
def storyboard_ep(body: StoryboardIn):
    return {"frames": storyboard(body.fen, body.moves)}


@app.post("/validate")
def validate(body: ValidateIn):
    b = chess.Board(body.fen)
    res = validate_position(b, body.source_type)
    if body.line:
        bb, legal = b.copy(), True
        for mv in body.line:
            try:
                bb.push_san(mv)
            except ValueError:
                legal = False
                break
        res["checks"]["line_legal"] = legal
        res["valid"] = res["valid"] and legal
    return res


@app.post("/feedback")
def feedback(body: FeedbackIn):
    return store.record_feedback(body.model_dump())


@app.get("/feedback")
def feedback_list(limit: int = 50):
    return store.list_feedback(limit)


# ---------------------------------------------------------------- strategic goals
class GoalsIn(BaseModel):
    fen: str
    sides: list[str] | None = None
    top_n: int = 4
    weights: dict | None = None
    rating: int = 1600


class GoalComposeIn(BaseModel):
    fen: str
    goal_id: str
    side: str | None = None


class TacticComposeIn(BaseModel):
    fen: str
    mode: str = "trap_removal"        # trap_removal | trap_creation | motif_isolation
    move: str | None = None
    rating: int = 1600
    count: int = 3


class PracticalIn(BaseModel):
    fens: list[str]
    rating: int = 1600


@app.get("/goals/ontology")
def goals_ontology():
    from teacher_engine.goals import CATEGORIES, ONTOLOGY
    return {"categories": CATEGORIES, "goals": [g.info() for g in ONTOLOGY]}


@app.post("/goals")
def goals_ep(body: GoalsIn):
    from teacher_engine.goals import detect_goals
    return detect_goals(body.fen, body.sides, body.top_n, weights=body.weights)


@app.post("/goals/compose")
def goals_compose(body: GoalComposeIn):
    from teacher_engine.goals import compose_goal
    return compose_goal(body.fen, body.goal_id, body.side)


@app.post("/goals/exercise")
def goals_exercise(body: GoalsIn):
    from teacher_engine.goals import goal_exercise
    return goal_exercise(body.fen, body.sides[0] if body.sides else None, body.rating)


@app.post("/goals/track")
def goals_track(body: DetectIn):
    from teacher_engine.goals import track_game
    return track_game(body.pgn)


# ---------------------------------------------------------------- tactics / practical / orchestrator
@app.post("/tactics")
def tactics_ep(body: GoalsIn):
    from teacher_engine.tactics import landscape
    return landscape(body.fen, body.rating)


@app.post("/tactics/obstacles")
def tactics_obstacles(body: GoalsIn):
    from teacher_engine.tactics import goal_obstacles
    return goal_obstacles(body.fen, body.sides[0] if body.sides else None)


@app.post("/tactics/compose")
def tactics_compose(body: TacticComposeIn):
    from teacher_engine.tactics import compose_tactic
    return compose_tactic(body.fen, body.mode, body.move, body.rating, body.count)


@app.post("/practical")
def practical_ep(body: PracticalIn):
    from teacher_engine.practical import compare_practical
    return compare_practical(body.fens, body.rating)


@app.post("/position")
def position_ep(body: GoalsIn):
    """The full position-intelligence report: goals, tactics, practical value and what to teach."""
    from teacher_engine.orchestrator import position_report
    return position_report(body.fen, body.rating)


# ============================================================================ board: PGN games and the saved list
class PgnIn(BaseModel):
    pgn: str


@app.post("/pgn/parse")
def pgn_parse(body: PgnIn):
    """First game of a PGN: its headers and every position, for stepping through the game on the board."""
    import io
    import chess.pgn
    game = chess.pgn.read_game(io.StringIO(body.pgn))
    if game is None or (not game.errors and not list(game.mainline_moves()) and "FEN" not in game.headers):
        raise HTTPException(400, "no game found in the PGN")
    if game.errors:
        raise HTTPException(400, f"could not read the PGN: {game.errors[0]}")
    board = game.board()
    moves = []
    for node in game.mainline():
        san = board.san(node.move)
        board.push(node.move)
        moves.append({"san": san, "uci": node.move.uci(), "fen": board.fen()})
    h = game.headers
    label = " – ".join(x for x in (h.get("White"), h.get("Black")) if x and x != "?") or "Game"
    if h.get("Result") and h["Result"] != "*":
        label += f" {h['Result']}"
    return {"label": label, "headers": dict(h), "start_fen": game.board().fen(), "moves": moves}


class SavedIn(BaseModel):
    kind: str = Field(pattern="^(fen|pgn)$")
    text: str
    label: str = ""


@app.get("/saved")
def saved_list():
    from teacher_engine import db
    return db.q("SELECT id, kind, text, label, created FROM saved ORDER BY created DESC LIMIT 200")


@app.post("/saved")
def saved_add(body: SavedIn):
    """Keep a pasted FEN or PGN (the same text is stored once; saving it again moves it to the top)."""
    import time
    from teacher_engine import db
    text = body.text.strip()
    db.run("INSERT INTO saved (kind, text, label, created) VALUES (?, ?, ?, ?) "
           "ON CONFLICT(text) DO UPDATE SET created = excluded.created, label = excluded.label",
           (body.kind, text, body.label.strip() or text[:40], time.time()))
    return db.one("SELECT id, kind, text, label, created FROM saved WHERE text = ?", (text,))


@app.delete("/saved/{saved_id}")
def saved_delete(saved_id: int):
    from teacher_engine import db
    db.run("DELETE FROM saved WHERE id = ?", (saved_id,))
    return {"deleted": saved_id}


# ============================================================================ Live teacher API (for other apps)
class LivePos(BaseModel):
    fen: str
    rating: int = 1400
    base: int = 600                      # time control base in seconds (used by the think-time model)
    prev_fen: str | None = None          # optional: the position before the opponent's last move ...
    last_move: str | None = None         # ... and that move (UCI), for the "What changed?" question


class LiveHint(LivePos):
    level: int = 1


class LiveRespond(LivePos):
    move: str                            # UCI or SAN
    seconds: float | None = None         # how long the student took
    hints_used: int = 0


class LiveClass(LivePos):
    answers: list[str]                   # one move per student, UCI or SAN


class LivePrepare(BaseModel):
    fens: list[str]
    rating: int = 1400


class LiveContrast(BaseModel):
    fen: str
    move: str
    rating: int = 1400


class LiveLine(BaseModel):
    fen: str
    rating: int = 1400
    move: str | None = None


@app.post("/live/consequence", tags=["live teacher"])
def live_consequence(body: LiveLine):
    """A wrong move: the opponent's answer, played until its point is clear, and the consequence in words."""
    from tutor_engine import sessions
    if not body.move:
        raise HTTPException(400, "move is required")
    try:
        return sessions.consequence(body.fen, body.rating, body.move)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/live/defences", tags=["live teacher"])
def live_defences(body: LiveLine):
    """The opponent's best defences after a move (default: the best move), each played until its point is clear,
    plus the reply most players choose. The teacher's view: no answer lock."""
    from tutor_engine import sessions
    try:
        return sessions.defences_after(body.fen, body.rating, body.move)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/live/heat", tags=["live teacher"])
def live_heat(body: LiveLine):
    """'Show me where to look': a heat map over the area where the action is (a region, not the move)."""
    from tutor_engine import sessions
    return sessions.heat_map(body.fen)


@app.post("/live/contrast", tags=["live teacher"])
def live_contrast(body: LiveContrast):
    """The same position with one of the opponent's units placed differently, so that `move` changes value
    (e.g. dxc5 is fine here, but not with Black's knight on d7, which recaptures)."""
    from teacher_engine.idea_compose import compose_ideas
    try:
        r = compose_ideas(body.fen, body.rating, only_move=body.move)
    except ValueError as e:
        raise HTTPException(400, str(e))
    idea = r["ideas"][0] if r["ideas"] else {"contrasts": [], "abstain_reason": "no idea found"}
    return {**idea, "human_model": r["human_model"]}


class ComposeIdeasIn(BaseModel):
    fen: str
    rating: int = 1400
    max_ideas: int = 4
    per_idea: int = 2


@app.post("/compose/ideas", tags=["compose"])
def compose_by_ideas(body: ComposeIdeasIn):
    """Compose by ideas: the ideas in the position (engine's best move + what players at the rating want to play),
    each shown where it works and where it fails, one natural move different. Verified by the engine, ranked by
    the human model (pairs players cannot tell apart by feel come first)."""
    from teacher_engine.idea_compose import compose_ideas
    try:
        return compose_ideas(body.fen, body.rating, min(body.max_ideas, 6), min(body.per_idea, 3))
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/live/human", tags=["live teacher"])
def live_human(body: LivePos):
    """How players of different strength play this position (CircleChess human model): the likely moves at three
    ratings, each judged in words, think times, and the chance of a mistake at the student's rating."""
    from teacher_engine import live
    try:
        return live.human_panel(body.fen, body.rating, body.base)
    except ValueError as e:
        raise HTTPException(400, str(e))


class LiveCalc(BaseModel):
    fen: str
    moves: list[str]
    rating: int = 1400


@app.post("/live/calculate", tags=["live teacher"])
def live_calculate(body: LiveCalc):
    """Position A -> B: check a calculated line move by move, and judge the position it ends in."""
    from teacher_engine import live
    try:
        return live.calculate(body.fen, body.moves, body.rating)
    except ValueError as e:
        raise HTTPException(400, str(e))


# ============================================================================ the tutor engine (API v1) and its page
from tutor_engine.api import router as tutor_router  # noqa: E402

app.include_router(tutor_router)


@app.get("/tutor")
def tutor_page():
    return FileResponse(os.path.join(STATIC, "tutor.html"))


@app.on_event("startup")
def _start_jobs():
    from teacher_engine import db, live  # noqa: F401  (live registers its job handler)
    db.start_worker()


@app.post("/live/panel", tags=["live teacher"])
def live_panel(body: LivePos):
    """Teacher panel, fast part (~1 s): likely moves at the rating, tempting mistake, wait guidance, hint ladder,
    five-element profile. The evaluation is marked teacher_only."""
    from teacher_engine import live
    return live.panel_fast(body.fen, body.rating, body.base)


@app.post("/live/panel/full", tags=["live teacher"])
def live_panel_full(body: LivePos):
    """Teacher panel, full part: what to teach at this level, goals, practical value (cached after the first call)."""
    from teacher_engine import live
    return live.panel_full(body.fen, body.rating, body.prev_fen, body.last_move)


@app.post("/live/hint", tags=["live teacher"])
def live_hint(body: LiveHint):
    """One hint level for the student: 1 goal, 2 element, 3 area, 4 the move."""
    from teacher_engine import live
    return live.hint(body.fen, body.rating, body.level)


@app.post("/live/respond", tags=["live teacher"])
def live_respond(body: LiveRespond):
    """The student played a move: verdict, what to say to the student, notes for the teacher, refutation."""
    from teacher_engine import live
    return live.respond(body.fen, body.rating, body.move, body.seconds, body.hints_used)


@app.post("/live/class", tags=["live teacher"])
def live_class(body: LiveClass):
    """A class's answers against the predicted human spread at this rating."""
    from teacher_engine import live
    return live.class_answers(body.fen, body.rating, body.answers)


@app.post("/live/prepare", tags=["live teacher"])
def live_prepare(body: LivePrepare):
    """Before class: compute and cache panels and hints for the lesson's positions (background)."""
    from teacher_engine import live
    return live.prepare(body.fens, body.rating)


@app.post("/live/prepare/status", tags=["live teacher"])
def live_prepare_status(body: LivePrepare):
    from teacher_engine import live
    return live.prepare_status(body.fens, body.rating)


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC, "index.html"))


app.mount("/static", StaticFiles(directory=STATIC), name="static")
