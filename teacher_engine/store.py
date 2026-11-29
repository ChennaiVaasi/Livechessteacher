"""Knowledge database (§12). JSON-file store for the MVP; same record shapes as the
planned PostgreSQL/pgvector schema so it can be swapped later."""
from __future__ import annotations

import io
import json
import math
import os
import threading
import time
import uuid

import chess
import chess.pgn

from . import features as F

DATA = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
os.makedirs(DATA, exist_ok=True)
_lock = threading.Lock()


def _path(name):
    return os.path.join(DATA, name)


def _load(name, default):
    try:
        with open(_path(name), encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def _save(name, obj):
    tmp = _path(name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    os.replace(tmp, _path(name))


def ingest_pgn(pgn_text: str, every: int = 2, concept_tags: list[str] | None = None) -> dict:
    """Index positions from one or more PGN games, preserving headers, comments and provenance."""
    games = _load("games.json", [])
    positions = _load("positions.json", [])
    known = {p["epd"] for p in positions}
    stream = io.StringIO(pgn_text)
    added_games = added_pos = 0
    while True:
        game = chess.pgn.read_game(stream)
        if game is None:
            break
        gid = uuid.uuid4().hex[:12]
        games.append({"game_id": gid, "headers": dict(game.headers), "pgn": str(game), "ingested_at": time.time()})
        added_games += 1
        board, prev = game.board(), []
        for i, node in enumerate(game.mainline()):
            board.push(node.move)
            prev.append(board.fen())
            if i % every or board.epd() in known:
                continue
            feat = F.extract(board)
            known.add(board.epd())
            positions.append({
                "position_id": uuid.uuid4().hex[:12], "fen": board.fen(), "epd": board.epd(),
                "source_game_id": gid, "source_type": "historical_game", "move_number": board.fullmove_number,
                "previous_positions": prev[-4:-1], "original_annotations": [node.comment] if node.comment else [],
                "pawn_structure": {c: feat["sides"][c]["pawn_structure"] for c in ("white", "black")},
                "strategic_features": F.scalar_vector(feat), "pawn_signature": F.pawn_signature(board),
                "concept_tags": concept_tags or [], "stockfish_analysis": {}, "maia_predictions": {},
                "validation_status": "verified" if board.is_valid() else "invalid",
                "provenance": {k: game.headers.get(k) for k in ("White", "Black", "Event", "Date", "Site")},
            })
            added_pos += 1
    with _lock:
        _save("games.json", games)
        _save("positions.json", positions)
    return {"games_added": added_games, "positions_added": added_pos, "total_positions": len(positions)}


def _cos(a, b):
    num = sum(x * y for x, y in zip(a, b))
    da = math.sqrt(sum(x * x for x in a))
    db = math.sqrt(sum(y * y for y in b))
    return num / (da * db) if da and db else 0.0


def retrieve(fen: str, k: int = 5, structure_weight: float = 0.7) -> dict:
    board = chess.Board(fen)
    sig = F.pawn_signature(board)
    vec = F.scalar_vector(F.extract(board))
    keys = list(vec)
    positions = _load("positions.json", [])
    scored = []
    for p in positions:
        if p["epd"] == board.epd():
            continue
        s1 = _cos(sig, p["pawn_signature"])
        pv = p["strategic_features"]
        dist = math.sqrt(sum(((vec[x] - pv.get(x, 0)) / (100 if x == "material_balance" else 3)) ** 2 for x in keys))
        s2 = 1 / (1 + dist / 4)
        scored.append((structure_weight * s1 + (1 - structure_weight) * s2, p))
    scored.sort(key=lambda t: -t[0])
    return {"query_fen": fen, "indexed_positions": len(positions),
            "results": [{"similarity": round(s, 4), "fen": p["fen"], "position_id": p["position_id"],
                         "source_type": p["source_type"], "move_number": p["move_number"],
                         "provenance": p.get("provenance"), "annotations": p["original_annotations"],
                         "concept_tags": p["concept_tags"]} for s, p in scored[:k]]}


def record_feedback(item: dict) -> dict:
    item = {**item, "feedback_id": uuid.uuid4().hex[:12], "at": time.time()}
    with _lock, open(_path("feedback.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(item) + "\n")
    return item


def list_feedback(limit: int = 50) -> list[dict]:
    try:
        with open(_path("feedback.jsonl"), encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
    except FileNotFoundError:
        rows = []
    return rows[-limit:][::-1]


def stats() -> dict:
    return {"games": len(_load("games.json", [])), "positions": len(_load("positions.json", [])),
            "feedback": len(list_feedback(10_000))}
