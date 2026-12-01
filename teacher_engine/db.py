"""Coach and live-teacher storage: SQLite now, same tables as the planned PostgreSQL schema.

Also the analysis cache (results per position and rating) and the background job queue.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import traceback

DATA = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
PATH = os.environ.get("COACH_DB", os.path.join(DATA, "coach.db"))
_local = threading.local()

SCHEMA = """
CREATE TABLE IF NOT EXISTS students (
  id INTEGER PRIMARY KEY, name TEXT NOT NULL, rating INTEGER NOT NULL DEFAULT 1200,
  rating_scale TEXT DEFAULT 'club', aliases TEXT DEFAULT '', notes TEXT DEFAULT '', created REAL);
CREATE TABLE IF NOT EXISTS games (
  id INTEGER PRIMARY KEY, student_id INTEGER NOT NULL, pgn TEXT NOT NULL, white TEXT, black TEXT,
  result TEXT, date TEXT, event TEXT, student_color TEXT, status TEXT DEFAULT 'queued', error TEXT,
  moves INTEGER, imported REAL, reviewed REAL);
CREATE TABLE IF NOT EXISTS errors (
  id INTEGER PRIMARY KEY, game_id INTEGER, student_id INTEGER, ply INTEGER, move_number INTEGER, fen TEXT,
  played TEXT, best TEXT, loss REAL, element TEXT, reason TEXT, created REAL);
CREATE TABLE IF NOT EXISTS moments (
  id INTEGER PRIMARY KEY, game_id INTEGER, student_id INTEGER, ply INTEGER, move_number INTEGER, fen TEXT,
  played TEXT, played_uci TEXT, best TEXT, best_uci TEXT, best_eval TEXT, loss REAL, p_find REAL,
  detectors TEXT, element TEXT, statements TEXT, created REAL);
CREATE TABLE IF NOT EXISTS exercises (
  id INTEGER PRIMARY KEY, student_id INTEGER, source TEXT, moment_id INTEGER, fen TEXT, solution_uci TEXT,
  solution_san TEXT, acceptable TEXT, element TEXT, prompt TEXT, hints TEXT, p_find REAL,
  interval_days REAL DEFAULT 0, due REAL, status TEXT DEFAULT 'active', approved INTEGER DEFAULT 1, created REAL);
CREATE TABLE IF NOT EXISTS attempts (
  id INTEGER PRIMARY KEY, exercise_id INTEGER, student_id INTEGER, move_uci TEXT, move_san TEXT,
  correct INTEGER, acceptable INTEGER, hints_used INTEGER, seconds REAL, p_find REAL, created REAL);
CREATE TABLE IF NOT EXISTS lessons (
  id INTEGER PRIMARY KEY, title TEXT, objective TEXT, rating INTEGER, created REAL);
CREATE TABLE IF NOT EXISTS lesson_positions (
  id INTEGER PRIMARY KEY, lesson_id INTEGER, fen TEXT, note TEXT, source TEXT, status TEXT DEFAULT 'proposed',
  ord INTEGER, prepared INTEGER DEFAULT 0, created REAL);
CREATE TABLE IF NOT EXISTS sessions (
  id INTEGER PRIMARY KEY, lesson_id INTEGER, code TEXT UNIQUE, status TEXT DEFAULT 'open', created REAL);
CREATE TABLE IF NOT EXISTS answers (
  id INTEGER PRIMARY KEY, session_id INTEGER, position_id INTEGER, student TEXT, move_uci TEXT, move_san TEXT,
  hints_seen INTEGER, seconds REAL, created REAL);
CREATE TABLE IF NOT EXISTS jobs (
  id INTEGER PRIMARY KEY, kind TEXT, payload TEXT, status TEXT DEFAULT 'queued', error TEXT,
  created REAL, started REAL, finished REAL);
CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT, created REAL);
CREATE TABLE IF NOT EXISTS saved (id INTEGER PRIMARY KEY, kind TEXT, text TEXT UNIQUE, label TEXT, created REAL);
"""


def conn() -> sqlite3.Connection:
    c = getattr(_local, "c", None)
    if c is None:
        os.makedirs(os.path.dirname(PATH), exist_ok=True)
        c = sqlite3.connect(PATH, timeout=30, check_same_thread=False)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL")
        c.executescript(SCHEMA)
        _local.c = c
    return c


def q(sql: str, args: tuple = ()) -> list[dict]:
    return [dict(r) for r in conn().execute(sql, args).fetchall()]


def one(sql: str, args: tuple = ()) -> dict | None:
    r = conn().execute(sql, args).fetchone()
    return dict(r) if r else None


def run(sql: str, args: tuple = ()) -> int:
    c = conn()
    cur = c.execute(sql, args)
    c.commit()
    return cur.lastrowid


def insert(table: str, row: dict) -> int:
    row = {k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in row.items()}
    cols = ", ".join(row)
    return run(f"INSERT INTO {table} ({cols}) VALUES ({', '.join('?' * len(row))})", tuple(row.values()))


def update(table: str, id_: int, **fields):
    fields = {k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in fields.items()}
    sets = ", ".join(f"{k} = ?" for k in fields)
    run(f"UPDATE {table} SET {sets} WHERE id = ?", (*fields.values(), id_))


def loads(row: dict | None, *keys) -> dict | None:
    if row:
        for k in keys:
            if row.get(k):
                try:
                    row[k] = json.loads(row[k])
                except (TypeError, ValueError):
                    pass
    return row


# ----------------------------------------------------------------------------- analysis cache
def cached(kind: str, fen: str, rating: int, fn):
    """Results per position and rating: computed once, then instant (the live panel relies on this)."""
    key = f"{kind}|{fen}|{rating}"
    hit = one("SELECT value FROM cache WHERE key = ?", (key,))
    if hit:
        return json.loads(hit["value"])
    value = fn()
    run("INSERT OR REPLACE INTO cache (key, value, created) VALUES (?, ?, ?)", (key, json.dumps(value), time.time()))
    return value


def is_cached(kind: str, fen: str, rating: int) -> bool:
    return one("SELECT 1 AS x FROM cache WHERE key = ?", (f"{kind}|{fen}|{rating}",)) is not None


# ----------------------------------------------------------------------------- job queue
HANDLERS: dict = {}
_wake = threading.Event()
_started = False


def handler(kind: str):
    def deco(fn):
        HANDLERS[kind] = fn
        return fn
    return deco


def enqueue(kind: str, **payload) -> int:
    jid = insert("jobs", {"kind": kind, "payload": payload, "status": "queued", "created": time.time()})
    _wake.set()
    return jid


def _worker():
    while True:
        job = one("SELECT * FROM jobs WHERE status = 'queued' ORDER BY id LIMIT 1")
        if not job:
            _wake.wait(5)
            _wake.clear()
            continue
        update("jobs", job["id"], status="running", started=time.time())
        try:
            HANDLERS[job["kind"]](**json.loads(job["payload"] or "{}"))
            update("jobs", job["id"], status="done", finished=time.time())
        except Exception as e:  # noqa: BLE001  a failed job is recorded, the queue keeps going
            update("jobs", job["id"], status="error", error=f"{e}\n{traceback.format_exc()[-1500:]}", finished=time.time())


def start_worker():
    """One background worker: game reviews, composed exercises and lesson preparation run here, in order."""
    global _started
    if _started:
        return
    _started = True
    run("UPDATE jobs SET status = 'queued' WHERE status = 'running'")    # resume after a restart
    threading.Thread(target=_worker, name="coach-jobs", daemon=True).start()


def queue_status() -> dict:
    rows = q("SELECT status, COUNT(*) AS n FROM jobs GROUP BY status")
    out = {r["status"]: r["n"] for r in rows}
    cur = one("SELECT kind, payload FROM jobs WHERE status = 'running' LIMIT 1")
    out["running_job"] = cur
    return out
