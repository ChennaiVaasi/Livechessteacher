"""Student progress: one row per finished position, and summaries for the student and for the next exercise."""
from __future__ import annotations

import time

from teacher_engine import db

SCHEMA = """CREATE TABLE IF NOT EXISTS tutor_progress (
  id INTEGER PRIMARY KEY, student TEXT, fen TEXT, result TEXT, attempts INTEGER, hints INTEGER, seconds REAL,
  course TEXT, module TEXT, idx INTEGER, theme TEXT, created REAL)"""


def _ensure():
    db.conn().execute(SCHEMA)


def record(student: str, fen: str, result: str, attempts: int, hints: int, seconds: float | None,
           course: str | None = None, module: str | None = None, index: int | None = None, theme: str | None = None):
    _ensure()
    db.run("INSERT INTO tutor_progress (student, fen, result, attempts, hints, seconds, course, module, idx, theme, created)"
           " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
           (student, fen, result, attempts, hints, seconds, course, module, index, theme, time.time()))


def progress(student: str, course: str | None = None) -> dict:
    """What the student has done: totals, per module, per theme, and the latest results."""
    _ensure()
    where, args = "student = ?", [student]
    if course:
        where += " AND course = ?"
        args.append(course)
    rows = db.q(f"SELECT * FROM tutor_progress WHERE {where} ORDER BY created", tuple(args))
    latest: dict = {}
    for r in rows:                                           # the last result per position counts
        latest[(r["course"], r["module"], r["idx"], r["fen"] if r["course"] is None else None)] = r

    def summary(items):
        n = len(items)
        clean = sum(1 for r in items if r["result"] == "solved")
        helped = sum(1 for r in items if r["result"] == "solved with hints")
        shown = sum(1 for r in items if r["result"] == "shown the answer")
        return {"done": n, "solved": clean, "solved_with_hints": helped, "shown_the_answer": shown,
                "score": round((clean + 0.5 * helped) / n, 3) if n else None}

    by_module: dict = {}
    by_theme: dict = {}
    for r in latest.values():
        if r["module"]:
            by_module.setdefault(f"{r['course']}/{r['module']}", []).append(r)
        if r["theme"]:
            by_theme.setdefault(r["theme"], []).append(r)
    return {"student": student, "total": summary(list(latest.values())),
            "modules": {k: summary(v) for k, v in by_module.items()},
            "themes": {k: summary(v) for k, v in sorted(by_theme.items(), key=lambda kv: summary(kv[1])["score"] or 0)},
            "done": [{"course": r["course"], "module": r["module"], "index": r["idx"], "result": r["result"]}
                     for r in latest.values() if r["course"]]}


def next_position(student: str, course: str, module: str, total: int) -> int | None:
    """The next position to practise in a module: the first one not yet solved without the answer being shown."""
    _ensure()
    rows = db.q("SELECT idx, result FROM tutor_progress WHERE student = ? AND course = ? AND module = ? ORDER BY created",
                (student, course, module))
    last = {}
    for r in rows:
        last[r["idx"]] = r["result"]
    for i in range(total):
        if last.get(i) not in ("solved", "solved with hints"):
            return i
    return None
