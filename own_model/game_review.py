"""Game review: fetch a Lichess game (also live), broadcast or study chapter and score, move by move, how well
each model predicted the move actually played (probability, rank, top choice), plus predicted vs real think time.

Used by serve.py: POST /review {"url"} and the page GET /game.
Supported links:
  https://lichess.org/<gameId>[/white|/black]          -> /game/export/<id> (ongoing games: moves so far)
  https://lichess.org/broadcast/<tour>/<round>/<roundId>/<gameId>   -> /api/study/<roundId>/<gameId>.pgn
  https://lichess.org/study/<studyId>/<chapterId>      -> /api/study/<studyId>/<chapterId>.pgn
Only the game / study id is sent to lichess.org; nothing about the user.
"""
from __future__ import annotations

import io
import math
import re
import threading
import time
import urllib.request

import chess
import chess.pgn

from own_model import serve
from own_model.prepare_data import _time_control, otb_clocks

HEADERS = {"User-Agent": "circlechess-own-model/1.0", "Accept": "application/x-chess-pgn"}
_CACHE: dict = {}          # (key, ply, model) -> row cell; finished plies are never recomputed (live polling)
_CACHE_LOCK = threading.Lock()
OPENING_PLIES = 6          # the own models were trained from ply 6 on (prepare_data --min-ply): totals skip these


def pgn_source(url: str) -> tuple[str, str, str]:
    """(pgn_url, pool, key) for a Lichess link."""
    u = url.strip()
    m = re.search(r"lichess\.org/broadcast/[^/\s]+/[^/\s]+/([A-Za-z0-9]{8})/([A-Za-z0-9]{8})", u)
    if not m:
        m = re.search(r"lichess\.org/study/([A-Za-z0-9]{8})/([A-Za-z0-9]{8})", u)
    if m:
        return (f"https://lichess.org/api/study/{m.group(1)}/{m.group(2)}.pgn?clocks=true&comments=true",
                "fide", f"study:{m.group(1)}/{m.group(2)}")
    m = re.search(r"lichess\.org/broadcast/[^/\s]+/[^/\s]+/([A-Za-z0-9]{8})/?(?:[?#].*)?$", u)
    if m:                                    # a whole round: all boards in one PGN, the page lets you pick one
        return f"https://lichess.org/api/broadcast/round/{m.group(1)}.pgn", "fide", f"round:{m.group(1)}"
    m = re.search(r"lichess\.org/([A-Za-z0-9]{8})(?:[A-Za-z0-9]{4})?(?:[/?#].*)?$", u)
    if m:
        return (f"https://lichess.org/game/export/{m.group(1)}?clocks=true&evals=false&opening=false",
                "lichess", f"game:{m.group(1)}")
    raise ValueError("not a Lichess game, broadcast or study link")


def fetch_pgn(pgn_url: str) -> str:
    req = urllib.request.Request(pgn_url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=20) as r:
        return r.read().decode("utf-8", errors="replace")


def _elo(h, key, default=1500):
    try:
        v = int(h.get(key, ""))
        return v if 100 <= v <= 3500 else default
    except ValueError:
        return default


def _cell(pol: dict, played: str | None, board: chess.Board, think: dict | None = None) -> dict:
    if not pol:
        return {"p": None}
    ranked = sorted(pol, key=lambda u: -pol[u])
    top = ranked[0]
    tops = [{"uci": u, "san": board.san(chess.Move.from_uci(u)), "p": round(float(pol[u]), 4),
             "think_s": (think or {}).get(u)} for u in ranked[:3]]
    if played is None:                       # the move still to be played: predictions only
        return {"tops": tops, "p": None, "pending": True, "top": tops[0]["san"], "top_uci": top, "top_p": tops[0]["p"]}
    return {"tops": tops,
            "p": round(float(pol.get(played, 0.0)), 4),
            "rank": ranked.index(played) + 1 if played in pol else None,
            "top": board.san(chess.Move.from_uci(top)), "top_uci": top, "top_p": round(float(pol[top]), 4),
            "think_s": (think or {}).get(played)}


def _maia(url: str, fen: str, moves: list[str], me: int, op: int) -> dict:
    import json
    req = urllib.request.Request(url, json.dumps({"fen": fen, "moves": moves, "elo_self": me, "elo_oppo": op}).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read()).get("policy") or {}


def round_games(text: str) -> list[dict]:
    out, stream = [], io.StringIO(text)
    while True:
        g = chess.pgn.read_headers(stream)
        if g is None:
            break
        out.append({"index": len(out), "white": g.get("White", "?"), "black": g.get("Black", "?"),
                    "white_elo": g.get("WhiteElo", ""), "black_elo": g.get("BlackElo", ""),
                    "result": g.get("Result", "*"), "url": g.get("ChapterURL") or g.get("GameURL") or ""})
    return out


def review(url: str, models: dict, maia_url: str | None, pool_override: str | None = None,
           game_index: int | None = None, srv=None) -> dict:
    """models: {label: torch model}. Returns per-move rows and per-model summaries; for a broadcast round link
    without game_index, returns {"choose": [games of the round]}. srv = the running serve module (when serve.py
    runs as __main__, `own_model.serve` imported here would be a second, empty copy)."""
    serve_mod = srv or serve
    pgn_url, pool, key = pgn_source(url)
    if pool_override:
        pool = pool_override
    text = fetch_pgn(pgn_url)
    if key.startswith("round:"):
        games = round_games(text)
        if game_index is None:
            return {"url": url, "choose": games}
        stream = io.StringIO(text)
        for _ in range(int(game_index)):
            chess.pgn.read_game(stream)
        game = chess.pgn.read_game(stream)
        key = f"{key}#{game_index}"
    else:
        game = chess.pgn.read_game(io.StringIO(text))
    if game is None:
        raise ValueError("Lichess returned no game for that link")
    h = game.headers
    we, be = _elo(h, "WhiteElo"), _elo(h, "BlackElo")
    base, inc = _time_control(h.get("TimeControl", "-"))
    nodes = list(game.mainline())
    after = [n.clock() for n in nodes]
    if pool == "fide":                                   # over-the-board relay clocks: clean them up
        b2, i2, cleaned = otb_clocks(after, base, inc, tc_known=base is not None)
        if cleaned is not None:
            base, inc, after = b2, i2, cleaned
        else:                                            # few readings yet (live, early): keep the raw ones
            after = [a if a is not None and a > 0 else None for a in after]
            early = [a for a in after[:4] if a is not None]
            if base is None and early:
                from own_model.prepare_data import STD_BASES
                base = min(STD_BASES, key=lambda b: abs(b - max(early)))
                inc = inc or 0
            elif base is not None and base < 120:
                base *= 60
    labels = list(models) + (["maia"] if maia_url else [])
    rows, maia_error = [], None
    board, moves = game.board(), []
    for ply, node in enumerate(nodes):
        mv = node.move
        played = mv.uci()
        white = board.turn == chess.WHITE
        me, op = (we, be) if white else (be, we)
        clk = after[ply - 2] if ply >= 2 else (float(base) if base else None)
        clk_opp = after[ply - 1] if ply >= 1 else (float(base) if base else None)
        spent = None
        if clk is not None and after[ply] is not None:
            spent = max(0.0, clk - after[ply] + (inc or 0))
            if pool == "fide" and spent > 3600:
                spent = None
        row = {"ply": ply, "move_no": board.fullmove_number, "color": "white" if white else "black",
               "san": board.san(mv), "uci": played, "fen": board.fen(), "spent_s": spent,
               "forced": board.legal_moves.count() == 1,
               "opening": ply < OPENING_PLIES, "models": {}}
        for label in labels:
            ck = (key, ply, label)
            with _CACHE_LOCK:
                hit = _CACHE.get(ck)
            if hit is not None and hit.get("san") == row["san"] and "tops" in hit["cell"]:
                row["models"][label] = hit["cell"]
                continue
            cell = {"p": None}
            try:
                if label == "maia":
                    if maia_error is None:
                        cell = _cell(_maia(maia_url, board.fen(), list(moves), me, op), played, board)
                else:
                    with serve_mod.LOCK:
                        old = serve_mod.STATE["model"]
                        serve_mod.STATE["model"] = models[label]
                        try:
                            res = serve_mod.policy(board.fen(), list(moves), me, op, clk, clock_oppo=clk_opp,
                                               base=float(base) if base else None, inc=float(inc) if inc is not None else None,
                                               opp_spent=None, pool=pool)
                        finally:
                            serve_mod.STATE["model"] = old
                    cell = _cell(res["policy"], played, board, res.get("think_time_by_move_s"))
            except Exception as e:  # noqa: BLE001
                if label == "maia":
                    maia_error = f"Maia not reachable at {maia_url}: {e}"
                cell = {"p": None, "error": str(e)}
            if cell.get("p") is not None:
                with _CACHE_LOCK:
                    _CACHE[ck] = {"san": row["san"], "cell": cell}
            row["models"][label] = cell
        rows.append(row)
        moves.append(played)
        board.push(mv)
    summary = summarise(rows, labels)
    # the move still to be played (live games): each model's expectation before it happens
    if h.get("Result", "*") == "*" and not board.is_game_over():
        n = len(nodes)
        white = board.turn == chess.WHITE
        me, op = (we, be) if white else (be, we)
        clk = after[n - 2] if n >= 2 else (float(base) if base else None)
        clk_opp = after[n - 1] if n >= 1 else (float(base) if base else None)
        nxt = {"ply": n, "move_no": board.fullmove_number, "color": "white" if white else "black", "san": None,
               "uci": None, "fen": board.fen(), "spent_s": None, "clock_left_s": clk, "forced": False,
               "opening": n < OPENING_PLIES, "pending": True, "models": {}}
        for label in labels:
            try:
                if label == "maia":
                    nxt["models"][label] = _cell(_maia(maia_url, board.fen(), list(moves), me, op), None, board) \
                        if maia_error is None else {"p": None}
                else:
                    with serve_mod.LOCK:
                        old = serve_mod.STATE["model"]
                        serve_mod.STATE["model"] = models[label]
                        try:
                            res = serve_mod.policy(board.fen(), list(moves), me, op, clk, clock_oppo=clk_opp,
                                                   base=float(base) if base else None,
                                                   inc=float(inc) if inc is not None else None, pool=pool)
                        finally:
                            serve_mod.STATE["model"] = old
                    cell = _cell(res["policy"], None, board, res.get("think_time_by_move_s"))
                    cell["expected_think_s"] = res.get("expected_think_time_s")
                    nxt["models"][label] = cell
            except Exception as e:  # noqa: BLE001
                nxt["models"][label] = {"p": None, "error": str(e)}
        rows.append(nxt)
    return {"url": url, "source": pgn_url.split("?")[0], "pool": pool,
            "white": h.get("White", "?"), "black": h.get("Black", "?"), "white_elo": we, "black_elo": be,
            "event": h.get("Event", ""), "result": h.get("Result", "*"), "ongoing": h.get("Result", "*") == "*",
            "time_control": f"{base}+{inc}" if base else "unknown", "models": labels,
            "summary": summary, "rows": rows, "maia_error": maia_error, "fetched_at": time.time()}


def summarise(rows: list[dict], labels: list[str]) -> dict:
    out = {}
    for label in labels:
        for who in ("all", "white", "black"):
            cells = [r["models"][label] for r in rows if not r["forced"] and not r["opening"]
                     and (who == "all" or r["color"] == who)
                     and r["models"].get(label, {}).get("p") is not None]
            if not cells:
                continue
            n = len(cells)
            out.setdefault(label, {})[who] = {
                "moves": n,
                "top1": round(sum(c["rank"] == 1 for c in cells) / n, 3),
                "top3": round(sum((c["rank"] or 99) <= 3 for c in cells) / n, 3),
                "avg_p": round(sum(c["p"] for c in cells) / n, 3),
                "log_loss": round(sum(-math.log(max(c["p"], 1e-6)) for c in cells) / n, 3)}
    # think time: typical ratio predicted / real, for own models on moves with clock data
    for label in labels:
        pairs = [(r["models"][label].get("think_s"), r["spent_s"]) for r in rows
                 if r["spent_s"] is not None and r["models"].get(label, {}).get("think_s") is not None]
        if pairs:
            pred = sorted(p for p, _ in pairs)
            real = sorted(s for _, s in pairs)
            out.setdefault(label, {})["think"] = {
                "moves": len(pairs), "median_pred_s": round(pred[len(pred) // 2], 1),
                "median_real_s": round(real[len(real) // 2], 1),
                "log_error": round(sum(abs(math.log1p(p) - math.log1p(s)) for p, s in pairs) / len(pairs), 3)}
    return out
