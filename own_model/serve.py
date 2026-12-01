"""Serve the trained human-move model with the same HTTP contract as maia_service.py.

    & $HOME\\.maia3-venv\\Scripts\\python -m own_model.serve --checkpoint data\\own_model\\checkpoints\\best.pt

POST /policy  {"fen", "moves": [uci…] (game so far, optional), "elo_self", "elo_oppo",
               optional seconds: "clock", "clock_oppo", "base", "inc", "opp_spent"}
           -> {"policy": {uci: p}, "wdl": {...}, "think_time_s": predicted seconds, "model": name}
POST /find    {"fen", "move": uci, "ratings": [...], "base", "inc"}
           -> per rating: think time when the move is played, probability of finding it with
              5 s … 10 min available, and with a full clock ("if he can")
GET  /health  -> {"ok": true, "model": name, "params": n, "rating_pool_input": bool, "default_pool"}
Every POST also accepts "pool": "fide" | "lichess" | "unknown": which scale the ratings are on (models trained
with --pool; default --default-pool fide).
POST /mistake {"fen", "elo", "elo_oppo", "base", "inc", "clock" (optional), "moves" (optional), "depth"}
           -> p_inaccuracy / p_mistake / p_blunder (cumulative), likely mistaken moves, best move (needs Stockfish)
GET  /game    -> game review page: paste a Lichess game / broadcast / study link (live too)
POST /review  {"url", "game_index" (broadcast round), "models": [...] (optional), "pool"} -> per move: probability and
              rank each model gave the move played, think time; summaries (top-1 match, avg probability, log-loss)
GET  /        -> board page: load a FEN, see this model's and Maia-3's suggested moves side by side
POST /compare {"fen", "elo", "elo_oppo", "base", "inc", "clock", "top", "maia": false} -> this model's top moves,
              and Maia-3's too unless "maia" is false (used by GET /)
Chess Lab uses it with HUMAN_BASE=own (default URL http://127.0.0.1:8767).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import chess  # noqa: E402
import torch  # noqa: E402

from own_model.encoding import HISTORY, POOLS, encode, legal_indices, move_index  # noqa: E402
from own_model.model import HumanMoveNet, n_params  # noqa: E402

STATE: dict = {}
LOCK = threading.Lock()


def load(path: str, device: str):
    ck = torch.load(path, map_location=device)
    cfg = ck["config"]
    model = HumanMoveNet(cfg["channels"], cfg["blocks"], cfg["cond"], pool=cfg.get("pool", False)).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck.get("name", os.path.basename(path)), ck.get("eval")


@torch.no_grad()
def policy(fen: str | None, moves: list[str], elo_self: int, elo_oppo: int, clock: float | None,
           clock_oppo: float | None = None, base: float | None = None, inc: float | None = None,
           opp_spent: float | None = None, pool: str | int | None = None):
    """pool: rating scale of elo_self / elo_oppo, "lichess" | "fide" | "unknown" (default: the request's "pool",
    else the server's --default-pool). Ignored by models trained without the pool input (v2)."""
    model, dev = STATE["model"], STATE["device"]
    if pool is None:
        pool = STATE.get("req_pool") or STATE.get("default_pool", "unknown")
    pool_id = pool if isinstance(pool, int) else POOLS.get(str(pool).lower(), POOLS["unknown"])
    board = chess.Board(fen) if fen else chess.Board()
    hist: list[chess.Board] = []
    if moves:   # use the real history only if it leads to the requested position
        try:
            b = chess.Board()
            seq = [b.copy(stack=False)]
            for u in moves:
                b.push_uci(u)
                seq.append(b.copy(stack=False))
            if not fen or b.epd() == board.epd():
                board, hist = b, seq[:-1][-(HISTORY - 1):]
        except ValueError:
            pass
    if board.is_game_over():
        return {"policy": {}, "wdl": None}
    boards, meta = encode(board, hist, elo_self, elo_oppo, clock, clock_oppo=clock_oppo, base=base, inc=inc,
                          opp_spent=opp_spent, pool=pool_id)
    bo = torch.tensor([boards], dtype=torch.int8, device=dev)
    me = torch.tensor([meta], dtype=torch.int16, device=dev)
    logits, value, think = model(bo, me)
    logits = logits[0].float()
    legal = list(board.legal_moves)
    idx = torch.tensor([move_index(m, board.turn) for m in legal], device=dev)
    p = torch.softmax(logits[idx], 0).tolist()
    v = torch.softmax(value[0].float(), 0).tolist()
    secs = torch.expm1(think[0].float()[idx]).clamp(min=0).tolist()
    return {"policy": {m.uci(): float(x) for m, x in zip(legal, p)},
            "think_time_by_move_s": {m.uci(): round(float(t), 1) for m, t in zip(legal, secs)},
            "expected_think_time_s": round(float(sum(a * b for a, b in zip(p, secs))), 1),
            "wdl": {"loss": v[0], "draw": v[1], "win": v[2], "perspective": "side to move",
                    "note": "predicted human-game result, not an engine evaluation"}}


# Median share of (base + inc * move) left on the mover's clock, by move number, measured on 3.6M Lichess
# positions (2026-10; blitz 3+0/3+2/5+0 and rapid 10+0/10+5/15+10 rows averaged separately).
_CLOCK_SHARE_MOVES = [1, 5, 10, 20, 30, 40, 50, 60, 80]
_CLOCK_SHARE_FAST = [1.0, 0.97, 0.91, 0.66, 0.40, 0.24, 0.14, 0.10, 0.06]     # base < 600 s
_CLOCK_SHARE_SLOW = [1.0, 0.97, 0.91, 0.72, 0.54, 0.41, 0.33, 0.26, 0.18]     # base >= 600 s
# p_find curve: remaining clock as a multiple of the typical clock at this move ("short of time" … "plenty").
# Measured spread around the median at move 40 (10+0): p5 0.16x, p25 0.61x, p75 1.3x, p95 1.63x. Clocks outside
# that range are rare in training, so the model's answers there are unreliable: the curve stays inside it.
CLOCK_FACTORS = [0.15, 0.3, 0.6, 1.0, 1.3, 1.6]


def typical_clock(base: float, inc: float, fen: str | None) -> float:
    """Seconds a player typically has left at this move number (measured, see _CLOCK_SHARE_*). The model
    learned that a full clock means 'opening, play fast', and a clock that never occurs at this move number
    (e.g. 10:00 left at move 41) is outside its training data, so callers should not send the base time."""
    import numpy as np
    move_no = chess.Board(fen).fullmove_number if fen else 1
    share = np.interp(move_no, _CLOCK_SHARE_MOVES, _CLOCK_SHARE_FAST if base < 600 else _CLOCK_SHARE_SLOW)
    return float(max(3.0, (base + (inc or 0) * move_no) * share))


def find(fen: str, move: str, ratings: list[int], base: int = 600, inc: int = 0, moves: list[str] | None = None):
    """For each rating: seconds a player of that rating spends when they do play `move`, and the
    probability they choose it depending on how much time they have left. The curve varies the remaining
    clock around what is typical at this move number (0.1x … 2x, never more than is possible), because the
    model only knows clocks that occur in real games; 'seconds_available' = remaining clock in that row.
    'If he can' = the probability with the typical clock for this move number."""
    out = []
    typ = typical_clock(base, inc, fen)
    move_no = chess.Board(fen).fullmove_number
    most = float(base + (inc or 0) * move_no)            # cannot have more than base + increments so far
    clocks = sorted({round(min(most, max(3.0, typ * f))) for f in CLOCK_FACTORS})
    for r in ratings:
        curve = []
        for t in clocks:
            res = policy(fen, moves or [], r, r, float(t), clock_oppo=float(typ), base=float(base), inc=float(inc))
            curve.append({"seconds_available": t, "clock_left_s": t, "p_find": round(res["policy"].get(move, 0.0), 4)})
        clk = typ                                    # not the whole base time: see typical_clock
        full = policy(fen, moves or [], r, r, clk, clock_oppo=clk, base=float(base), inc=float(inc))
        if move not in full["policy"]:
            raise ValueError(f"{move} is not legal here")
        p = full["policy"][move]
        out.append({"rating": r, "p_find_with_full_clock": round(p, 4),
                    "think_time_when_found_s": full["think_time_by_move_s"][move],
                    "expected_think_time_any_move_s": full["expected_think_time_s"],
                    "find_curve": curve,
                    "verdict": ("usually finds it" if p >= 0.5 else "sometimes finds it" if p >= 0.15
                                else "rarely finds it" if p >= 0.03 else "almost never finds it")})
    ev = STATE.get("eval") or {}
    learned = any(b.get("think_mae_s") is not None for b in ev.get("bands", []))
    return {"fen": fen, "move": move, "time_control": f"{base}+{inc}", "by_rating": out,
            "think_times_learned": learned,
            "note": "Think times are learned only from games with %clk timestamps."
                    + ("" if learned else " This model saw none, so its think times are meaningless.")}


def _top(board: chess.Board, pol: dict, n: int, think: dict | None = None) -> list[dict]:
    rows = []
    for u, p in sorted(pol.items(), key=lambda kv: -kv[1])[:n]:
        m = chess.Move.from_uci(u)
        rows.append({"uci": u, "san": board.san(m), "p": round(float(p), 4),
                     "think_s": (think or {}).get(u)})
    return rows


def compare(req: dict) -> dict:
    """Own model and Maia-3 on the same position, for the board page (GET /)."""
    fen = req.get("fen") or chess.STARTING_FEN
    board = chess.Board(fen)               # raises on a bad FEN
    if req.get("after"):                   # play this move first (board page: click a move)
        mv = chess.Move.from_uci(req["after"])
        if mv not in board.legal_moves:
            raise ValueError(f"{req['after']} is not legal here")
        board.push(mv)
        fen = board.fen()
    elo, opp = int(req.get("elo", 1500)), int(req.get("elo_oppo", req.get("elo", 1500)))
    base, inc = float(req.get("base", 600)), float(req.get("inc", 0))
    clock = float(req["clock"]) if req.get("clock") else typical_clock(base, inc, fen)
    n = int(req.get("top", 8))
    with LOCK:
        own = policy(fen, [], elo, opp, clock, clock_oppo=clock, base=base, inc=inc)
    out = {"fen": board.fen(), "turn": "white" if board.turn else "black", "clock_used_s": round(clock),
           "game_over": board.is_game_over(), "result": board.result() if board.is_game_over() else None,
           "legal": {m.uci(): board.san(m) for m in board.legal_moves},
           "own": {"model": STATE["name"], "moves": _top(board, own["policy"], n, own.get("think_time_by_move_s")),
                   "wdl": own["wdl"], "expected_think_s": own.get("expected_think_time_s")}}
    if not req.get("maia", True):          # own model only
        return out
    try:
        r = urllib.request.Request(STATE["maia_url"], json.dumps({"fen": fen, "moves": [], "elo_self": elo,
                                                                   "elo_oppo": opp}).encode(),
                                   {"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=30) as resp:
            mres = json.loads(resp.read())
        out["maia"] = {"model": "Maia-3", "moves": _top(board, mres.get("policy") or {}, n), "wdl": mres.get("wdl")}
    except Exception as e:  # noqa: BLE001
        out["maia"] = {"model": "Maia-3", "error": f"Maia not reachable at {STATE['maia_url']}: {e}"}
    return out


def mistake(req: dict) -> dict:
    """P(inaccuracy / mistake / blunder) on this move: the model's policy x Stockfish on every legal move."""
    from own_model import mistakes
    fen = req.get("fen") or chess.STARTING_FEN
    board = chess.Board(fen)
    if board.is_game_over():
        raise ValueError("the game is over in this position")
    elo, opp = int(req.get("elo", 1500)), int(req.get("elo_oppo", req.get("elo", 1500)))
    base, inc = float(req.get("base", 600)), float(req.get("inc", 0))
    clock = float(req["clock"]) if req.get("clock") else typical_clock(base, inc, fen)
    depth = max(6, min(18, int(req.get("depth", mistakes.DEFAULT_DEPTH))))
    with LOCK:
        pol = policy(fen, req.get("moves") or [], elo, opp, clock, clock_oppo=clock, base=base, inc=inc)
        if "analyzer" not in STATE:
            STATE["analyzer"] = mistakes.Analyzer(threads=1, hash_mb=64)
    evals = STATE["analyzer"].all_moves(board, depth)
    out = mistakes.risk(board, pol["policy"], evals, top=int(req.get("top", 5)), elo=elo, clock=clock, base=base)
    out.update(fen=board.fen(), rating=elo, opponent=opp, time_control=f"{int(base)}+{int(inc)}",
               clock_used_s=round(clock), stockfish_depth=depth, model=STATE["name"],
               calibration="see data/own_model_v2/mistake_calibration.md")
    return out


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"ok": True, "model": STATE["name"], "params": STATE["params"], "eval": STATE["eval"],
                             "rating_pool_input": STATE.get("has_pool", False),
                             "default_pool": STATE.get("default_pool")})
        elif self.path.split("?")[0] in ("/", "/board", "/game"):
            page = "game.html" if self.path.startswith("/game") else "board.html"
            body = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), page), "rb").read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        # every endpoint accepts "pool": "lichess" | "fide" | "unknown" (rating scale of the ratings sent);
        # the server handles one request at a time, so a per-request value in STATE is safe here
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        except Exception as e:  # noqa: BLE001
            self._send(400, {"error": f"bad JSON: {e}"})
            return
        STATE["req_pool"] = req.get("pool")
        try:
            self._dispatch(req)
        finally:
            STATE["req_pool"] = None

    def _dispatch(self, req):
        if self.path == "/review":
            try:
                from own_model import game_review
                models = {STATE["label"]: STATE["model"], **{k: v for k, v in STATE.get("extra", {}).items()}}
                want = req.get("models")
                if want:
                    models = {k: v for k, v in models.items() if k in want}
                maia = STATE["maia_url"] if (not want or "maia" in want) else None
                self._send(200, game_review.review(req["url"], models, maia, req.get("pool"), req.get("game_index"),
                                                  srv=sys.modules[__name__]))
            except Exception as e:  # noqa: BLE001
                self._send(400, {"error": str(e)})
            return
        if self.path == "/mistake":
            try:
                self._send(200, mistake(req))
            except Exception as e:  # noqa: BLE001
                self._send(400, {"error": str(e)})
            return
        if self.path == "/compare":
            try:
                self._send(200, compare(req))
            except Exception as e:  # noqa: BLE001
                self._send(400, {"error": str(e)})
            return
        if self.path == "/find":
            try:
                with LOCK:
                    res = find(req["fen"], req["move"], req.get("ratings") or [800, 1200, 1600, 2000, 2400],
                               int(req.get("base", 600)), int(req.get("inc", 0)), req.get("moves"))
                res["model"] = STATE["name"]
                self._send(200, res)
            except Exception as e:  # noqa: BLE001
                self._send(400, {"error": str(e)})
            return
        if self.path != "/policy":
            self._send(404, {"error": "not found"})
            return
        try:
            with LOCK:
                res = policy(req.get("fen"), req.get("moves") or [], int(req.get("elo_self", 1500)),
                             int(req.get("elo_oppo", req.get("elo_self", 1500))), req.get("clock"),
                             req.get("clock_oppo"), req.get("base"), req.get("inc"), req.get("opp_spent"))
            res["model"] = STATE["name"]
            self._send(200, res)
        except Exception as e:  # noqa: BLE001
            self._send(400, {"error": str(e)})

    def log_message(self, *a):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=os.path.join(ROOT, "data", "own_model", "checkpoints", "best.pt"))
    ap.add_argument("--port", type=int, default=8767)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--maia-url", default="http://127.0.0.1:8766/policy", help="for the side-by-side board at GET /")
    ap.add_argument("--default-pool", choices=["fide", "lichess", "unknown"], default="fide",
                    help="rating scale assumed when a request does not say (models with the pool input only)")
    ap.add_argument("--extra", action="append", default=[],
                    help="label=path: another checkpoint, used only by the game review (GET /game) for comparison")
    args = ap.parse_args()
    model, name, ev = load(args.checkpoint, args.device)
    extra = {}
    for spec in args.extra:
        label, path = spec.split("=", 1)
        extra[label] = load(path, args.device)[0]
    STATE.update(model=model, device=torch.device(args.device), name=name, params=n_params(model), eval=ev,
                 maia_url=args.maia_url, default_pool=args.default_pool,
                 has_pool=bool(model.config.get("pool")), label=name, extra=extra)
    print(f"{name}: {n_params(model) / 1e6:.1f}M params on {args.device}, http://127.0.0.1:{args.port}/policy", flush=True)
    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
