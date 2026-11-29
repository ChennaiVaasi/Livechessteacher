"""Serve the trained human-move model with the same HTTP contract as maia_service.py.

    & $HOME\\.maia3-venv\\Scripts\\python -m own_model.serve --checkpoint data\\own_model\\checkpoints\\best.pt

POST /policy  {"fen", "moves": [uci…] (game so far, optional), "elo_self", "elo_oppo",
               optional seconds: "clock", "clock_oppo", "base", "inc", "opp_spent"}
           -> {"policy": {uci: p}, "wdl": {...}, "think_time_s": predicted seconds, "model": name}
POST /find    {"fen", "move": uci, "ratings": [...], "base", "inc"}
           -> per rating: think time when the move is played, probability of finding it with
              5 s … 10 min available, and with a full clock ("if he can")
GET  /health  -> {"ok": true, "model": name, "params": n}
Chess Lab uses it with HUMAN_BASE=own (default URL http://127.0.0.1:8767).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import chess  # noqa: E402
import torch  # noqa: E402

from own_model.encoding import HISTORY, encode, legal_indices, move_index  # noqa: E402
from own_model.model import HumanMoveNet, n_params  # noqa: E402

STATE: dict = {}
LOCK = threading.Lock()


def load(path: str, device: str):
    ck = torch.load(path, map_location=device)
    cfg = ck["config"]
    model = HumanMoveNet(cfg["channels"], cfg["blocks"], cfg["cond"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck.get("name", os.path.basename(path)), ck.get("eval")


@torch.no_grad()
def policy(fen: str | None, moves: list[str], elo_self: int, elo_oppo: int, clock: float | None,
           clock_oppo: float | None = None, base: float | None = None, inc: float | None = None,
           opp_spent: float | None = None):
    model, dev = STATE["model"], STATE["device"]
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
                          opp_spent=opp_spent)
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


BUDGETS = [5, 15, 30, 60, 180, 600]


def find(fen: str, move: str, ratings: list[int], base: int = 600, inc: int = 0, moves: list[str] | None = None):
    """For each rating: seconds a player of that rating spends when they do play `move`, and the
    probability they choose it when they can afford 5 s … 10 min on this move (clock = budget, as if
    that much time were left). 'If he can' = the probability with a generous budget."""
    out = []
    for r in ratings:
        curve = []
        for t in BUDGETS:
            res = policy(fen, moves or [], r, r, float(t), clock_oppo=float(t), base=float(max(base, t)), inc=float(inc))
            curve.append({"seconds_available": t, "p_find": round(res["policy"].get(move, 0.0), 4)})
        full = policy(fen, moves or [], r, r, float(base), clock_oppo=float(base), base=float(base), inc=float(inc))
        if move not in full["policy"]:
            raise ValueError(f"{move} is not legal here")
        p = full["policy"][move]
        out.append({"rating": r, "p_find_with_full_clock": round(p, 4),
                    "think_time_when_found_s": full["think_time_by_move_s"][move],
                    "expected_think_time_any_move_s": full["expected_think_time_s"],
                    "find_curve": curve,
                    "verdict": ("usually finds it" if p >= 0.5 else "sometimes finds it" if p >= 0.15
                                else "rarely finds it" if p >= 0.03 else "almost never finds it")})
    return {"fen": fen, "move": move, "time_control": f"{base}+{inc}", "by_rating": out,
            "note": "Think times are learned only from games with %clk timestamps."}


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
            self._send(200, {"ok": True, "model": STATE["name"], "params": STATE["params"], "eval": STATE["eval"]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path == "/find":
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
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
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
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
    args = ap.parse_args()
    model, name, ev = load(args.checkpoint, args.device)
    STATE.update(model=model, device=torch.device(args.device), name=name, params=n_params(model), eval=ev)
    print(f"{name}: {n_params(model) / 1e6:.1f}M params on {args.device}, http://127.0.0.1:{args.port}/policy", flush=True)
    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
