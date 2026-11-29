"""Maia-3 policy service (separate process — Maia-3 is AGPL-3.0).

Exposes the full move-probability distribution from Maia-3's *policy head* over all legal
moves, which the UCI front end does not print. The Teacher Engine reaches it through
MAIA3_URL (see teacher_engine/human.py: Maia3Predictor).

Run (in its own virtualenv):
    .venv-maia/Scripts/python maia_service.py --model maia3-23m --port 8766
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from collections import deque
from http.server import BaseHTTPRequestHandler, HTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "vendor", "maia3"))

import chess  # noqa: E402
import torch  # noqa: E402
from maia3.uci import Maia3UCIEngine, parse_args  # noqa: E402

# private helpers used by Maia3UCIEngine
from maia3 import uci as _uci  # noqa: E402

ENGINES: dict[str, Maia3UCIEngine] = {}
LOCK = threading.Lock()


def get_engine(model: str, device: str) -> Maia3UCIEngine:
    if model not in ENGINES:
        argv = ["--model", model, "--device", device, "--use-uci-history", "--temperature", "1.0"]
        if device == "cpu":
            argv.append("--no-use-amp")
        eng = Maia3UCIEngine(parse_args(argv))
        eng.ensure_model_loaded()
        ENGINES[model] = eng
    return ENGINES[model]


@torch.no_grad()
def policy(eng: Maia3UCIEngine, fen: str | None, moves: list[str], elo_self: int, elo_oppo: int) -> dict:
    board = chess.Board(fen) if fen else chess.Board()
    # If moves are given they are the game history leading to `fen`; rebuild history from them
    # when a start position is implied, otherwise use the FEN alone (history padded).
    history = deque(maxlen=eng.cfg.history)
    replay_ok = False
    if moves:
        try:
            replay = chess.Board()
            hist = deque([_uci.tokenize_board(replay)], maxlen=eng.cfg.history)
            for mv in moves:
                replay.push_uci(mv)
                hist.append(_uci.tokenize_board(replay))
            # use the real history only when it actually leads to the requested position
            if not fen or replay.epd() == board.epd():
                board, history, replay_ok = replay, hist, True
        except ValueError:
            pass
    if not replay_ok:
        history.append(_uci.tokenize_board(board))
    eng.board, eng.history = board, history
    eng.self_elo, eng.oppo_elo = int(elo_self), int(elo_oppo)
    if board.is_game_over():
        return {"policy": {}, "wdl": None}
    legal_mask = _uci.get_legal_moves_mask(board, eng.all_moves_dict)
    tokens = eng._tokens_from_history(eng.history).unsqueeze(0).to(eng.cfg.device)
    se = torch.tensor([eng.self_elo], dtype=torch.long, device=eng.cfg.device)
    oe = torch.tensor([eng.oppo_elo], dtype=torch.long, device=eng.cfg.device)
    logits_move, logits_value, _ = eng.model(tokens, se, oe)
    logits = logits_move[0].float().masked_fill(~legal_mask.to(eng.cfg.device), float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    out = {}
    for idx in torch.nonzero(legal_mask.to(eng.cfg.device)).flatten().tolist():
        m = eng._move_from_index(idx)
        if m is not None:
            out[m.uci()] = float(probs[idx])
    win, draw, loss = _uci.wdl_from_value_logits(logits_value[0])
    return {"policy": out, "wdl": {"win": win, "draw": draw, "loss": loss, "perspective": "side to move",
                                   "note": "Maia value head: human-game outcome prediction, not an engine evaluation"}}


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
            self._send(200, {"ok": True, "models_loaded": list(ENGINES)})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/policy":
            self._send(404, {"error": "not found"})
            return
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            model = {"5M": "maia3-5m", "23M": "maia3-23m", "79M": "maia3-79m"}.get(req.get("model"), ARGS.model)
            with LOCK:
                eng = get_engine(model, ARGS.device)
                res = policy(eng, req.get("fen"), req.get("moves") or [], req.get("elo_self", 1500),
                             req.get("elo_oppo", req.get("elo_self", 1500)))
            res["model"] = model
            self._send(200, res)
        except Exception as e:  # noqa: BLE001
            self._send(400, {"error": str(e)})

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="maia3-23m")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ARGS = ap.parse_args()
    get_engine(ARGS.model, ARGS.device)
    print(f"Maia-3 policy service: {ARGS.model} on {ARGS.device}, http://127.0.0.1:{ARGS.port}/policy", flush=True)
    HTTPServer(("127.0.0.1", ARGS.port), Handler).serve_forever()
