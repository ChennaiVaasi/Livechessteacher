"""Compare the trained model with Maia-3 on held-out games (the same hash split prepare_data used,
so none of these games were trained on). Reports log-loss and top-1 per rating band.

    & $HOME\\.maia3-venv\\Scripts\\python -m own_model.compare --checkpoint data\\own_model_cc\\checkpoints\\best.pt `
        --pgn "games1.pgn" --pgn "games2.pgn" --per-band 300 --bands 0,1800,2000,2200,2300,2400,2500,2600,2700,3400

Maia must be running (maia_service.py, default http://127.0.0.1:8766). Maia-3 was trained on Lichess
ratings; pass --maia-offset to shift the ratings sent to it (e.g. FIDE -> Lichess is roughly +100…+300).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import random
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import chess.pgn  # noqa: E402
import torch  # noqa: E402

from own_model import serve  # noqa: E402
from own_model.model import n_params  # noqa: E402
from own_model.prepare_data import _time_control, game_chunks  # noqa: E402


def maia(url, moves, me, op):
    req = urllib.request.Request(url, json.dumps({"moves": moves, "elo_self": me, "elo_oppo": op}).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())["policy"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--pgn", action="append", required=True)
    ap.add_argument("--default-tc", action="append", default=[], help="one per --pgn, '' for none")
    ap.add_argument("--bands", default="0,1800,2000,2200,2300,2400,2500,2600,2700,3400")
    ap.add_argument("--per-band", type=int, default=300)
    ap.add_argument("--per-game", type=int, default=3, help="positions sampled per game (spreads over games)")
    ap.add_argument("--eval-share", type=float, default=0.02)
    ap.add_argument("--min-ply", type=int, default=8)
    ap.add_argument("--maia-url", default="http://127.0.0.1:8766/policy")
    ap.add_argument("--maia-offset", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    bands = [int(x) for x in args.bands.split(",")]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, name, _ = serve.load(args.checkpoint, dev)
    serve.STATE.update(model=model, device=torch.device(dev), name=name, params=n_params(model))
    rng = random.Random(7)
    stats = {b: {"n": 0, "own_ll": 0.0, "own_top": 0, "maia_ll": 0.0, "maia_top": 0} for b in range(len(bands) - 1)}

    def band_of(r):
        for i in range(len(bands) - 1):
            if bands[i] <= r < bands[i + 1]:
                return i
        return None

    for pi, path in enumerate(args.pgn):
        dtc = args.default_tc[pi] if pi < len(args.default_tc) else ""
        for chunk in game_chunks([path]):
            if all(s["n"] >= args.per_band for s in stats.values()):
                break
            for text in chunk:
                g = chess.pgn.read_game(io.StringIO(text))
                if g is None or "FEN" in g.headers:
                    continue
                h = g.headers
                key = h.get("Site", "") + h.get("White", "") + h.get("Date", "") + h.get("UTCTime", "")
                if int(hashlib.sha1(key.encode()).hexdigest(), 16) % 1000 >= args.eval_share * 1000:
                    continue                       # training game: skip
                try:
                    we, be = int(h["WhiteElo"]), int(h["BlackElo"])
                except (KeyError, ValueError):
                    continue
                tc = h.get("TimeControl", "-")
                if tc in ("-", "?", "") and dtc:
                    tc = dtc
                base, inc = _time_control(tc)
                if base is not None and base < 180:
                    continue
                nodes = list(g.mainline())
                plies = [p for p in range(args.min_ply, len(nodes))]
                rng.shuffle(plies)
                taken = 0
                for ply in plies:
                    if taken >= args.per_game:
                        break
                    board = nodes[ply - 1].board() if ply else g.board()
                    if board.legal_moves.count() <= 1:
                        continue
                    me, op = (we, be) if board.turn == chess.WHITE else (be, we)
                    b = band_of(me)
                    if b is None or stats[b]["n"] >= args.per_band:
                        continue
                    moves = [n.move.uci() for n in nodes[:ply]]
                    played = nodes[ply].move.uci()
                    clk = nodes[ply - 2].clock() if ply >= 2 else None
                    own = serve.policy(None, moves, me, op, clk, base=base, inc=inc)["policy"]
                    mp = maia(args.maia_url, moves, me + args.maia_offset, op + args.maia_offset)
                    s = stats[b]
                    s["n"] += 1
                    s["own_ll"] += -math.log(max(own.get(played, 0.0), 1e-6))
                    s["maia_ll"] += -math.log(max(mp.get(played, 0.0), 1e-6))
                    s["own_top"] += max(own, key=own.get) == played
                    s["maia_top"] += max(mp, key=mp.get) == played
                    taken += 1
        print(f"after {os.path.basename(path)}: " + ", ".join(str(s["n"]) for s in stats.values()), flush=True)

    rows, tot = [], {"n": 0, "own_ll": 0.0, "own_top": 0, "maia_ll": 0.0, "maia_top": 0}
    lines = ["| Rating band | Positions | Own log-loss | Maia log-loss | Own top-1 | Maia top-1 |", "|---|---|---|---|---|---|"]
    for b, s in stats.items():
        for k in tot:
            tot[k] += s[k]
        if not s["n"]:
            continue
        n = s["n"]
        rows.append({"band": f"{bands[b]}-{bands[b + 1]}", **s})
        lines.append(f"| {bands[b]}-{bands[b + 1]} | {n} | {s['own_ll'] / n:.3f} | {s['maia_ll'] / n:.3f} | "
                     f"{s['own_top'] / n:.3f} | {s['maia_top'] / n:.3f} |")
    n = max(1, tot["n"])
    lines.append(f"| **all** | {tot['n']} | {tot['own_ll'] / n:.3f} | {tot['maia_ll'] / n:.3f} | "
                 f"{tot['own_top'] / n:.3f} | {tot['maia_top'] / n:.3f} |")
    text = "\n".join(lines)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(f"# {name} vs Maia-3 (held-out games, lower log-loss is better)\n\n{text}\n")


if __name__ == "__main__":
    main()
