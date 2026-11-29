"""Fit the custom probability engine (over Maia-3) for every rating range.

Run it with the Maia virtualenv (it has PyTorch and numpy), while the Maia service is running:

    & $HOME\\.maia3-venv\\Scripts\\python scripts\\fit_predictor.py --pgn path\\to\\games --activate
    & $HOME\\.maia3-venv\\Scripts\\python scripts\\fit_predictor.py --selftest

Model, per rating band b:   score = alpha_b * log p_maia + w_b · features   (softmax over legal moves)
Fitting: maximum likelihood of the moves actually played (conditional logit), a pooled fit over all
ratings first, then one fit per band shrunk towards the pooled weights so thin bands stay sensible.
Evaluation: held-out games (split by game), per band: log-loss, top-1 accuracy, calibration (ECE),
custom vs plain Maia. The model is only activated if it beats Maia overall on held-out games.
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
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import chess  # noqa: E402
import chess.engine  # noqa: E402
import chess.pgn  # noqa: E402

from teacher_engine.move_features import NAMES, position_features  # noqa: E402

DEFAULT_BANDS = [0, 1000, 1200, 1400, 1600, 1800, 2000, 2200, 2400, 3400]


# ----------------------------------------------------------------------------- base model
class Maia:
    def __init__(self, url: str, cache_path: str | None):
        self.url = url.rstrip("/")
        self.cache, self.cache_path = {}, cache_path
        if cache_path and os.path.exists(cache_path):
            with open(cache_path, encoding="utf-8") as fh:
                for line in fh:
                    k, v = json.loads(line)
                    self.cache[k] = v
        self.fh = open(cache_path, "a", encoding="utf-8") if cache_path else None

    def policy(self, fen: str, moves: list[str], elo_self: int, elo_oppo: int) -> dict[str, float]:
        key = hashlib.sha1(f"{fen}|{' '.join(moves[-8:])}|{elo_self}|{elo_oppo}".encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        body = json.dumps({"fen": fen, "moves": moves, "elo_self": elo_self, "elo_oppo": elo_oppo}).encode()
        req = urllib.request.Request(self.url + "/policy", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            pol = json.load(r)["policy"]
        self.cache[key] = pol
        if self.fh:
            self.fh.write(json.dumps([key, pol]) + "\n")
        return pol


def band_of(rating: int, bands: list[int]) -> int:
    for i in range(len(bands) - 1):
        if bands[i] <= rating < bands[i + 1]:
            return i
    return len(bands) - 2


# ----------------------------------------------------------------------------- data extraction
def iter_pgn_files(path: str):
    if os.path.isdir(path):
        for root, _, files in os.walk(path):
            for f in sorted(files):
                if f.lower().endswith(".pgn"):
                    yield os.path.join(root, f)
    else:
        yield path


def extract(args, maia: Maia, engine=None) -> list[dict]:
    """One record per sampled position: the mover's rating, features of every legal move, the move played."""
    bands = args.bands
    per_band = [0] * (len(bands) - 1)
    recs, games = [], 0
    t0 = time.time()
    for path in iter_pgn_files(args.pgn):
        with open(path, encoding="utf-8", errors="replace") as fh:
            while True:
                game = chess.pgn.read_game(fh)
                if game is None:
                    break
                try:
                    we, be = int(game.headers.get("WhiteElo", "")), int(game.headers.get("BlackElo", ""))
                except ValueError:
                    continue   # ratings are required: the model is rating-conditioned
                if game.headers.get("Variant", "Standard") != "Standard" or game.headers.get("FEN"):
                    continue
                games += 1
                gid = hashlib.sha1((path + str(games)).encode()).hexdigest()[:12]
                board = game.board()
                history: list[str] = []
                for ply, node in enumerate(game.mainline()):
                    move = node.move
                    mover_elo, opp_elo = (we, be) if board.turn == chess.WHITE else (be, we)
                    b = band_of(mover_elo, bands)
                    take = ply >= args.min_ply and ply % args.every == 0 and per_band[b] < args.per_band \
                        and board.legal_moves.count() > 1
                    if take:
                        base = maia.policy(board.fen(), history, mover_elo, opp_elo)
                        evals = engine_evals(engine, board, args.nodes) if engine else None
                        ucis, logps, feats = position_features(board, base, evals, node.clock())
                        if move.uci() in ucis:
                            recs.append({"game": gid, "rating": mover_elo, "band": b, "logp": logps,
                                         "feats": feats, "y": ucis.index(move.uci())})
                            per_band[b] += 1
                    history.append(move.uci())
                    board.push(move)
                if games % 50 == 0:
                    print(f"  {games} games, {len(recs)} positions, per band {per_band}, {time.time() - t0:.0f}s",
                          flush=True)
                if all(n >= args.per_band for n in per_band) or (args.max_games and games >= args.max_games):
                    return recs
    return recs


def engine_evals(engine, board: chess.Board, nodes: int) -> dict[str, float]:
    n = board.legal_moves.count()
    info = engine.analyse(board, chess.engine.Limit(nodes=nodes * max(1, n // 4)), multipv=n)
    out = {}
    for pv in info:
        out[pv["pv"][0].uci()] = pv["score"].pov(board.turn).score(mate_score=10000)
    return out


# ----------------------------------------------------------------------------- self-test data
def planted(rating: int) -> tuple[float, list[float]]:
    """Known 'true' adjustments that change with rating, for the self-test."""
    t = min(1.0, max(0.0, (rating - 800) / 1600))          # 0 at 800, 1 at 2400
    w = [0.0] * len(NAMES)
    w[NAMES.index("capture")] = 1.0 - 1.0 * t               # beginners grab material
    w[NAMES.index("check")] = 0.8 - 0.8 * t                 # ... and give checks
    w[NAMES.index("hangs")] = 0.6 - 1.4 * t                 # strong players avoid hanging pieces
    w[NAMES.index("retreat")] = -0.6 + 0.6 * t              # beginners dislike retreating
    return 0.8 + 0.4 * t, w


def selftest_records(maia: Maia, args) -> list[dict]:
    """Self-play where the moves are drawn from the PLANTED model over Maia; the fit should recover it."""
    rng = random.Random(1)
    recs = []
    bands = args.bands
    for b in range(len(bands) - 1):
        lo, hi = bands[b], bands[b + 1]
        centre = (max(lo, 600) + min(hi, 2600)) // 2
        games = 0
        while sum(1 for r in recs if r["band"] == b) < args.per_band:
            games += 1
            board, history = chess.Board(), []
            for ply in range(60):
                if board.is_game_over():
                    break
                rating = centre + rng.randint(-50, 50)
                base = maia.policy(board.fen(), history, rating, rating)
                ucis, logps, feats = position_features(board, base, None, None)
                alpha, w = planted(rating)
                sc = [alpha * lp + sum(a * f for a, f in zip(w, fe)) for lp, fe in zip(logps, feats)]
                z = max(sc)
                ps = [math.exp(s - z) for s in sc]
                y = rng.choices(range(len(ucis)), weights=ps)[0]
                if ply >= args.min_ply and len(ucis) > 1:
                    recs.append({"game": f"s{b}-{games}", "rating": rating, "band": b, "logp": logps, "feats": feats, "y": y})
                mv = chess.Move.from_uci(ucis[y])
                history.append(mv.uci())
                board.push(mv)
        print(f"  band {lo}-{hi}: {sum(1 for r in recs if r['band'] == b)} positions from {games} games", flush=True)
    return recs


# ----------------------------------------------------------------------------- fitting
def tensors(recs):
    import torch
    m = max(len(r["logp"]) for r in recs)
    F = len(NAMES)
    lp = torch.full((len(recs), m), -1e9)
    X = torch.zeros((len(recs), m, F))
    mask = torch.zeros((len(recs), m), dtype=torch.bool)
    y = torch.tensor([r["y"] for r in recs])
    for i, r in enumerate(recs):
        k = len(r["logp"])
        lp[i, :k] = torch.tensor(r["logp"])
        X[i, :k] = torch.tensor(r["feats"])
        mask[i, :k] = True
    return lp, X, mask, y


def nll_fn(alpha, w, data):
    import torch
    lp, X, mask, y = data
    s = alpha * lp.clamp(min=-30) + X @ w
    s = s.masked_fill(~mask, -1e9)
    return -torch.log_softmax(s, dim=1).gather(1, y[:, None]).mean(), torch.softmax(s, dim=1)


def fit(data, l2: float, prior=None, shrink: float = 0.0):
    import torch
    F, n = data[1].shape[2], data[1].shape[0]
    alpha = torch.tensor(1.0, requires_grad=True)
    w = torch.zeros(F, requires_grad=True)
    if prior:
        with torch.no_grad():
            alpha.fill_(prior[0])
            w.copy_(torch.tensor(prior[1]))
    opt = torch.optim.LBFGS([alpha, w], lr=0.5, max_iter=200, line_search_fn="strong_wolfe")
    pa, pw = (torch.tensor(prior[0]), torch.tensor(prior[1])) if prior else (torch.tensor(1.0), torch.zeros(F))

    def closure():
        opt.zero_grad()
        loss, _ = nll_fn(alpha, w, data)
        # shrink acts like `shrink` pseudo-positions of the pooled fit: it fades as the band gets more data
        lam = shrink / n
        loss = loss + l2 * (w ** 2).sum() + lam * (((w - pw) ** 2).sum() + (alpha - pa) ** 2)
        loss.backward()
        return loss
    opt.step(closure)
    return float(alpha.detach()), [float(x) for x in w.detach()]


def metrics(alpha, w, data) -> dict:
    import torch
    with torch.no_grad():
        loss, probs = nll_fn(torch.tensor(alpha), torch.tensor(w), data)
        y = data[3]
        top1 = float((probs.argmax(1) == y).float().mean())
        # calibration: expected calibration error over 10 probability bins, all legal moves
        p = probs[data[2]]
        hit = torch.zeros_like(probs)
        hit[torch.arange(len(y)), y] = 1
        h = hit[data[2]]
        ece, n = 0.0, len(p)
        for k in range(10):
            sel = (p >= k / 10) & (p < (k + 1) / 10 + (1e-9 if k == 9 else 0))
            if sel.any():
                ece += float(sel.sum()) / n * abs(float(p[sel].mean()) - float(h[sel].mean()))
    return {"log_loss": round(float(loss), 4), "top1": round(top1, 4), "ece": round(ece, 4)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pgn", help="a .pgn file or a folder of them (games need WhiteElo/BlackElo)")
    ap.add_argument("--selftest", action="store_true", help="synthetic games with planted rating-dependent habits")
    ap.add_argument("--maia-url", default="http://127.0.0.1:8766")
    ap.add_argument("--bands", default=",".join(map(str, DEFAULT_BANDS)), help="rating band edges")
    ap.add_argument("--per-band", type=int, default=3000, help="max positions per band (balances the bands)")
    ap.add_argument("--every", type=int, default=2, help="sample every k-th ply")
    ap.add_argument("--min-ply", type=int, default=8, help="skip the first plies (opening theory)")
    ap.add_argument("--max-games", type=int, default=0)
    ap.add_argument("--stockfish", help="path to Stockfish: adds the engine-loss feature (slower)")
    ap.add_argument("--nodes", type=int, default=20000)
    ap.add_argument("--holdout", type=float, default=0.2, help="share of games held out for evaluation")
    ap.add_argument("--l2", type=float, default=1e-4)
    ap.add_argument("--shrink", type=float, default=50, help="strength of the pull towards the pooled weights, "
                    "in pseudo-positions (fades as a band gets more data)")
    ap.add_argument("--min-band", type=int, default=200, help="bands with fewer training positions use pooled weights")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "custom_predictor.json"))
    ap.add_argument("--cache", default=os.path.join(ROOT, "data", "maia_policy_cache.jsonl"))
    ap.add_argument("--activate", action="store_true", help="switch Chess Lab to the custom model if it beats Maia")
    args = ap.parse_args()
    args.bands = [int(x) for x in args.bands.split(",")]
    if not args.pgn and not args.selftest:
        ap.error("give --pgn or --selftest")
    import torch
    torch.manual_seed(0)

    cache = args.cache.replace(".jsonl", ".selftest.jsonl") if args.selftest else args.cache
    maia = Maia(args.maia_url, cache)
    engine = chess.engine.SimpleEngine.popen_uci(args.stockfish) if args.stockfish else None
    print("extracting positions…", flush=True)
    recs = selftest_records(maia, args) if args.selftest else extract(args, maia, engine)
    if engine:
        engine.quit()
    if len(recs) < 100:
        sys.exit(f"only {len(recs)} usable positions: need games with WhiteElo/BlackElo headers")

    # split by game so no game is in both train and test
    def held(r):
        return int(hashlib.sha1(r["game"].encode()).hexdigest(), 16) % 1000 < args.holdout * 1000
    train = [r for r in recs if not held(r)]
    test = [r for r in recs if held(r)]
    print(f"{len(train)} training / {len(test)} held-out positions", flush=True)

    pooled = fit(tensors(train), args.l2)
    print(f"pooled: alpha={pooled[0]:.3f}", flush=True)
    bands_out, report_rows = [], []
    for b in range(len(args.bands) - 1):
        lo, hi = args.bands[b], args.bands[b + 1]
        tr = [r for r in train if r["band"] == b]
        te = [r for r in test if r["band"] == b]
        ratings = sorted(r["rating"] for r in tr + te)
        centre = ratings[len(ratings) // 2] if ratings else (max(lo, 600) + min(hi, 2600)) // 2
        if len(tr) >= args.min_band:
            a, w = fit(tensors(tr), args.l2, prior=pooled, shrink=args.shrink)
            used = "own fit"
        else:
            a, w = pooled
            used = "pooled (too little data)"
        row = {"lo": lo, "hi": hi, "centre": centre, "alpha": round(a, 4), "w": [round(x, 4) for x in w],
               "n_train": len(tr), "n_test": len(te), "weights": used}
        if te:
            d = tensors(te)
            row["test"] = {"maia": metrics(1.0, [0.0] * len(NAMES), d), "custom": metrics(a, w, d)}
        bands_out.append(row)
        report_rows.append(row)
        m = row.get("test")
        print(f"  {lo:>4}-{hi:<4} n={len(tr):>5}/{len(te):<4} alpha={a:.2f} "
              + (f"log-loss maia {m['maia']['log_loss']:.3f} → custom {m['custom']['log_loss']:.3f}, "
                 f"top1 {m['maia']['top1']:.3f} → {m['custom']['top1']:.3f}" if m else "(no held-out data)"),
              flush=True)

    # overall held-out comparison: each position scored by its own band's weights
    def overall(which):
        tot, n = 0.0, 0
        for row in bands_out:
            if "test" in row:
                tot += row["test"][which]["log_loss"] * row["n_test"]
                n += row["n_test"]
        return tot / max(1, n)
    better = overall("custom") <= overall("maia")
    out = {"version": 1, "features": NAMES, "base": "maia3", "fitted_with_engine": bool(args.stockfish),
           "bands": bands_out, "pooled": {"alpha": round(pooled[0], 4), "w": [round(x, 4) for x in pooled[1]]},
           "held_out_log_loss": {"maia": round(overall("maia"), 4), "custom": round(overall("custom"), 4)},
           "source": "selftest (synthetic)" if args.selftest else os.path.abspath(args.pgn),
           "positions": len(recs), "fitted_at": time.strftime("%Y-%m-%d %H:%M"),
           "active": bool(args.activate and better and not args.selftest)}
    path = args.out if not args.selftest else args.out.replace(".json", ".selftest.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    write_report(out, path.replace(".json", "_report.md"))
    print(f"\nheld-out log-loss: Maia {overall('maia'):.4f} → custom {overall('custom'):.4f} "
          f"({'better' if better else 'NOT better: model left inactive'})")
    print(f"saved {path}" + (" (active: restart Chess Lab to use it)" if out["active"] else ""))

    if args.selftest:   # did the fit recover the planted habits?
        print("\nself-test: planted → recovered weights per band")
        keys = ["capture", "check", "hangs", "retreat"]
        for row in bands_out:
            pa, pw = planted(row["centre"])
            parts = [f"alpha {pa:.2f}→{row['alpha']:.2f}"] + \
                [f"{k} {pw[NAMES.index(k)]:+.2f}→{row['w'][NAMES.index(k)]:+.2f}" for k in keys]
            print(f"  {row['lo']:>4}-{row['hi']:<4} (centre {row['centre']}): " + ", ".join(parts))


def write_report(out: dict, path: str):
    lines = [f"# Custom probability engine: fit report", "",
             f"Fitted {out['fitted_at']} from {out['source']} ({out['positions']} positions). "
             f"Engine-loss feature: {'yes' if out['fitted_with_engine'] else 'no'}. Active: {out['active']}.", "",
             f"Held-out log-loss (lower is better): Maia **{out['held_out_log_loss']['maia']}** → "
             f"custom **{out['held_out_log_loss']['custom']}**", "",
             "| Band | Train / test | Weights | Log-loss Maia → custom | Top-1 Maia → custom | ECE Maia → custom | alpha |",
             "|---|---|---|---|---|---|---|"]
    for r in out["bands"]:
        t = r.get("test")
        f = (lambda k: f"{t['maia'][k]} → {t['custom'][k]}") if t else (lambda k: "—")
        lines.append(f"| {r['lo']}–{r['hi']} | {r['n_train']} / {r['n_test']} | {r['weights']} | {f('log_loss')} | "
                     f"{f('top1')} | {f('ece')} | {r['alpha']} |")
    lines += ["", "## Weights per band", "", "| Feature | " + " | ".join(f"{r['lo']}–{r['hi']}" for r in out["bands"]) + " |",
              "|---|" + "---|" * len(out["bands"])]
    lines.append("| alpha | " + " | ".join(str(r["alpha"]) for r in out["bands"]) + " |")
    for i, n in enumerate(out["features"]):
        lines.append(f"| {n} | " + " | ".join(f"{r['w'][i]:+.2f}" for r in out["bands"]) + " |")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
