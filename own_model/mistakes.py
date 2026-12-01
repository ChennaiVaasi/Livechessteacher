"""Probability of a mistake: the human-move model's policy x Stockfish's verdict on every legal move.

    P(mistake) = sum of policy(move) over the legal moves that lose at least a threshold of winning chances
                 compared with Stockfish's best move.

Winning chances use Lichess's curve, wc(cp) = 2 / (1 + exp(-0.00368208 * cp)) - 1 in [-1, 1], with Lichess's
judgement cut-offs on the drop in wc: inaccuracy >= 0.1, mistake >= 0.2, blunder >= 0.3. Probabilities are
cumulative ("mistake" includes blunders), because a single number "chance of at least a mistake" is what a
coach asks for. No training: it is only as good as the policy's calibration, which `calibrate` checks against
real Lichess games whose moves carry server-side %eval annotations.

Calibration (held-out games only, same hash split as prepare_data / compare):

    & $HOME\\.maia3-venv\\Scripts\\python -m own_model.mistakes --checkpoint data\\own_model_v2\\checkpoints\\best.pt `
        --pgn data\\lichess\\lichess_2026-10_part.pgn.zst --out data\\own_model_v2\\mistake_calibration.md
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import queue
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import chess  # noqa: E402
import chess.engine  # noqa: E402
import chess.pgn  # noqa: E402

LEVELS = (("inaccuracy", 0.1), ("mistake", 0.2), ("blunder", 0.3))
MATE_CP = 10000
DEFAULT_DEPTH = 12


def win_chance(cp: float) -> float:
    """Lichess winning chances in [-1, 1] from centipawns (side to move's point of view)."""
    cp = max(-1000.0, min(1000.0, cp))
    return 2.0 / (1.0 + math.exp(-0.00368208 * cp)) - 1.0


def score_cp(score: chess.engine.PovScore | chess.engine.Score, pov: chess.Color | None = None) -> float:
    s = score.pov(pov) if pov is not None else score
    return float(s.score(mate_score=MATE_CP))


def stockfish_path() -> str:
    env = os.environ.get("STOCKFISH_PATH")
    if env:
        return env
    for root, _, files in os.walk(os.path.join(ROOT, "engines")):
        for f in files:
            if f.lower().startswith("stockfish") and f.lower().endswith(".exe"):
                return os.path.abspath(os.path.join(root, f))
    raise FileNotFoundError("no Stockfish binary under engines/ and STOCKFISH_PATH not set")


class Analyzer:
    """One Stockfish process, kept small (1 thread, 64 MB) so it does not starve other engine jobs."""

    def __init__(self, path: str | None = None, threads: int = 1, hash_mb: int = 64):
        self.path, self.threads, self.hash_mb = path or stockfish_path(), threads, hash_mb
        self.lock = threading.Lock()
        self._start()

    def _start(self):
        self.engine = chess.engine.SimpleEngine.popen_uci(self.path)
        self.engine.configure({"Threads": self.threads, "Hash": self.hash_mb})

    def _analyse(self, board, limit, **kw):
        """analyse(), restarting the engine once if its process died (seen on Windows: 0xC0000142)."""
        with self.lock:
            try:
                return self.engine.analyse(board, limit, **kw)
            except (chess.engine.EngineTerminatedError, chess.engine.EngineError, OSError):
                try:
                    self.engine.quit()
                except Exception:  # noqa: BLE001
                    pass
                time.sleep(1)
                self._start()
                return self.engine.analyse(board, limit, **kw)

    def all_moves(self, board: chess.Board, depth: int = DEFAULT_DEPTH) -> dict[str, float]:
        """{uci: centipawns after that move, from the mover's point of view} for every legal move."""
        n = board.legal_moves.count()
        infos = self._analyse(board, chess.engine.Limit(depth=depth), multipv=n)
        out = {}
        for info in infos:
            if info.get("pv"):
                out[info["pv"][0].uci()] = score_cp(info["score"], board.turn)
        if len(out) < n:   # MultiPV can drop a line in rare cases: evaluate the missing moves one by one
            mover = board.turn
            for m in list(board.legal_moves):
                if m.uci() not in out:
                    board.push(m)
                    info = self._analyse(board, chess.engine.Limit(depth=max(1, depth - 1)))
                    board.pop()
                    out[m.uci()] = score_cp(info["score"], mover)
        return out

    def close(self):
        try:
            self.engine.quit()
        except Exception:  # noqa: BLE001
            pass


LAYER_PATH = os.path.join(ROOT, "data", "own_model_v2", "mistake_calibration_layer.json")
_LAYER: dict = {}


def _layer() -> dict | None:
    """Logistic calibration fitted on held-out Lichess games (see mistake_calibration.md); None if absent."""
    if "w" not in _LAYER:
        try:
            _LAYER["w"] = json.load(open(LAYER_PATH, encoding="utf-8"))["levels"]
        except (OSError, ValueError, KeyError):
            _LAYER["w"] = None
    return _LAYER["w"]


def calibrated(raw: dict[str, float], elo: float, clock: float | None, base: float | None) -> dict[str, float] | None:
    """Raw cumulative probabilities -> calibrated ones (same features as the fit), kept ordered inaccuracy >=
    mistake >= blunder. The raw model over-predicts errors, by about 1.4x overall and 3x at 2700+."""
    w = _layer()
    if not w:
        return None
    el = (elo - 1800) / 600
    f = min(clock / base, 1.5) if clock is not None and base else 1.0
    lc = math.log1p(clock) if clock is not None else math.log1p(600)
    out = {}
    for name, _ in LEVELS:
        p = min(max(raw[name], 1e-3), 1 - 1e-3)
        lg = math.log(p / (1 - p))
        x = [1, lg, el, lg * el, el * el, f, lc]
        out[name] = 1 / (1 + math.exp(-sum(a * b for a, b in zip(w[name], x))))
    out["mistake"] = min(out["mistake"], out["inaccuracy"])
    out["blunder"] = min(out["blunder"], out["mistake"])
    return out


def risk(board: chess.Board, policy: dict[str, float], evals: dict[str, float], top: int = 5,
         elo: float | None = None, clock: float | None = None, base: float | None = None) -> dict:
    """Combine the human policy with engine evals of every move. With `elo`, the probabilities are passed through
    the calibration layer (the raw ones stay in "raw"); without it (as when fitting that layer) they are raw."""
    best_uci = max(evals, key=evals.get)
    wc_best = win_chance(evals[best_uci])
    p = {name: 0.0 for name, _ in LEVELS}
    moves = []
    for uci, cp in evals.items():
        loss = wc_best - win_chance(cp)
        pr = float(policy.get(uci, 0.0))
        level = None
        for name, cut in LEVELS:
            if loss >= cut - 1e-9:
                p[name] += pr
                level = name
        if level:
            moves.append({"uci": uci, "san": board.san(chess.Move.from_uci(uci)), "p": round(pr, 4),
                          "level": level, "eval_cp": round(cp), "win_chance_loss": round(loss, 3),
                          "win_pct_loss": round(50 * loss, 1)})
    moves.sort(key=lambda m: -m["p"])
    raw = dict(p)
    cal = calibrated(raw, elo, clock, base) if elo is not None else None
    if cal:
        p = cal
    # broadcast-style summary: how tense is this move for a human, and why
    obvious_uci = max(evals, key=lambda u: policy.get(u, 0.0))
    obvious_loss = wc_best - win_chance(evals[obvious_uci])
    obvious_level = None
    for name, cut in LEVELS:
        if obvious_loss >= cut - 1e-9:
            obvious_level = name
    safe = [u for u, cp in evals.items() if wc_best - win_chance(cp) < 0.2 - 1e-9]   # not a mistake
    tension = max(0, min(10, round(10 * p["mistake"])))
    if obvious_level in ("mistake", "blunder"):
        headline = "Obvious move loses"
    elif len(safe) == 1 and len(evals) > 1:
        headline = "Only move"
    elif len(safe) <= 3 and p["mistake"] >= 0.3:
        headline = "Few safe moves"
    elif p["mistake"] >= 0.3:
        headline = "Danger"
    elif p["inaccuracy"] >= 0.3:
        headline = "Easy to drift"
    else:
        headline = "Calm"
    return {"p_inaccuracy": round(p["inaccuracy"], 4), "p_mistake": round(p["mistake"], 4),
            "p_blunder": round(p["blunder"], 4),
            "tension": tension, "headline": headline, "safe_moves": len(safe),
            "obvious_move": {"uci": obvious_uci, "san": board.san(chess.Move.from_uci(obvious_uci)),
                             "p": round(float(policy.get(obvious_uci, 0.0)), 4), "level": obvious_level,
                             "win_pct_loss": round(50 * obvious_loss, 1)},
            "best_move": {"uci": best_uci, "san": board.san(chess.Move.from_uci(best_uci)),
                          "eval_cp": round(evals[best_uci]), "p_played": round(float(policy.get(best_uci, 0.0)), 4)},
            "likely_mistakes": moves[:top],
            "calibrated": bool(cal),
            "raw": {f"p_{k}": round(v, 4) for k, v in raw.items()},
            "note": "Cumulative: p_mistake includes blunders, p_inaccuracy includes both. Cut-offs are Lichess's "
                    "(drop in winning chances of 0.1 / 0.2 / 0.3 on a -1..1 scale). p_* are calibrated on held-out "
                    "Lichess games when 'calibrated' is true; 'raw' is the model's own sum. likely_mistakes[].p is the "
                    "model's raw probability of that move, useful for ranking which errors are likely."}


# ----------------------------------------------------------------------------------------------- calibration

TC_GROUPS = (("blitz", 0, 480), ("rapid", 480, 1500), ("classical", 1500, 10 ** 9))


def _tc_group(base: int | None) -> str:
    if base is None:
        return "unknown"
    for name, lo, hi in TC_GROUPS:
        if lo <= base < hi:
            return name
    return "unknown"


def _observed(prev_node, node, mover: chess.Color) -> float | None:
    """Drop in the mover's winning chances, from Lichess's own %eval before and after the move."""
    before, after = prev_node.eval(), node.eval()
    if before is None or after is None:
        return None
    return win_chance(score_cp(before, mover)) - win_chance(score_cp(after, mover))


def calibrate(args):
    import torch

    from own_model import serve
    from own_model.model import n_params
    from own_model.prepare_data import _time_control, game_chunks

    bands = [int(x) for x in args.bands.split(",")]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, name, ev = serve.load(args.checkpoint, dev)
    serve.STATE.update(model=model, device=torch.device(dev), name=name, params=n_params(model), eval=ev)
    rng = random.Random(11)

    def band_of(r):
        for i in range(len(bands) - 1):
            if bands[i] <= r < bands[i + 1]:
                return i
        return None

    # 1) collect held-out positions with Lichess %eval labels, and the model's policy for each (GPU, fast)
    per_band = {b: 0 for b in range(len(bands) - 1)}
    items, games_seen, games_used, n_extra = [], 0, 0, 0
    t0 = time.time()
    for chunk in game_chunks([args.pgn]):
        if (all(n >= args.per_band for n in per_band.values()) and n_extra >= args.pressure_max) \
                or games_seen >= args.max_games:
            break
        for text in chunk:
            games_seen += 1
            if "%eval" not in text:
                continue
            g = chess.pgn.read_game(io.StringIO(text))
            if g is None or "FEN" in g.headers:
                continue
            h = g.headers
            key = h.get("Site", "") + h.get("White", "") + h.get("Date", "") + h.get("UTCTime", "")
            if int(hashlib.sha1(key.encode()).hexdigest(), 16) % 1000 >= args.eval_share * 1000:
                continue                                   # training game: skip
            if args.rated_only and "Rated" not in h.get("Event", ""):
                continue
            try:
                we, be = int(h["WhiteElo"]), int(h["BlackElo"])
            except (KeyError, ValueError):
                continue
            base, inc = _time_control(h.get("TimeControl", "-"))
            if base is not None and base < 180:
                continue
            nodes = [g] + list(g.mainline())                # nodes[i] = position after i plies
            plies = list(range(args.min_ply, len(nodes) - 1))
            rng.shuffle(plies)
            taken = extra_taken = 0
            for ply in plies:                               # the move played from position nodes[ply]
                if taken >= args.per_game and extra_taken >= args.pressure_per_game:
                    break
                board = nodes[ply].board()
                if board.legal_moves.count() <= 1:
                    continue
                mover = board.turn
                me, op = (we, be) if mover == chess.WHITE else (be, we)
                b = band_of(me)
                if b is None:
                    continue
                # regular sample (unbiased, per band) or, beyond it, an extra time-trouble sample that is used
                # only in the time-pressure tables
                c_now = nodes[ply - 1].clock() if ply >= 2 else None
                trouble = bool(base and c_now is not None and c_now < 0.2 * base)
                if taken < args.per_game and per_band[b] < args.per_band:
                    extra = False
                elif trouble and extra_taken < args.pressure_per_game and n_extra < args.pressure_max:
                    extra = True
                else:
                    continue
                obs = _observed(nodes[ply], nodes[ply + 1], mover)
                if obs is None:
                    continue
                moves = [n.move.uci() for n in nodes[1:ply + 1]]
                # nodes[i].clock() = clock of the player who made move i, right after making it
                clk = nodes[ply - 1].clock() if ply >= 2 else None        # mover's clock now
                clk_o = nodes[ply].clock() if ply >= 1 else None          # opponent's clock now
                inc_s = inc or 0
                opp_spent = (nodes[ply - 2].clock() - clk_o + inc_s) if ply >= 3 and clk_o is not None \
                    and nodes[ply - 2].clock() is not None else None
                own_spent = [nodes[i - 2].clock() - nodes[i].clock() + inc_s            # mover's earlier moves
                             for i in range(ply - 1, 2, -2)
                             if nodes[i].clock() is not None and nodes[i - 2].clock() is not None]
                own_clocks = [nodes[i].clock() for i in range(ply - 1, 0, -2) if nodes[i].clock() is not None]
                pr = {"clk": clk, "clk_oppo": clk_o, "base": base, "inc": inc, "ply": ply, "opp_spent": opp_spent,
                      "own_prev_spent": own_spent[0] if own_spent else None,
                      "own_median_spent": sorted(own_spent)[len(own_spent) // 2] if own_spent else None,
                      # earlier moves (not this one) the mover made with under 15% of the base time left
                      "low_time_moves_before": sum(1 for c in own_clocks[1:] if base and c < 0.15 * base)}
                pol = serve.policy(None, moves, me, op, clk, clock_oppo=clk_o, base=base, inc=inc,
                                   opp_spent=opp_spent, pool="lichess")["policy"]
                items.append({"fen": board.fen(), "policy": pol, "band": b, "tc": _tc_group(base), "obs": obs,
                              "played": nodes[ply + 1].move.uci(), "extra": extra, **pr})
                if extra:
                    extra_taken += 1
                    n_extra += 1
                else:
                    per_band[b] += 1
                    taken += 1
            games_used += (taken + extra_taken) > 0
        print(f"{games_seen:,} games scanned, {games_used:,} used, positions per band {list(per_band.values())}, "
              f"extra time-trouble positions {n_extra} ({time.time() - t0:.0f}s)", flush=True)

    # 2) Stockfish on every legal move of every sampled position (a few small engines in parallel)
    pool_q: queue.Queue = queue.Queue()
    engines = [Analyzer(threads=1, hash_mb=64) for _ in range(args.engines)]
    for e in engines:
        pool_q.put(e)

    def work(it):
        e = pool_q.get()
        try:
            evals = e.all_moves(chess.Board(it["fen"]), args.depth)
        except Exception as ex:  # noqa: BLE001  one bad position must not lose the whole run
            print(f"skipped {it['fen']}: {type(ex).__name__}: {ex}", flush=True)
            return None
        finally:
            pool_q.put(e)
        r = risk(chess.Board(it["fen"]), it["policy"], evals)
        best = max(evals.values())
        it.update(pred={k: r[f"p_{k}"] for k, _ in LEVELS},
                  sf_loss_played=win_chance(best) - win_chance(evals.get(it["played"], best)),
                  evals={u: round(v) for u, v in evals.items()},
                  policy={u: round(p, 5) for u, p in it["policy"].items() if p >= 1e-5})
        return it

    # every finished position is written at once, so a crash keeps what was done
    dump_path = args.dump or os.path.join(os.path.dirname(args.out) or ".", "mistake_positions.jsonl")
    meta = {"model": name, "checkpoint": args.checkpoint, "depth": args.depth, "games_seen": games_seen,
            "games_used": games_used, "per_game": args.per_game, "min_ply": args.min_ply, "bands": bands}
    with open(dump_path + ".meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh)
    t1 = time.time()
    done = []
    with ThreadPoolExecutor(args.engines) as ex, open(dump_path, "w", encoding="utf-8") as dump:
        for i, it in enumerate(ex.map(work, items), 1):
            if it is not None:
                done.append(it)
                dump.write(json.dumps(it) + "\n")
                dump.flush()
            if i % 500 == 0:
                print(f"stockfish: {i:,}/{len(items):,} positions ({time.time() - t1:.0f}s)", flush=True)
    for e in engines:
        e.close()
    print(write_report(done, bands, args, name, games_seen, games_used))


def report_from_dump(args):
    """Rebuild the report from a dump (no model, no Stockfish)."""
    meta = json.load(open(args.from_dump + ".meta.json", encoding="utf-8"))
    rows = [json.loads(line) for line in open(args.from_dump, encoding="utf-8") if line.strip()]
    for k in ("depth", "per_game", "min_ply"):
        setattr(args, k, meta[k])
    print(write_report(rows, meta["bands"], args, meta["model"], meta["games_seen"], meta["games_used"]))


def _stats(rows, level):
    cut = dict(LEVELS)[level]
    y = [1.0 if r["obs"] >= cut - 1e-9 else 0.0 for r in rows]
    p = [r["pred"][level] for r in rows]
    return y, p


def write_report(all_rows, bands, args, name, games_seen, games_used) -> str:
    rows = [r for r in all_rows if not r.get("extra")]      # unbiased sample for the band / reliability tables
    L = [f"# {name}: mistake-probability calibration", "",
         f"Held-out Lichess games with server %eval annotations ({games_used:,} games used of {games_seen:,} scanned; "
         f"{len(rows):,} positions, up to {args.per_game} per game, from ply {args.min_ply}; plus "
         f"{len(all_rows) - len(rows):,} extra positions with under 20% of the clock left, used only in the "
         f"time-pressure tables).",
         f"Prediction: own-model policy (real move history and clocks) x Stockfish depth {args.depth} on every legal move.",
         "Label: the drop in the mover's winning chances between Lichess's %eval before and after the move "
         "(Lichess cut-offs: inaccuracy 0.1, mistake 0.2, blunder 0.3; cumulative).",
         "Baseline: the observed rate of the position's rating band, the same for every position (fitted on these "
         "same positions, so it is slightly flattered).", ""]
    for level in ("mistake", "blunder", "inaccuracy"):
        L += [f"## P({level} or worse)", "",
              "| Rating band | Positions | Predicted (mean) | Observed | Brier (model) | Brier (band baseline) | Skill |",
              "|---|---|---|---|---|---|---|"]
        tot_m = tot_b = tot_n = 0.0
        for b in range(len(bands) - 1):
            rs = [r for r in rows if r["band"] == b]
            if not rs:
                continue
            y, p = _stats(rs, level)
            n = len(rs)
            obs = sum(y) / n
            bm = sum((pi - yi) ** 2 for pi, yi in zip(p, y)) / n
            bb = sum((obs - yi) ** 2 for yi in y) / n
            tot_m += bm * n
            tot_b += bb * n
            tot_n += n
            skill = 1 - bm / bb if bb > 0 else float("nan")
            L.append(f"| {bands[b]}-{bands[b + 1]} | {n} | {sum(p) / n:.3f} | {obs:.3f} | {bm:.4f} | {bb:.4f} | {skill:+.2f} |")
        if tot_n:
            y, p = _stats(rows, level)
            L.append(f"| **all** | {int(tot_n)} | {sum(p) / len(p):.3f} | {sum(y) / len(y):.3f} | {tot_m / tot_n:.4f} | "
                     f"{tot_b / tot_n:.4f} | {1 - tot_m / tot_b:+.2f} |")
        L.append("")
        # reliability: bins of predicted probability, all bands together
        L += [f"Reliability for P({level} or worse), all bands:", "",
              "| Predicted | Positions | Mean predicted | Observed |", "|---|---|---|---|"]
        y, p = _stats(rows, level)
        edges = [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.01]
        for lo, hi in zip(edges, edges[1:]):
            idx = [i for i, pi in enumerate(p) if lo <= pi < hi]
            if idx:
                L.append(f"| {lo:.2f}-{min(hi, 1):.2f} | {len(idx)} | {sum(p[i] for i in idx) / len(idx):.3f} | "
                         f"{sum(y[i] for i in idx) / len(idx):.3f} |")
        L.append("")
    # by time control
    L += ["## By time control (mistake or worse)", "", "| Time control | Positions | Predicted | Observed |", "|---|---|---|---|"]
    for tc in ("blitz", "rapid", "classical", "unknown"):
        rs = [r for r in rows if r["tc"] == tc]
        if rs:
            y, p = _stats(rs, "mistake")
            L.append(f"| {tc} | {len(rs)} | {sum(p) / len(p):.3f} | {sum(y) / len(y):.3f} |")
    L += time_pressure_tables(all_rows)
    # engine agreement: does our Stockfish see the played move as the same kind of error Lichess did?
    agree = [(r["obs"] >= 0.2) == (r["sf_loss_played"] >= 0.2) for r in rows]
    L += ["", f"Label check: our Stockfish (depth {args.depth}) and Lichess's %eval agree on whether the played move "
          f"was a mistake or worse in {100 * sum(agree) / max(1, len(agree)):.1f}% of positions.", ""]
    text = "\n".join(L) + "\n"
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
    return text


def _bucket_table(rows, title, key, order) -> list[str]:
    """Predicted vs observed P(mistake) and P(blunder) per bucket; key(row) -> bucket label or None."""
    L = [f"### {title}", "", "| Bucket | Positions | P(mistake) predicted | observed | ratio | P(blunder) predicted | observed | ratio |",
         "|---|---|---|---|---|---|---|---|"]
    for lab in order:
        rs = [r for r in rows if key(r) == lab]
        if len(rs) < 20:
            L.append(f"| {lab} | {len(rs)} | too few | | | | | |")
            continue
        cells = []
        for level in ("mistake", "blunder"):
            y, p = _stats(rs, level)
            pm, om = sum(p) / len(p), sum(y) / len(y)
            cells += [f"{pm:.3f}", f"{om:.3f}", f"{om / pm:.2f}" if pm > 0 else "—"]
        L.append(f"| {lab} | {len(rs)} | " + " | ".join(cells) + " |")
    return L + [""]


def time_pressure_tables(rows) -> list[str]:
    """Does the prediction follow the extra errors people make when short of time?"""
    rows = [r for r in rows if r.get("clk") is not None and r.get("base")]
    if not rows:
        return []

    def frac(r):
        f = r["clk"] / r["base"]
        return (">=50%" if f >= .5 else "20-50%" if f >= .2 else "10-20%" if f >= .1 else "5-10%" if f >= .05 else "<5%")

    def secs(r):
        s = r["clk"]
        return (">120 s" if s > 120 else "60-120 s" if s > 60 else "30-60 s" if s > 30 else "10-30 s" if s > 10 else "<=10 s")

    def history(r):
        n = r.get("low_time_moves_before", 0)
        if r["clk"] / r["base"] < .15:
            return "in time trouble now, " + ("first move there" if n == 0 else "1-4 moves there already" if n < 5 else "5+ moves there already")
        return "not in time trouble now"

    def rhythm(r):
        a, m = r.get("own_prev_spent"), r.get("own_median_spent")
        if a is None or not m:
            return None
        return "previous move fast (<0.5x own median)" if a < .5 * m else \
            "previous move long (>2x own median)" if a > 2 * m else "previous move normal"

    def opp(r):
        s = r.get("opp_spent")
        if s is None:
            return None
        return "opponent moved instantly (<=1 s)" if s <= 1 else "opponent took 2-10 s" if s <= 10 else "opponent took >10 s"

    L = ["## Time pressure", "",
         "If the model captured time pressure, the ratio observed / predicted would stay near 1.00 in every bucket. "
         "A ratio that grows as the clock runs down means the model under-predicts errors in time trouble.", ""]
    L += _bucket_table(rows, "Clock left, as a share of the base time", frac, [">=50%", "20-50%", "10-20%", "5-10%", "<5%"])
    L += _bucket_table(rows, "Clock left, seconds", secs, [">120 s", "60-120 s", "30-60 s", "10-30 s", "<=10 s"])
    L += _bucket_table(rows, "Previous pressure in this game (under 15% of base time)", history,
                       ["not in time trouble now", "in time trouble now, first move there",
                        "in time trouble now, 1-4 moves there already", "in time trouble now, 5+ moves there already"])
    L += _bucket_table(rows, "The player's own rhythm", rhythm,
                       ["previous move fast (<0.5x own median)", "previous move normal", "previous move long (>2x own median)"])
    L += _bucket_table(rows, "Opponent's last move", opp,
                       ["opponent moved instantly (<=1 s)", "opponent took 2-10 s", "opponent took >10 s"])
    return L


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=os.path.join(ROOT, "data", "own_model_v3", "checkpoints", "best.pt"))
    ap.add_argument("--pgn", default=os.path.join(ROOT, "data", "lichess", "lichess_2026-10_part.pgn.zst"))
    ap.add_argument("--bands", default="0,1000,1200,1400,1600,1800,2000,2200,2300,2400,2500,2600,2700,3400")
    ap.add_argument("--per-band", type=int, default=600)
    ap.add_argument("--per-game", type=int, default=4)
    ap.add_argument("--min-ply", type=int, default=8)
    ap.add_argument("--eval-share", type=float, default=0.02)
    ap.add_argument("--max-games", type=int, default=4_000_000)
    ap.add_argument("--rated-only", action="store_true", default=True)
    ap.add_argument("--pressure-per-game", type=int, default=4,
                    help="extra positions per game with under 20%% of the base time left (time-pressure tables only)")
    ap.add_argument("--pressure-max", type=int, default=3000)
    ap.add_argument("--depth", type=int, default=DEFAULT_DEPTH)
    ap.add_argument("--engines", type=int, default=3, help="parallel Stockfish processes, 1 thread / 64 MB each")
    ap.add_argument("--out", default="")
    ap.add_argument("--dump", default="", help=".jsonl with every position, policy and Stockfish evals "
                    "(default: mistake_positions.jsonl next to --out)")
    ap.add_argument("--from-dump", default="", help="only rebuild the report from an earlier dump")
    args = ap.parse_args()
    if args.from_dump:
        report_from_dump(args)
    else:
        calibrate(args)


if __name__ == "__main__":
    main()
