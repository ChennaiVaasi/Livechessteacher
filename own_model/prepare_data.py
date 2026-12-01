"""Convert rated PGN games (Lichess .pgn or .pgn.zst) into training shards for the human-move model.

    & $HOME\\.maia3-venv\\Scripts\\python -m own_model.prepare_data lichess_db_standard_rated_2018-01.pgn.zst
        --out data\\own_model --per-band 2000000 --eval-per-band 20000 --workers 14

* Only rated standard games with both ratings; time controls below --min-base seconds are skipped
  (bullet is a different game for humans). The first --min-ply plies are skipped (opening theory)
  and every --every-th ply is sampled.
* Rating bands are balanced: at most --per-band training positions per band, so rare ratings
  (beginners, masters) are not drowned out by the 1500s.
* Games are split by a hash of their Site/URL: ~--eval-share of games go to the evaluation set,
  which also stores each position's legal moves for exact per-band metrics.
Output: <out>/train_XXX.npz, <out>/eval_XXX.npz, <out>/index.json
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import multiprocessing as mp
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import chess  # noqa: E402
import chess.pgn  # noqa: E402
import numpy as np  # noqa: E402

from own_model.encoding import HISTORY, META, POOL_OF_SOURCE, POOLS, encode, legal_indices  # noqa: E402

BANDS = [0, 1000, 1200, 1400, 1600, 1800, 2000, 2200, 2400, 3400]
MAX_LEGAL = 128
CFG: dict = {}


def band_of(r: int) -> int:
    for i in range(len(BANDS) - 1):
        if BANDS[i] <= r < BANDS[i + 1]:
            return i
    return len(BANDS) - 2


def open_text(path: str):
    if path.endswith(".zst"):
        try:
            import zstandard
        except ImportError:
            sys.exit("reading .zst needs the 'zstandard' package (pip install zstandard), or decompress the file first")
        raw = open(path, "rb")
        return io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(raw), encoding="utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace")


def expand_inputs(inputs: list[str]) -> list[str]:
    """Files, folders (searched recursively) and wildcards -> .pgn / .pgn.zst files."""
    import glob
    out = []
    for x in inputs:
        for item in (glob.glob(x) or [x]):
            if os.path.isdir(item):
                for root, _, files in os.walk(item):
                    out += [os.path.join(root, f) for f in sorted(files) if f.lower().endswith((".pgn", ".pgn.zst"))]
            elif os.path.isfile(item):
                out.append(item)
    if not out:
        sys.exit(f"no .pgn or .pgn.zst files found in {inputs}")
    return out


def game_chunks(paths: list[str], per_chunk: int = 500):
    """Yield lists of raw game texts, splitting on '[Event ' at the start of a line."""
    for path in paths:
        with open_text(path) as fh:
            buf, cur, truncated = [], [], False
            lines = iter(fh)
            while True:
                try:
                    line = next(lines)
                except StopIteration:
                    break
                except Exception as e:  # noqa: BLE001  a partly downloaded .zst ends mid-frame
                    print(f"{os.path.basename(path)}: stream ends early ({type(e).__name__}); "
                          "using the games read so far", flush=True)
                    truncated = True
                    break
                if line.startswith("[Event ") and cur:
                    buf.append("".join(cur))
                    cur = []
                    if len(buf) >= per_chunk:
                        yield buf
                        buf = []
                cur.append(line)
            if cur and not truncated:          # the last game of a cut-off file is incomplete: drop it
                buf.append("".join(cur))
            if buf:
                yield buf


def _init(cfg):
    CFG.update(cfg)
    if cfg.get("bands"):
        BANDS[:] = cfg["bands"]           # worker processes use the same rating bands as the main process


def _base_seconds(tc: str) -> int:
    base, _ = _time_control(tc)
    return -1 if base is None else base


def _time_control(tc: str) -> tuple[int | None, int | None]:
    """'600+5' (Lichess) · '5400+30' · '40/5400+30:1800+30' (FIDE: first period) · '5400' · '-'/'?' unknown."""
    if not tc or tc in ("-", "?"):
        return None, None
    first = tc.split(":")[0]
    if "/" in first:                       # moves/seconds: e.g. 40/5400+30
        first = first.split("/", 1)[1]
    try:
        if "+" in first:
            base, inc = first.split("+", 1)
            return int(float(base)), int(float(inc))
        return int(float(first)), 0
    except ValueError:
        return None, None


STD_BASES = [180, 300, 600, 900, 1200, 1500, 1800, 2700, 3600, 4500, 5400, 6000, 7200]
STD_INCS = [0, 1, 2, 3, 5, 10, 15, 20, 30, 60]


def otb_clocks(after: list, base: int | None, inc: int | None, tc_known: bool):
    """Clean %clk readings from over-the-board relays (Lichess broadcasts, --otb-clocks).
    Returns (base, inc, after) with after = None when the relay's clocks are unusable.
    * The first readings are often 0:00:00 (board clock not started yet): treated as missing.
    * No TimeControl header: base = nearest standard value to the first readings; increment = the largest
      clock gain between a player's consecutive moves (a fast move gains almost the whole increment).
    * Broken relays: many zero readings later on, or a side's clock frozen at the same value."""
    after = list(after)
    for i in range(min(4, len(after))):
        if after[i] is not None and after[i] <= 0:
            after[i] = None
    later = [a for a in after[4:] if a is not None]
    if len(later) < 10:
        return base, inc, None
    if sum(1 for a in later if a <= 0) > 0.05 * len(later):
        return base, inc, None
    for side in (0, 1):
        seq = [a for a in after[side::2] if a is not None]
        same = sum(1 for x, y in zip(seq, seq[1:]) if x == y)
        if len(seq) > 10 and same > 0.3 * (len(seq) - 1):
            return base, inc, None
    early = [a for a in after[:4] if a is not None]
    if tc_known and base is not None and base < 120:
        base *= 60                          # relay headers often give minutes: '90+30', '15+10', '3+2'
    if tc_known and early and base is not None and max(early) > base + (inc or 0) + 120:
        tc_known = False                    # header disagrees with the clocks: trust the clocks
    if not tc_known:
        if not early:
            return base, inc, None
        gains = [after[i] - after[i - 2] for i in range(2, len(after))
                 if after[i] is not None and after[i - 2] is not None and 0 < after[i] - after[i - 2] < 120]
        g = max(gains) if gains else 0
        inc = min((x for x in STD_INCS if x >= g), default=STD_INCS[-1])
        base = min(STD_BASES, key=lambda b: abs(b - (max(early) - inc)))
    return base, inc, after


def process(chunk: list[str]):
    """Worker: games -> {"train": {band: [(boards, meta)]}, "eval": {band: [(boards, meta, legal)]}}"""
    out = {"train": {}, "eval": {}, "games": 0}
    for text in chunk:
        head = text[:1500]
        if CFG.get("rated_only") and "Rated" not in head and "rated" not in head:
            continue
        game = chess.pgn.read_game(io.StringIO(text))
        if game is None:
            continue
        h = game.headers
        if h.get("Variant", "Standard") != "Standard" or "FEN" in h:
            continue
        try:
            we, be = int(h.get("WhiteElo", "")), int(h.get("BlackElo", ""))
        except ValueError:
            continue
        if not (100 <= we <= 3500 and 100 <= be <= 3500):   # relays sometimes carry junk ratings
            continue
        we, be = we + CFG.get("rating_offset", 0), be + CFG.get("rating_offset", 0)
        tc = h.get("TimeControl", "-")
        if tc in ("-", "?", "") and CFG.get("default_tc"):
            tc = CFG["default_tc"]               # e.g. classical OTB files without the header
        tc_base = _base_seconds(tc)
        if 0 <= tc_base < CFG["min_base"]:     # known bullet: skip. Unknown time control: keep (time = unknown)
            continue
        if h.get("Termination", "") in ("Abandoned", "Rules infraction"):
            continue
        res = {"1-0": 1, "0-1": -1, "1/2-1/2": 0}.get(h.get("Result"))
        if res is None:
            continue
        key = h.get("Site", "") + h.get("White", "") + h.get("Date", "") + h.get("UTCTime", "")
        split = "eval" if int(hashlib.sha1(key.encode()).hexdigest(), 16) % 1000 < CFG["eval_share"] * 1000 else "train"
        out["games"] += 1
        base, inc = _time_control(tc)
        nodes = list(game.mainline())
        after = [n.clock() for n in nodes]           # %clk: mover's remaining time after each ply
        otb = CFG.get("otb_clocks", False)
        if otb:
            base, inc, cleaned = otb_clocks(after, base, inc, tc_known=base is not None)
            after = cleaned if cleaned is not None else [None] * len(nodes)
            if base is not None and base < CFG["min_base"]:
                continue
            if cleaned is None:                      # unusable clocks: keep the moves, time unknown
                base = inc = None

        def before(i):                               # mover's remaining time before ply i
            if i >= 2:
                return after[i - 2]
            return float(base) if base is not None else None

        def used(i):                                 # time spent on ply i (increment added back)
            b, a = before(i), after[i]
            if b is None or a is None:
                return None
            t = b - a + (inc or 0)
            if otb and (t < 0 or t > 3600):          # time added at move 40 (FIDE), relay glitches: unknown
                return None
            return max(0.0, t)
        board = game.board()
        hist: list[chess.Board] = []
        for ply, node in enumerate(nodes):
            move = node.move
            if ply >= CFG["min_ply"] and ply % CFG["every"] == 0 and board.legal_moves.count() > 1:
                me, op = (we, be) if board.turn == chess.WHITE else (be, we)
                r = res if board.turn == chess.WHITE else -res
                clk = before(ply)
                clk_opp = after[ply - 1] if ply >= 1 else (float(base) if base is not None else None)
                boards, meta = encode(board, hist, me, op, clk, r, move, ply, clock_oppo=clk_opp, base=base,
                                      inc=inc, opp_spent=used(ply - 1) if ply >= 1 else None, spent=used(ply),
                                      pool=CFG.get("pool", 0))
                b = band_of(me)
                if split == "train":
                    out["train"].setdefault(b, []).append((boards, meta))
                else:
                    leg = legal_indices(board)
                    if len(leg) <= MAX_LEGAL:
                        out["eval"].setdefault(b, []).append((boards, meta, leg))
            hist.append(board.copy(stack=False))
            hist = hist[-(HISTORY - 1):]
            board.push(move)
    return out


class ShardWriter:
    def __init__(self, out_dir: str, prefix: str, size: int, with_legal: bool, tag: str = "data"):
        self.out, self.prefix, self.size, self.with_legal, self.tag = out_dir, prefix, size, with_legal, tag
        self.boards, self.meta, self.legal, self.n_shards, self.total = [], [], [], 0, 0

    def add(self, boards, meta, legal=None):
        self.boards.append(boards)
        self.meta.append(meta)
        if self.with_legal:
            self.legal.append(legal + [-1] * (MAX_LEGAL - len(legal)))
        if len(self.boards) >= self.size:
            self.flush()

    def flush(self):
        if not self.boards:
            return
        arrays = {"boards": np.asarray(self.boards, dtype=np.int8), "meta": np.asarray(self.meta, dtype=np.int16)}
        if self.with_legal:
            arrays["legal"] = np.asarray(self.legal, dtype=np.int16)
        np.savez(os.path.join(self.out, f"{self.prefix}_{self.tag}_{self.n_shards:03d}.npz"), **arrays)
        self.total += len(self.boards)
        self.n_shards += 1
        self.boards, self.meta, self.legal = [], [], []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help=".pgn / .pgn.zst files, folders (searched recursively) or wildcards")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "own_model"))
    ap.add_argument("--per-band", type=int, default=1_000_000, help="max training positions per rating band")
    ap.add_argument("--eval-per-band", type=int, default=10_000)
    ap.add_argument("--eval-share", type=float, default=0.02, help="share of games kept for evaluation")
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--min-ply", type=int, default=6)
    ap.add_argument("--min-base", type=int, default=180, help="minimum base time in seconds (180 = skip bullet)")
    ap.add_argument("--shard-size", type=int, default=500_000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--max-games", type=int, default=0)
    ap.add_argument("--tag", default="data", help="name of this source (e.g. own, lichess): lets several "
                    "sources be converted separately into the same --out folder")
    ap.add_argument("--rating-offset", type=int, default=0, help="added to every rating in these files, to put "
                    "them on the same scale as the other sources (e.g. FIDE vs Lichess)")
    ap.add_argument("--default-tc", default="", help="time control for games without a TimeControl header, "
                    "e.g. 5400+30 for classical over-the-board games")
    ap.add_argument("--bands", default="", help="rating band edges, e.g. 0,1800,2000,2200,2300,2400,2500,2600,2700,3400 "
                    "for strong-player data (positions are balanced across these bands)")
    ap.add_argument("--rated-only", action="store_true", help="keep only games whose Event says 'Rated' (Lichess)")
    ap.add_argument("--otb-clocks", action="store_true", help="over-the-board relay clocks (Lichess broadcasts): "
                    "infer missing time controls, drop broken clocks, mark move-40 time additions unknown")
    ap.add_argument("--pool", choices=["lichess", "fide", "unknown"], default="",
                    help="which rating scale these games use (default: from --tag: lichess -> lichess, gm/online/broadcast -> fide)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.bands:
        BANDS[:] = [int(x) for x in args.bands.split(",")]
    idx_path0 = os.path.join(args.out, "index.json")
    if os.path.exists(idx_path0):          # every source in one folder must share the same bands
        prev = json.load(open(idx_path0, encoding="utf-8")).get("bands")
        if prev and prev != BANDS:
            sys.exit(f"{args.out} already uses bands {prev}; pass the same --bands or use another --out")
    nb = len(BANDS) - 1
    train_w = [ShardWriter(args.out, f"train_b{b}", args.shard_size, False, args.tag) for b in range(nb)]
    eval_w = [ShardWriter(args.out, f"eval_b{b}", args.shard_size, True, args.tag) for b in range(nb)]
    n_train, n_eval = [0] * nb, [0] * nb
    cfg = {"bands": list(BANDS), "min_base": args.min_base, "min_ply": args.min_ply, "every": args.every, "eval_share": args.eval_share,
           "default_tc": args.default_tc, "rating_offset": args.rating_offset, "rated_only": args.rated_only,
           "otb_clocks": args.otb_clocks,
           "pool": POOLS[args.pool] if args.pool else POOL_OF_SOURCE.get(args.tag, POOLS["unknown"])}
    t0, games = time.time(), 0
    with mp.Pool(args.workers, initializer=_init, initargs=(cfg,)) as pool:
        files = expand_inputs(args.inputs)
        print(f"{len(files)} PGN file(s): " + ", ".join(os.path.basename(f) for f in files[:5])
              + (" …" if len(files) > 5 else ""), flush=True)
        for res in pool.imap_unordered(process, game_chunks(files), chunksize=1):
            games += res["games"]
            for b, rows in res["train"].items():
                for boards, meta in rows:
                    if n_train[b] < args.per_band:
                        train_w[b].add(boards, meta)
                        n_train[b] += 1
            for b, rows in res["eval"].items():
                for boards, meta, leg in rows:
                    if n_eval[b] < args.eval_per_band:
                        eval_w[b].add(boards, meta, leg)
                        n_eval[b] += 1
            if games and games % 20000 < 500:
                rate = sum(n_train) / max(1e-9, time.time() - t0)
                print(f"{games:>9} games  train {sum(n_train):>10}  ({rate:,.0f} pos/s)  per band {n_train}", flush=True)
            done = all(n >= args.per_band for n in n_train) and all(n >= args.eval_per_band for n in n_eval)
            if done or (args.max_games and games >= args.max_games):
                pool.terminate()
                break
    for w in train_w + eval_w:
        w.flush()
    idx_path = os.path.join(args.out, "index.json")
    index = json.load(open(idx_path, encoding="utf-8")) if os.path.exists(idx_path) else {"sources": {}}
    index.update({"bands": BANDS, "history": HISTORY, "meta_fields": META,
                  "train_shards": sorted(f for f in os.listdir(args.out) if f.startswith("train_")),
                  "eval_shards": sorted(f for f in os.listdir(args.out) if f.startswith("eval_"))})
    index.setdefault("sources", {})[args.tag] = {"games": games, "train_per_band": n_train, "eval_per_band": n_eval,
                                                 "settings": vars(args), "seconds": round(time.time() - t0)}
    with open(idx_path, "w", encoding="utf-8") as fh:
        json.dump(index, fh, indent=1)
    print(f"done: {games} games, {sum(n_train)} training / {sum(n_eval)} eval positions in {round(time.time() - t0)}s")
    print(f"per band (train): {n_train}")


if __name__ == "__main__":
    main()
