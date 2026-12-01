"""Scorecard: compare checkpoints on exactly the same held-out positions (champion vs challenger).

    & $HOME\\.maia3-venv\\Scripts\\python -m own_model.scorecard --data data\\own_model_v3 `
        --model v2=data\\own_model_v2\\checkpoints\\best.pt --model v3=data\\own_model_v3\\checkpoints\\best.pt `
        --flagged own_model\\flagged_positions.json --out data\\own_model_v3\\scorecard.md

Reports, for every model:
* move prediction per rating band and per source (log-loss, top-1, top-3), on the eval shards of --data;
* think time per time control on positions with clock data: typical predicted vs real seconds (median),
  their ratio, and the error in log space;
* flagged positions (moves people questioned): probability and rank of the move actually played.
Models trained with the rating-pool input get the pool of each shard's source (lichess -> Lichess, others FIDE).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import chess  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from own_model import serve  # noqa: E402
from own_model.encoding import META, M, POOL_OF_SOURCE, POOL_UNKNOWN, move_index  # noqa: E402
from own_model.train import legal_mask, think_at_move  # noqa: E402

TC_CLASSES = [("blitz <10m", 0, 600), ("rapid 10-29m", 600, 1800), ("30-59m", 1800, 3600), ("classical 60m+", 3600, 10 ** 6)]


def load_eval(data_dir: str):
    """[(band, source, boards, meta, legal)] with the pool column filled from the source tag."""
    out = []
    for path in sorted(glob.glob(os.path.join(data_dir, "eval_b*_*.npz"))):
        name = os.path.basename(path).split("_")
        b, src = int(name[1][1:]), name[2]
        z = np.load(path)
        meta = z["meta"]
        if meta.shape[1] < META:
            meta = np.concatenate([meta, np.full((len(meta), META - meta.shape[1]),
                                                 POOL_OF_SOURCE.get(src, POOL_UNKNOWN), dtype=meta.dtype)], 1)
        out.append((b, src, z["boards"], meta, z["legal"]))
    return out


@torch.no_grad()
def score(model, shards, dev, batch=4096):
    """Per (band, source): [nll, top1, top3, n]; per TC class: lists of (pred_s, real_s)."""
    moves, times = {}, {c[0]: ([], []) for c in TC_CLASSES}
    for b, src, bo_all, me_all, lg_all in shards:
        acc = moves.setdefault((b, src), [0.0, 0, 0, 0])
        for i in range(0, len(bo_all), batch):
            bo = torch.from_numpy(bo_all[i:i + batch]).to(dev)
            me = torch.from_numpy(me_all[i:i + batch]).to(dev)
            lg = torch.from_numpy(lg_all[i:i + batch]).to(dev).long()
            logits, _, think = model(bo, me)
            logits = logits.float() + legal_mask(lg, logits.shape[1])
            y = me[:, M["move"]].long()
            acc[0] += float(-torch.log_softmax(logits, 1).gather(1, y[:, None]).sum())
            top = logits.topk(3, 1).indices
            acc[1] += int((top[:, 0] == y).sum())
            acc[2] += int((top == y[:, None]).any(1).sum())
            acc[3] += len(y)
            spent = me[:, M["spent"]].float()
            known = spent >= 0
            if known.any():
                pred = torch.expm1(think_at_move(think, me)).clamp(min=0)[known].cpu().numpy()
                real = spent[known].cpu().numpy()
                base = me[:, M["base"]][known].cpu().numpy()
                for name, lo, hi in TC_CLASSES:
                    k = (base >= lo) & (base < hi)
                    times[name][0].append(pred[k])
                    times[name][1].append(real[k])
    return moves, {k: (np.concatenate(p) if p else np.array([]), np.concatenate(r) if r else np.array([]))
                   for k, (p, r) in times.items()}


def flagged_scores(path: str):
    """Probability and rank of the played move in each flagged position, for the model loaded in serve.STATE."""
    rows = []
    for f in json.load(open(path, encoding="utf-8")):
        board = chess.Board(f["fen"])
        base, inc = f.get("base", 600), f.get("inc", 0)
        clk = serve.typical_clock(base, inc, f["fen"])
        res = serve.policy(f["fen"], [], f["elo"], f.get("elo_oppo", f["elo"]), clk, clock_oppo=clk, base=base,
                           inc=inc, pool=f.get("pool", "fide"))
        pol = res["policy"]
        played = board.parse_san(f["played"]).uci()
        ranked = sorted(pol, key=lambda u: -pol[u])
        rows.append({"name": f.get("name", f["fen"][:20]), "played": f["played"], "p": pol.get(played, 0.0),
                     "rank": ranked.index(played) + 1 if played in pol else None,
                     "top": board.san(chess.Move.from_uci(ranked[0])), "top_p": pol[ranked[0]],
                     "think": res.get("think_time_by_move_s", {}).get(played)})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="dataset folder whose eval shards are used")
    ap.add_argument("--model", action="append", required=True, help="name=path/to/best.pt (repeat)")
    ap.add_argument("--flagged", default=os.path.join(ROOT, "own_model", "flagged_positions.json"))
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    dev = torch.device(args.device)
    bands = json.load(open(os.path.join(args.data, "index.json"), encoding="utf-8"))["bands"]
    shards = load_eval(args.data)
    results = {}
    for spec in args.model:
        name, path = spec.split("=", 1)
        model, mname, ev = serve.load(path, args.device)
        serve.STATE.update(model=model, device=dev, name=mname, eval=ev, default_pool="fide")
        mv, tm = score(model, shards, dev)
        fl = flagged_scores(args.flagged) if os.path.exists(args.flagged) else []
        results[name] = (mv, tm, fl, bool(model.config.get("pool")))
        print(f"scored {name} ({mname})", flush=True)
    names = list(results)
    L = [f"# Scorecard: {' vs '.join(names)}", "",
         f"Same held-out positions for every model (eval shards of `{args.data}`). Lower log-loss is better.", ""]
    # move prediction per band, all sources pooled
    L += ["## Move prediction per rating band", "",
          "| Band | Positions | " + " | ".join(f"{n} log-loss | {n} top-1 | {n} top-3" for n in names) + " |",
          "|---|---|" + "---|---|---|" * len(names)]
    for b in sorted({k[0] for k in results[names[0]][0]}):
        cells, n_pos = [], 0
        for n in names:
            acc = [sum(v[i] for (bb, _), v in results[n][0].items() if bb == b) for i in range(4)]
            n_pos = acc[3]
            cells.append(f"{acc[0] / acc[3]:.3f} | {acc[1] / acc[3]:.3f} | {acc[2] / acc[3]:.3f}")
        L.append(f"| {bands[b]}-{bands[b + 1]} | {n_pos} | " + " | ".join(cells) + " |")
    # per source
    L += ["", "## Move prediction per source (all bands)", "",
          "| Source | Positions | " + " | ".join(f"{n} log-loss | {n} top-1" for n in names) + " |",
          "|---|---|" + "---|---|" * len(names)]
    for src in sorted({k[1] for k in results[names[0]][0]}):
        cells, n_pos = [], 0
        for n in names:
            acc = [sum(v[i] for (_, s), v in results[n][0].items() if s == src) for i in range(4)]
            n_pos = acc[3]
            cells.append(f"{acc[0] / acc[3]:.3f} | {acc[1] / acc[3]:.3f}")
        L.append(f"| {src} | {n_pos} | " + " | ".join(cells) + " |")
    # high bands per source
    L += ["", "## 2400+ by source", "", "| Band | Source | Positions | " + " | ".join(f"{n} log-loss" for n in names) + " |",
          "|---|---|---|" + "---|" * len(names)]
    for (b, src) in sorted(k for k in results[names[0]][0] if bands[k[0]] >= 2400):
        v0 = results[names[0]][0][(b, src)]
        L.append(f"| {bands[b]}-{bands[b + 1]} | {src} | {v0[3]} | "
                 + " | ".join(f"{results[n][0][(b, src)][0] / results[n][0][(b, src)][3]:.3f}" for n in names) + " |")
    # think time
    L += ["", "## Think time per time control (positions with clock data)", "",
          "Typical = median. Ratio = typical predicted / typical real (1.00 is right). Log error = mean |log(1+pred) - log(1+real)|.", "",
          "| Time control | Positions | Real typical (s) | " + " | ".join(f"{n} typical (s) | {n} ratio | {n} log error" for n in names) + " |",
          "|---|---|---|" + "---|---|---|" * len(names)]
    for name, _, _ in TC_CLASSES:
        real = results[names[0]][1][name][1]
        if len(real) < 50:
            L.append(f"| {name} | {len(real)} | too few | " + " | ".join("— | — | —" for _ in names) + " |")
            continue
        cells = []
        for n in names:
            p, r = results[n][1][name]
            cells.append(f"{np.median(p):.1f} | {np.median(p) / max(np.median(r), 1e-9):.2f} | "
                         f"{np.mean(np.abs(np.log1p(p) - np.log1p(r))):.3f}")
        L.append(f"| {name} | {len(real)} | {np.median(real):.1f} | " + " | ".join(cells) + " |")
    # flagged
    if results[names[0]][2]:
        L += ["", "## Flagged positions (move actually played)", "",
              "| Position | Played | " + " | ".join(f"{n} p(played) | {n} rank | {n} top choice" for n in names) + " |",
              "|---|---|" + "---|---|---|" * len(names)]
        for i, row in enumerate(results[names[0]][2]):
            cells = []
            for n in names:
                r = results[n][2][i]
                cells.append(f"{100 * r['p']:.1f}% | {r['rank']} | {r['top']} {100 * r['top_p']:.0f}%")
            L.append(f"| {row['name']} | {row['played']} | " + " | ".join(cells) + " |")
    text = "\n".join(L) + "\n"
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)


if __name__ == "__main__":
    main()
