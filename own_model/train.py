"""Train the human-move network on shards from prepare_data.py (GPU if available).

    & $HOME\\.maia3-venv\\Scripts\\python -m own_model.train --data data\\own_model --steps 200000

* Batches mix rating bands by sqrt(band size) (or equally with --band-weighting balanced), so thin
  bands get extra weight without being memorised.
* Loss = cross-entropy on the move played + 0.5 x cross-entropy on the game result
  + 0.2 x Huber loss on log(1 + seconds spent on the move) where %clk times exist.
* Every --eval-every steps: per band, on held-out games, with illegal moves masked:
  log-loss of the played move, top-1 accuracy (the model's favourite = the human's move).
* Keeps checkpoints/last.pt and checkpoints/best.pt (best held-out log-loss) and a report.
* --resume continues from last.pt.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from own_model.encoding import META, M, POOL_OF_SOURCE, POOL_UNKNOWN  # noqa: E402
from own_model.model import HumanMoveNet, n_params  # noqa: E402


def load(data_dir: str, prefix: str):
    """{band: (boards int8 [N,H,64], meta int16 [N,META], legal int16 [N,128] | None)}
    Shards written before the "pool" meta field existed get it from their source tag (POOL_OF_SOURCE)."""
    out = {}
    for path in sorted(glob.glob(os.path.join(data_dir, f"{prefix}_b*_*.npz"))):
        name = os.path.basename(path).split("_")
        b, source = int(name[1][1:]), name[2]
        z = np.load(path)
        meta = z["meta"]
        if meta.shape[1] < META:
            col = np.full((len(meta), META - meta.shape[1]), POOL_OF_SOURCE.get(source, POOL_UNKNOWN), dtype=meta.dtype)
            meta = np.concatenate([meta, col], 1)
        parts = out.setdefault(b, [[], [], []])
        parts[0].append(z["boards"])
        parts[1].append(meta)
        parts[2].append(z["legal"] if "legal" in z else None)
    res = {}
    for b, (bo, me, le) in out.items():
        res[b] = (torch.from_numpy(np.concatenate(bo)), torch.from_numpy(np.concatenate(me)),
                  torch.from_numpy(np.concatenate(le)) if le[0] is not None else None)
    return res


def legal_mask(lg: torch.Tensor, n_moves: int) -> torch.Tensor:
    """0 for legal move slots, -inf elsewhere. lg = [B, K] legal indices padded with -1."""
    idx = torch.where(lg >= 0, lg, torch.full_like(lg, n_moves))      # padding -> a spare column
    mask = torch.full((lg.shape[0], n_moves + 1), float("-inf"), device=lg.device)
    mask.scatter_(1, idx, 0.0)
    return mask[:, :n_moves]


def think_at_move(think: torch.Tensor, meta: torch.Tensor) -> torch.Tensor:
    """Predicted log(1 + seconds) for the move actually played."""
    return think.float().gather(1, meta[:, M["move"]].long().clamp(min=0)[:, None]).squeeze(1)


def think_loss(think: torch.Tensor, meta: torch.Tensor) -> torch.Tensor:
    """Huber loss on log(1 + seconds spent) for the played move, only where %clk timestamps exist.
    Positions without timestamps contribute nothing here but still train the move and result heads."""
    spent = meta[:, M["spent"]].float()
    known = spent >= 0
    if not known.any():
        return think.sum() * 0.0
    return F.smooth_l1_loss(think_at_move(think, meta)[known], torch.log1p(spent[known]))


def result_class(meta):
    return (meta[:, M["result"]].long() + 1).clamp(0, 2)           # loss 0, draw 1, win 2


@torch.no_grad()
def evaluate(model, ev, device, bands, batch=2048):
    model.eval()
    rows, tot_nll, tot_n = [], 0.0, 0
    pool_stats: dict = {}                      # (band, pool) -> [nll, hits, n]
    for b in sorted(ev):
        boards, meta, legal = ev[b]
        nll, hits, n = 0.0, 0, len(boards)
        t_abs, t_log, t_n = 0.0, 0.0, 0
        for i in range(0, n, batch):
            bo, me = boards[i:i + batch].to(device), meta[i:i + batch].to(device)
            lg = legal[i:i + batch].to(device).long()
            logits, _, think = model(bo, me)
            logits = logits.float() + legal_mask(lg, logits.shape[1])
            spent = me[:, M["spent"]].float()
            known = spent >= 0
            if known.any():   # think-time error for the played move, in seconds and in log space
                tm = think_at_move(think, me)[known]
                t_abs += float((torch.expm1(tm).clamp(min=0) - spent[known]).abs().sum())
                t_log += float((tm - torch.log1p(spent[known])).abs().sum())
                t_n += int(known.sum())
            y = me[:, M["move"]].long()
            lp = torch.log_softmax(logits, 1)
            pos_nll = -lp.gather(1, y[:, None]).squeeze(1)
            pos_hit = (logits.argmax(1) == y)
            nll += float(pos_nll.sum())
            hits += int(pos_hit.sum())
            for p in me[:, M["pool"]].unique().tolist():
                k = me[:, M["pool"]] == p
                s = pool_stats.setdefault((b, int(p)), [0.0, 0, 0])
                s[0] += float(pos_nll[k].sum()); s[1] += int(pos_hit[k].sum()); s[2] += int(k.sum())
        rows.append({"band": f"{bands[b]}-{bands[b + 1]}", "n": n, "log_loss": round(nll / max(1, n), 4),
                     "top1": round(hits / max(1, n), 4),
                     "think_mae_s": round(t_abs / t_n, 2) if t_n else None,
                     "think_log_mae": round(t_log / t_n, 3) if t_n else None})
        tot_nll += nll
        tot_n += n
    model.train()
    names = {0: "unknown", 1: "lichess", 2: "fide"}
    by_pool = [{"band": f"{bands[b]}-{bands[b + 1]}", "pool": names.get(p, str(p)), "n": s[2],
                "log_loss": round(s[0] / s[2], 4), "top1": round(s[1] / s[2], 4)}
               for (b, p), s in sorted(pool_stats.items()) if s[2]]
    return {"bands": rows, "by_pool": by_pool, "log_loss": round(tot_nll / max(1, tot_n), 4),
            "top1": round(sum(r["top1"] * r["n"] for r in rows) / max(1, tot_n), 4)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "own_model"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "own_model", "checkpoints"))
    ap.add_argument("--channels", type=int, default=128)
    ap.add_argument("--blocks", type=int, default=10)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--value-weight", type=float, default=0.5)
    ap.add_argument("--band-weighting", choices=["sqrt", "balanced"], default="sqrt",
                    help="how many positions each rating band contributes to a batch")
    ap.add_argument("--time-weight", type=float, default=0.2, help="weight of the think-time loss")
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--name", default="circlechess-human-v1")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--pool", action="store_true", help="rating-pool input (Lichess vs FIDE ratings), from shard source tags")
    ap.add_argument("--pool-dropout", type=float, default=0.1, help="share of training positions shown with pool unknown")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    index = json.load(open(os.path.join(args.data, "index.json"), encoding="utf-8"))
    bands = index["bands"]
    print("loading shards…", flush=True)
    tr, ev = load(args.data, "train"), load(args.data, "eval")
    tr_bands = [b for b in sorted(tr) if len(tr[b][0])]
    print(f"train positions per band: {[len(tr[b][0]) for b in tr_bands]}; eval: {[len(ev[b][0]) for b in sorted(ev)]}")
    dev = torch.device(args.device)
    model = HumanMoveNet(args.channels, args.blocks, pool=args.pool).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    step, best = 0, float("inf")
    last = os.path.join(args.out, "last.pt")
    if args.resume and os.path.exists(last):
        ck = torch.load(last, map_location=dev)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, best = ck["step"], ck.get("best", best)
        print(f"resumed at step {step}")
    print(f"model {n_params(model) / 1e6:.1f}M parameters on {dev}", flush=True)
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    log_path = os.path.join(args.out, "metrics.jsonl")
    g = torch.Generator().manual_seed(step)
    t0, run_loss = time.time(), 0.0
    # positions per band in each batch: "balanced" = equal; "sqrt" = proportional to sqrt(band size), so a
    # thin band (few games) gets extra weight without being repeated until the model memorises it
    sizes = {b: len(tr[b][0]) for b in tr_bands}
    if args.band_weighting == "sqrt":
        w = {b: sizes[b] ** 0.5 for b in tr_bands}
    else:
        w = {b: 1.0 for b in tr_bands}
    tot = sum(w.values())
    per_band = {b: max(1, round(args.batch * w[b] / tot)) for b in tr_bands}
    print("positions per band in each batch: " + ", ".join(f"{bands[b]}-{bands[b + 1]}: {per_band[b]}" for b in tr_bands), flush=True)
    while step < args.steps:
        bo, me = [], []
        for b in tr_bands:
            idx = torch.randint(sizes[b], (per_band[b],), generator=g)
            bo.append(tr[b][0][idx])
            me.append(tr[b][1][idx])
        bo, me = torch.cat(bo).to(dev, non_blocking=True), torch.cat(me).to(dev, non_blocking=True)
        if args.pool and args.pool_dropout > 0:   # sometimes hide the pool, so "unknown" also works at use time
            hide = torch.rand(me.shape[0], device=dev) < args.pool_dropout
            me[hide, M["pool"]] = POOL_UNKNOWN
        lr = args.lr * min(1.0, (step + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / args.steps)))
        for grp in opt.param_groups:
            grp["lr"] = lr
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
            logits, value, think = model(bo, me)
            loss = F.cross_entropy(logits.float(), me[:, M["move"]].long()) + \
                args.value_weight * F.cross_entropy(value.float(), result_class(me)) + \
                args.time_weight * think_loss(think, me)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        run_loss += float(loss.detach())
        if step % 100 == 0:
            rate = 100 * args.batch / (time.time() - t0)
            print(f"step {step:>7}  loss {run_loss / 100:.3f}  lr {lr:.2e}  {rate:,.0f} pos/s", flush=True)
            t0, run_loss = time.time(), 0.0
        if step % args.eval_every == 0 or step == args.steps:
            m = evaluate(model, ev, dev, bands)
            m["step"] = step
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(m) + "\n")
            print(f"  eval: log-loss {m['log_loss']}  top-1 {m['top1']}  "
                  + "  ".join(f"{r['band']}:{r['top1']}" for r in m["bands"]), flush=True)
            ck = {"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "best": best,
                  "config": model.config, "name": args.name, "eval": m, "bands": bands}
            if m["log_loss"] < best:
                best = ck["best"] = m["log_loss"]
                torch.save({k: v for k, v in ck.items() if k != "opt"}, os.path.join(args.out, "best.pt"))
            torch.save(ck, last)
            write_report(args.out, m, args, n_params(model))


def write_report(out_dir, m, args, params):
    lines = [f"# {args.name}: training report", "",
             f"Step {m['step']} of {args.steps}; {params / 1e6:.1f}M parameters "
             f"({args.blocks} blocks × {args.channels} channels).", "",
             f"Held-out (illegal moves masked): log-loss **{m['log_loss']}**, top-1 **{m['top1']}**", "",
             "| Rating band | Positions | Log-loss | Top-1 | Think-time error (s) | Think-time error (log) |",
             "|---|---|---|---|---|---|"]
    for r in m["bands"]:
        mae = r["think_mae_s"] if r["think_mae_s"] is not None else "—"
        lmae = r["think_log_mae"] if r["think_log_mae"] is not None else "—"
        lines.append(f"| {r['band']} | {r['n']} | {r['log_loss']} | {r['top1']} | {mae} | {lmae} |")
    if m.get("by_pool"):
        lines += ["", "By rating pool (Lichess online vs FIDE over-the-board ratings):", "",
                  "| Rating band | Pool | Positions | Log-loss | Top-1 |", "|---|---|---|---|---|"]
        lines += [f"| {r['band']} | {r['pool']} | {r['n']} | {r['log_loss']} | {r['top1']} |" for r in m["by_pool"]]
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
