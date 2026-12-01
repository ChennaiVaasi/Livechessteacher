"""Run one game through the mistake model: before every move, the predicted chance that the player makes an
inaccuracy / mistake / blunder (own model's policy x Stockfish on every legal move, with the real move history,
ratings and clocks), next to what the move actually cost.

    & $HOME\\.maia3-venv\\Scripts\\python -m own_model.game_mistakes game.pgn --out data\\own_model_v2\\game_x
      -> game_x.md (table) and game_x.html (chart + table)
"""
from __future__ import annotations

import argparse
import html
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import chess  # noqa: E402
import chess.pgn  # noqa: E402
import torch  # noqa: E402

from own_model import mistakes, serve  # noqa: E402
from own_model.model import n_params  # noqa: E402
from own_model.prepare_data import _time_control  # noqa: E402


def level_of(loss: float) -> str | None:
    lvl = None
    for name, cut in mistakes.LEVELS:
        if loss >= cut - 1e-9:
            lvl = name
    return lvl


def analyse_game(game, args) -> tuple[dict, list[dict]]:
    h = game.headers
    we, be = int(h.get("WhiteElo", 2000)), int(h.get("BlackElo", 2000))
    base, inc = _time_control(h.get("TimeControl", "") or args.default_tc)
    if base is None and args.default_tc:
        base, inc = _time_control(args.default_tc)
    inc = inc or 0
    nodes = [game] + list(game.mainline())
    an = mistakes.Analyzer(threads=1, hash_mb=64)
    rows = []
    try:
        for ply in range(len(nodes) - 1):
            board = nodes[ply].board()
            mover = board.turn
            me, op = (we, be) if mover == chess.WHITE else (be, we)
            clk = nodes[ply - 1].clock() if ply >= 2 else (float(base) if base else None)
            clk_o = nodes[ply].clock() if ply >= 1 else (float(base) if base else None)
            opp_spent = (nodes[ply - 2].clock() - clk_o + inc) if ply >= 3 and clk_o is not None \
                and nodes[ply - 2].clock() is not None else None
            moves = [n.move.uci() for n in nodes[1:ply + 1]]
            pol = serve.policy(None, moves, me, op, clk, clock_oppo=clk_o, base=base, inc=inc,
                               opp_spent=opp_spent, pool=args.pool)
            evals = an.all_moves(board, args.depth)
            r = mistakes.risk(board, pol["policy"], evals, top=3, elo=me, clock=clk, base=base)
            played = nodes[ply + 1].move
            best = max(evals.values())
            loss = mistakes.win_chance(best) - mistakes.win_chance(evals[played.uci()])
            lich = mistakes._observed(nodes[ply], nodes[ply + 1], mover)
            spent = (clk - nodes[ply + 1].clock() + inc) if clk is not None and nodes[ply + 1].clock() is not None else None
            rows.append({
                "ply": ply, "move_no": board.fullmove_number, "side": "White" if mover else "Black",
                "player": h.get("White") if mover else h.get("Black"), "rating": me,
                "san": board.san(played), "clock_before": clk, "spent": spent,
                "p_inaccuracy": r["p_inaccuracy"], "p_mistake": r["p_mistake"], "p_blunder": r["p_blunder"],
                "tension": r["tension"], "headline": r["headline"], "safe_moves": r["safe_moves"],
                "obvious": r["obvious_move"]["san"], "obvious_level": r["obvious_move"]["level"],
                "best": r["best_move"]["san"], "p_best": r["best_move"]["p_played"],
                "likely_errors": [f"{m['san']} {100 * m['p']:.0f}%" for m in r["likely_mistakes"] if m["p"] >= .02],
                "p_played": round(float(pol["policy"].get(played.uci(), 0.0)), 4),
                "pred_think_s": pol.get("think_time_by_move_s", {}).get(played.uci()),
                "loss": round(loss, 3), "actual": level_of(loss),
                "lichess_loss": None if lich is None else round(lich, 3),
                "lichess_actual": None if lich is None else level_of(lich),
                "eval_after_white_cp": round(evals[played.uci()] * (1 if mover else -1)),
            })
            print(f"{board.fullmove_number}{'.' if mover else '...'} {board.san(played):8} "
                  f"P(mistake) {r['p_mistake']:.2f}  actual {level_of(loss) or '-'}", flush=True)
    finally:
        an.close()
    info = {k: h.get(k, "") for k in ("Event", "Date", "Round", "White", "Black", "Result", "WhiteElo", "BlackElo",
                                       "TimeControl")}
    info.update(model=serve.STATE["name"], depth=args.depth, pool=args.pool)
    return info, rows


def summary(info, rows) -> list[str]:
    L = []
    for side, name in (("White", info["White"]), ("Black", info["Black"])):
        rs = [r for r in rows if r["side"] == side]
        exp_m = sum(r["p_mistake"] for r in rs)
        exp_b = sum(r["p_blunder"] for r in rs)
        exp_i = sum(r["p_inaccuracy"] for r in rs)
        act = {lv: sum(1 for r in rs if r["actual"] and [n for n, _ in mistakes.LEVELS].index(r["actual"]) >=
                       [n for n, _ in mistakes.LEVELS].index(lv)) for lv, _ in mistakes.LEVELS}
        L.append(f"| {name} ({side}, {rs[0]['rating'] if rs else ''}) | {len(rs)} | {exp_i:.1f} / {act['inaccuracy']} | "
                 f"{exp_m:.1f} / {act['mistake']} | {exp_b:.1f} / {act['blunder']} |")
    return L


def write_md(path, info, rows):
    L = [f"# {info['White']} – {info['Black']}, {info['Event']} {info['Date']} (round {info['Round']}), "
         f"{info['TimeControl']}, {info['Result']}", "",
         f"Model {info['model']} (ratings as {info['pool']}), Stockfish depth {info['depth']} on every legal move. "
         "Predicted = chance of at least that error on this move, before it is played. Actual = what the played move "
         "cost by the same Stockfish (Lichess cut-offs on lost winning chances: 0.1 / 0.2 / 0.3).", "",
         "## Expected vs actual errors", "",
         "| Player | Moves | Inaccuracy+ expected / actual | Mistake+ expected / actual | Blunder expected / actual |",
         "|---|---|---|---|---|"] + summary(info, rows) + ["",
         "## Move by move", "",
         "| Move | Played | Clock | Spent | Tension | P(inacc+) | P(mistake+) | P(blunder) | Best | Likely errors | Actual |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        mv = f"{r['move_no']}{'.' if r['side'] == 'White' else '...'}"
        clk = "" if r["clock_before"] is None else f"{int(r['clock_before']) // 60}:{int(r['clock_before']) % 60:02d}"
        sp = "" if r["spent"] is None else f"{r['spent']:.0f}s"
        act = (f"**{r['actual']}** (−{50 * r['loss']:.0f}%)" if r["actual"] else "")
        flag = " ⚠" if r["p_mistake"] >= .25 else ""
        ten = f"{r['tension']}/10 {r['headline']}" + (f" ({r['obvious']})" if r["headline"] == "Obvious move loses" else "")
        L.append(f"| {mv} | {r['san']} | {clk} | {sp} | {ten} | {r['p_inaccuracy']:.2f} | {r['p_mistake']:.2f}{flag} | "
                 f"{r['p_blunder']:.2f} | {r['best']} | {', '.join(r['likely_errors'])} | {act} |")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def write_html(path, info, rows):
    data = json.dumps(rows)
    title = html.escape(f"{info['White']} – {info['Black']}")
    sub = html.escape(f"{info['Event']}, {info['Date']}, round {info['Round']} · {info['TimeControl']} · {info['Result']}"
                      f" · model {info['model']}, Stockfish depth {info['depth']}")
    summ = "".join(f"<tr>{''.join('<td>' + html.escape(c.strip()) + '</td>' for c in line.strip('|').split('|'))}</tr>"
                   for line in summary(info, rows))
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Mistake Risk Game</title><style>
:root{{--bg:#f6f5f2;--panel:#fff;--ink:#1d1d1f;--muted:#6b6b70;--line:#e3e1dc;--w:#1c7ed6;--b:#7048e8;--inacc:#e6a700;--mist:#e8590c;--blun:#e03131}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{--bg:#18181a;--panel:#222225;--ink:#ececef;--muted:#9a9aa2;--line:#333338}}}}
:root[data-theme="dark"]{{--bg:#18181a;--panel:#222225;--ink:#ececef;--muted:#9a9aa2;--line:#333338}}
body{{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,"Segoe UI",sans-serif}}
.wrap{{max-width:1100px;margin:0 auto;padding:18px 16px 40px}} h1{{font-size:20px;margin:0}} .sub{{color:var(--muted);margin:2px 0 14px}}
.card{{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin-bottom:14px;overflow-x:auto}}
table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}} th,td{{text-align:left;padding:5px 8px;border-bottom:1px solid var(--line);white-space:nowrap}}
th{{color:var(--muted);font-weight:600;font-size:12px}} tr.hi td{{background:color-mix(in srgb,var(--mist) 10%,transparent)}}
.tag{{color:#fff;border-radius:4px;padding:1px 6px;font-size:11px}} .inaccuracy{{background:var(--inacc)}} .mistake{{background:var(--mist)}} .blunder{{background:var(--blun)}}
.legend span{{margin-right:14px;color:var(--muted);font-size:12px}} .sw{{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px;vertical-align:-1px}}
svg text{{fill:var(--muted);font-size:11px}} .bar:hover{{opacity:.75}} #tip{{min-height:20px;color:var(--muted);font-size:13px;margin-top:6px}}
</style></head><body><div class="wrap">
<h1>{title}</h1><div class="sub">{sub}</div>
<div class="card"><b>Expected vs actual errors</b> (expected = sum of the per-move probabilities)
<table><tr><th>Player</th><th>Moves</th><th>Inaccuracy+ exp / actual</th><th>Mistake+ exp / actual</th><th>Blunder exp / actual</th></tr>{summ}</table></div>
<div class="card"><b>Predicted chance of a mistake (or worse), move by move</b>
<div class="legend"><span><i class="sw" style="background:var(--w)"></i>White</span><span><i class="sw" style="background:var(--b)"></i>Black</span>
<span><i class="sw" style="background:var(--inacc)"></i>actual inaccuracy</span><span><i class="sw" style="background:var(--mist)"></i>mistake</span><span><i class="sw" style="background:var(--blun)"></i>blunder</span>
<span>— dashed: clock left (right axis)</span></div>
<svg id="chart" viewBox="0 0 1000 300" width="100%" role="img" aria-label="Predicted mistake chance per move"></svg><div id="tip">Hover a bar for the move.</div></div>
<div class="card"><b>Move by move</b><table id="tbl"></table></div>
</div><script>
const rows={data};
const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const W=1000,H=300,L=40,R=50,T=10,B=30,n=rows.length,bw=(W-L-R)/n;
const maxClk=Math.max(1,...rows.map(r=>r.clock_before||0));
let s='';
for(const t of [0,.25,.5,.75,1]){{const y=T+(H-T-B)*(1-t);s+=`<line x1="${{L}}" x2="${{W-R}}" y1="${{y}}" y2="${{y}}" stroke="${{css('--line')}}"/><text x="${{L-6}}" y="${{y+4}}" text-anchor="end">${{t*100}}%</text>`;}}
const lv={{inaccuracy:css('--inacc'),mistake:css('--mist'),blunder:css('--blun')}};
let pw='',pb='';
rows.forEach((r,i)=>{{const x=L+i*bw,h=(H-T-B)*r.p_mistake,y=H-B-h;
 s+=`<rect class="bar" data-i="${{i}}" x="${{x+.5}}" y="${{y}}" width="${{Math.max(1,bw-1)}}" height="${{Math.max(.5,h)}}" fill="${{r.side==='White'?css('--w'):css('--b')}}"/>`;
 if(r.actual) s+=`<circle cx="${{x+bw/2}}" cy="${{T+6}}" r="${{r.actual==='blunder'?6:r.actual==='mistake'?5:3.5}}" fill="${{lv[r.actual]}}"/><line x1="${{x+bw/2}}" x2="${{x+bw/2}}" y1="${{T+6}}" y2="${{H-B}}" stroke="${{lv[r.actual]}}" stroke-opacity=".35"/>`;
 if(r.clock_before!=null){{const cy=T+(H-T-B)*(1-r.clock_before/maxClk);(r.side==='White'?(pw+=`${{x+bw/2}},${{cy}} `):(pb+=`${{x+bw/2}},${{cy}} `));}}
 if(r.side==='White'&&r.move_no%5===0) s+=`<text x="${{x+bw/2}}" y="${{H-B+16}}" text-anchor="middle">${{r.move_no}}</text>`;
}});
s+=`<polyline points="${{pw}}" fill="none" stroke="${{css('--w')}}" stroke-dasharray="4 3" stroke-width="1.5"/><polyline points="${{pb}}" fill="none" stroke="${{css('--b')}}" stroke-dasharray="4 3" stroke-width="1.5"/>`;
s+=`<text x="${{W-R+6}}" y="${{T+8}}">${{Math.round(maxClk/60)}} min</text><text x="${{W-R+6}}" y="${{H-B}}">0</text><text x="${{L}}" y="${{H-4}}">move</text>`;
const svg=document.getElementById('chart');svg.innerHTML=s;
const fmt=c=>c==null?'':`${{Math.floor(c/60)}}:${{String(Math.round(c%60)).padStart(2,'0')}}`;
svg.addEventListener('mousemove',e=>{{const i=e.target.dataset&&e.target.dataset.i;if(i==null)return;const r=rows[i];
 document.getElementById('tip').textContent=`${{r.move_no}}${{r.side==='White'?'.':'...'}} ${{r.san}} (${{r.player}}) · tension ${{r.tension}}/10 ${{r.headline}} · P(mistake+) ${{(100*r.p_mistake).toFixed(0)}}% · clock ${{fmt(r.clock_before)}} · best ${{r.best}} · actual: ${{r.actual||'fine'}}`;}});
let t='<tr><th>Move</th><th>Played</th><th>Clock</th><th>Spent</th><th>Tension</th><th>P(inacc+)</th><th>P(mistake+)</th><th>P(blunder)</th><th>Best</th><th>Likely errors</th><th>Actual</th></tr>';
for(const r of rows){{t+=`<tr class="${{r.p_mistake>=.25||r.actual==='mistake'||r.actual==='blunder'?'hi':''}}"><td>${{r.move_no}}${{r.side==='White'?'.':'...'}}</td><td><b>${{r.san}}</b></td><td>${{fmt(r.clock_before)}}</td><td>${{r.spent==null?'':Math.round(r.spent)+'s'}}</td><td><b style="color:${{r.tension>=7?css('--blun'):r.tension>=4?css('--mist'):css('--muted')}}">${{r.tension}}/10</b> ${{r.headline}}${{r.headline==='Obvious move loses'?' ('+r.obvious+')':''}}</td>
<td>${{(100*r.p_inaccuracy).toFixed(0)}}%</td><td>${{(100*r.p_mistake).toFixed(0)}}%</td><td>${{(100*r.p_blunder).toFixed(0)}}%</td><td>${{r.best}}</td><td>${{r.likely_errors.join(', ')}}</td>
<td>${{r.actual?`<span class="tag ${{r.actual}}">${{r.actual}}</span> −${{(50*r.loss).toFixed(0)}}%`:''}}</td></tr>`;}}
document.getElementById('tbl').innerHTML=t;
</script></body></html>"""
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(page)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pgn")
    ap.add_argument("--game", type=int, default=0, help="index of the game in the file")
    ap.add_argument("--checkpoint", default=os.path.join(ROOT, "data", "own_model_v3", "checkpoints", "best.pt"))
    ap.add_argument("--pool", default="fide", help="rating scale of the PGN's ratings: fide | lichess")
    ap.add_argument("--default-tc", default="", help="time control if the PGN has none, e.g. 5400+30")
    ap.add_argument("--depth", type=int, default=14)
    ap.add_argument("--out", required=True, help="output path without extension")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, name, ev = serve.load(args.checkpoint, dev)
    serve.STATE.update(model=model, device=torch.device(dev), name=name, params=n_params(model), eval=ev)
    with open(args.pgn, encoding="utf-8") as fh:
        for _ in range(args.game):
            chess.pgn.skip_game(fh)
        game = chess.pgn.read_game(fh)
    info, rows = analyse_game(game, args)
    write_md(args.out + ".md", info, rows)
    write_html(args.out + ".html", info, rows)
    with open(args.out + ".json", "w", encoding="utf-8") as fh:
        json.dump({"info": info, "rows": rows}, fh)
    print("\n".join(summary(info, rows)))


if __name__ == "__main__":
    main()
