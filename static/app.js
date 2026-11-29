/* Chess Lab — front end for the CircleChess Teacher Engine API. No build step. */
const START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
const DEFAULT_FEN = "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 w - - 5 8";
const GLYPH = { k: "♚", q: "♛", r: "♜", b: "♝", n: "♞", p: "♟" };
const FILES = "abcdefgh";
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const pct = (x) => (x == null ? "—" : `${Math.round(x * 100)}%`);

const state = { fen: DEFAULT_FEN, history: [], flipped: false, overlays: {}, selected: null, editPiece: null, lastCompose: null, heat: null };

/* ---------------------------------------------------------------- API */
async function api(path, body) {
  const res = await fetch(path, body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || data.error || res.statusText);
  return data;
}
function toast(msg) {
  const t = $("#toast"); t.textContent = msg; t.classList.remove("hidden");
  clearTimeout(toast._t); toast._t = setTimeout(() => t.classList.add("hidden"), 3500);
}
async function busy(btn, out, fn) {
  btn.disabled = true;
  if (out) out.innerHTML = `<p class="muted"><span class="spinner"></span>Working…</p>`;
  try { await fn(); } catch (e) { if (out) out.innerHTML = `<div class="flag">${esc(e.message)}</div>`; else toast(e.message); }
  finally { btn.disabled = false; }
}

/* ---------------------------------------------------------------- board rendering */
function parseFen(fen) {
  const rows = fen.split(" ")[0].split("/");
  const sq = {};
  rows.forEach((row, ri) => {
    let f = 0;
    for (const ch of row) {
      if (/\d/.test(ch)) f += +ch;
      else { sq[FILES[f] + (8 - ri)] = ch; f++; }
    }
  });
  return sq;
}
function toFen(squares, rest) {
  let out = [];
  for (let r = 8; r >= 1; r--) {
    let row = "", e = 0;
    for (let f = 0; f < 8; f++) {
      const p = squares[FILES[f] + r];
      if (p) { if (e) { row += e; e = 0; } row += p; } else e++;
    }
    if (e) row += e;
    out.push(row);
  }
  return out.join("/") + " " + rest;
}
function xy(sq, flipped) {
  const f = FILES.indexOf(sq[0]), r = +sq[1];
  return flipped ? [7 - f, r - 1] : [f, 8 - r];
}
const ARROW_COLORS = { good: "var(--good)", bad: "var(--bad)", move: "var(--info)", plan: "var(--warn)" };

function boardSVG(fen, o = {}) {
  const flipped = !!o.flipped, sq = parseFen(fen);
  let s = `<svg viewBox="0 0 8 8" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Chess position">`;
  s += `<defs>${Object.entries(ARROW_COLORS).map(([k, c]) =>
    `<marker id="ah-${k}${o.idp || ""}" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="2.6" markerHeight="2.6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="${c}"/></marker>`).join("")}</defs>`;
  for (let r = 0; r < 8; r++) for (let f = 0; f < 8; f++) {
    const light = (r + f) % 2 === 0;
    const name = flipped ? FILES[7 - f] + (r + 1) : FILES[f] + (8 - r);
    s += `<rect x="${f}" y="${r}" width="1" height="1" fill="var(${light ? "--light-sq" : "--dark-sq"})" data-sq="${name}"/>`;
  }
  if (o.heat) {
    for (let i = 0; i < 64; i++) {
      const v = o.heat[i]; if (!v) continue;
      const name = FILES[i % 8] + (Math.floor(i / 8) + 1);
      const [x, y] = xy(name, flipped);
      const a = Math.min(0.62, 0.16 * Math.abs(v));
      s += `<rect x="${x}" y="${y}" width="1" height="1" fill="rgba(var(${v > 0 ? "--heat-w" : "--heat-b"}),${a})" pointer-events="none"/>`;
    }
  }
  for (const h of o.highlight || []) {
    const [x, y] = xy(h, flipped);
    s += `<rect x="${x + 0.04}" y="${y + 0.04}" width="0.92" height="0.92" fill="none" stroke="var(--warn)" stroke-width="0.07" pointer-events="none"/>`;
  }
  for (const d of o.dots || []) {
    const [x, y] = xy(d, flipped);
    s += `<circle cx="${x + 0.5}" cy="${y + 0.5}" r="0.14" fill="var(--accent)" opacity=".75" pointer-events="none"/>`;
  }
  if (o.selected) { const [x, y] = xy(o.selected, flipped); s += `<rect x="${x}" y="${y}" width="1" height="1" fill="rgba(255,220,0,.4)" pointer-events="none"/>`; }
  if (o.coords !== false) {
    for (let i = 0; i < 8; i++) {
      const file = flipped ? FILES[7 - i] : FILES[i], rank = flipped ? i + 1 : 8 - i;
      s += `<text x="${i + 0.94}" y="7.95" font-size="0.2" text-anchor="end" fill="rgba(0,0,0,.5)" pointer-events="none">${file}</text>`;
      s += `<text x="0.05" y="${i + 0.22}" font-size="0.2" fill="rgba(0,0,0,.5)" pointer-events="none">${rank}</text>`;
    }
  }
  for (const [name, p] of Object.entries(sq)) {
    const [x, y] = xy(name, flipped);
    const white = p === p.toUpperCase();
    s += `<text x="${x + 0.5}" y="${y + 0.56}" font-size="0.84" text-anchor="middle" dominant-baseline="middle"
      font-family="'Segoe UI Symbol','DejaVu Sans','Noto Sans Symbols2',serif"
      fill="${white ? "#fbfaf6" : "#1b1b1b"}" stroke="${white ? "#222" : "#000"}" stroke-width="${white ? 0.06 : 0.035}"
      paint-order="stroke" stroke-linejoin="round"
      pointer-events="none">${GLYPH[p.toLowerCase()]}︎</text>`;
  }
  for (const [from, to, kind] of o.arrows || []) {
    const [x1, y1] = xy(from, flipped), [x2, y2] = xy(to, flipped);
    const dx = x2 - x1, dy = y2 - y1, len = Math.hypot(dx, dy) || 1, sh = 0.32;
    s += `<line x1="${x1 + 0.5}" y1="${y1 + 0.5}" x2="${x2 + 0.5 - (dx / len) * sh}" y2="${y2 + 0.5 - (dy / len) * sh}"
      stroke="${ARROW_COLORS[kind] || ARROW_COLORS.move}" stroke-width="0.15" stroke-linecap="round" opacity=".85"
      marker-end="url(#ah-${ARROW_COLORS[kind] ? kind : "move"}${o.idp || ""})" pointer-events="none"/>`;
  }
  return s + "</svg>";
}
function mini(fen, o = {}) { return `<div class="mini">${boardSVG(fen, { coords: false, idp: Math.random().toString(36).slice(2, 7), ...o })}</div>`; }

function render() {
  const o = { ...state.overlays, flipped: state.flipped, selected: state.selected };
  if ($("#tg-heat").checked && state.heat) o.heat = state.heat;
  $("#board").innerHTML = boardSVG(state.fen, o);
  $("#fen").value = state.fen;
}
function setPosition(fen, { push = true, overlays = {} } = {}) {
  if (push && fen !== state.fen) state.history.push(state.fen);
  state.fen = fen; state.overlays = overlays; state.selected = null; state.heat = null;
  render();
  if ($("#tg-heat").checked) loadHeat();
  if (window.onPositionChange) window.onPositionChange(fen);
}
async function loadHeat() {
  try { const f = await api("/features", { fen: state.fen }); state.heat = f.control.heat; render(); } catch (e) { /* ignore */ }
}
function setOverlays(o) { state.overlays = o; render(); }

/* board interaction: click-to-move, or edit mode */
$("#board").addEventListener("click", async (ev) => {
  const t = ev.target.closest("[data-sq]"); if (!t) return;
  const sq = t.dataset.sq;
  if ($("#tg-edit").checked) {
    const pieces = parseFen(state.fen), turn = state.fen.split(" ")[1] || "w";
    if (state.editPiece === "x" || !state.editPiece) delete pieces[sq]; else pieces[sq] = state.editPiece;
    setPosition(toFen(pieces, `${turn} - - 0 1`));  // composed positions carry no castling/ep rights
    try { const v = await api("/legal", { fen: state.fen }); $("#board-msg").textContent = v.valid ? "Valid position." : `Not valid yet: ${v.status.join(", ")}`; } catch (e) {}
    return;
  }
  if (!state.selected) {
    if (parseFen(state.fen)[sq]) { state.selected = sq; render(); }
    return;
  }
  if (state.selected === sq) { state.selected = null; render(); return; }
  const from = state.selected; state.selected = null;
  try {
    const before = state.fen;
    const r = await api("/move", { fen: state.fen, from_sq: from, to_sq: sq });
    setPosition(r.fen, { overlays: { arrows: [[from, sq, "move"]] } });
    $("#board-msg").textContent = `Played ${r.san}`;
    if (window.onBoardMove) window.onBoardMove({ before, after: r.fen, uci: r.uci, san: r.san });
  } catch (e) {
    if (parseFen(state.fen)[sq]) { state.selected = sq; }
    render();
  }
});

function buildPalette() {
  const pal = $("#palette");
  const items = ["K", "Q", "R", "B", "N", "P", "k", "q", "r", "b", "n", "p", "x"];
  pal.innerHTML = items.map((p) => `<button data-p="${p}" title="${p === "x" ? "Erase" : p}">${p === "x" ? "⌫" :
    `<span style="color:${p === p.toUpperCase() ? "#fbfaf6" : "#1b1b1b"};-webkit-text-stroke:1px #222">${GLYPH[p.toLowerCase()]}︎</span>`}</button>`).join("") +
    `<button data-turn title="Toggle side to move" style="width:auto;font-size:13px;padding:0 10px">Side to move</button>
     <button data-clear style="width:auto;font-size:13px;padding:0 10px">Clear</button>`;
  pal.addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    if (b.dataset.turn !== undefined) {
      const parts = state.fen.split(" "); parts[1] = parts[1] === "w" ? "b" : "w"; parts[3] = "-";
      setPosition(parts.join(" ")); return;
    }
    if (b.dataset.clear !== undefined) { setPosition("4k3/8/8/8/8/8/8/4K3 w - - 0 1"); return; }
    state.editPiece = b.dataset.p;
    pal.querySelectorAll("button").forEach((x) => x.classList.toggle("sel", x === b));
  });
}

/* ---------------------------------------------------------------- tabs & board bar */
document.querySelectorAll("#tabs button").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll("#tabs button").forEach((x) => x.classList.toggle("active", x === b));
  document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("hidden", p.id !== "p-" + b.dataset.tab));
}));
$("#btn-flip").onclick = () => { state.flipped = !state.flipped; render(); };
$("#btn-undo").onclick = () => { if (state.history.length) setPosition(state.history.pop(), { push: false }); };
$("#btn-start").onclick = () => setPosition(START);
$("#btn-load").onclick = async () => {
  const fen = $("#fen").value.trim();
  try { const v = await api("/legal", { fen }); setPosition(fen); if (!v.valid) toast("Position is not legal: " + v.status.join(", ")); }
  catch (e) { toast("Invalid FEN: " + e.message); }
};
$("#tg-heat").onchange = () => { if ($("#tg-heat").checked) loadHeat(); else render(); };
$("#tg-edit").onchange = () => { $("#palette").classList.toggle("hidden", !$("#tg-edit").checked); state.selected = null; render(); };

async function loadStatus() {
  try {
    const s = await api("/status");
    $("#engine-status").innerHTML = [
      `<span class="chip ${s.evaluator_is_strong ? "ok" : "warn"}" title="Objective evaluation">Eval: ${esc(s.evaluator)}</span>`,
      `<span class="chip ${["maia3", "own", "custom"].includes(s.human_model_source) ? "ok" : "warn"}" title="Human move model">Human: ${esc(s.human_model)}</span>`,
      `<span class="chip ${s.tablebase ? "ok" : ""}">Syzygy: ${s.tablebase ? `on (≤${s.tablebase_max_pieces} pieces)` : "off"}</span>`,
      `<span class="chip">Library: ${s.database.positions} positions</span>`,
    ].join("");
  } catch (e) { $("#engine-status").innerHTML = `<span class="chip warn">API offline</span>`; }
}

/* ---------------------------------------------------------------- Predict */
const sliders = [["#i-rating", "#o-rating"], ["#i-opp", "#o-opp"]];
sliders.forEach(([i, o]) => $(i).addEventListener("input", () => ($(o).textContent = $(i).value)));
function uciArrow(uci, kind) { return [uci.slice(0, 2), uci.slice(2, 4), kind]; }

$("#btn-predict").onclick = () => busy($("#btn-predict"), $("#predict-out"), async () => {
  const a = await api("/predict", { fen: state.fen, rating: +$("#i-rating").value, opponent_rating: +$("#i-opp").value });
  if (a.game_over) { $("#predict-out").innerHTML = `<p>Game over: ${a.result}</p>`; return; }
  const m = a.human.metrics, maxP = Math.max(...a.candidates.map((c) => c.probability));
  const bands = a.human.bands;
  $("#predict-out").innerHTML = `
    <div class="tiles">
      <div class="tile"><div class="k">Evaluation (White)</div><div class="v">${esc(a.evaluation.display_white)}</div></div>
      <div class="tile"><div class="k">Best move</div><div class="v">${esc(a.evaluation.best_move)}</div></div>
      <div class="tile"><div class="k">Expected regret</div><div class="v">${pct(m.expected_regret)}</div></div>
      <div class="tile"><div class="k">Temptation</div><div class="v">${pct(m.temptation_score)}</div></div>
      <div class="tile"><div class="k">Discovery difficulty</div><div class="v">${pct(m.discovery_difficulty)}</div></div>
      <div class="tile"><div class="k">Uncertainty</div><div class="v">${m.decision_uncertainty_bits} bits</div></div>
      <div class="tile"><div class="k">Expertise gap</div><div class="v">${pct(a.human.expertise_gap)}</div></div>
      ${a.evaluation.tablebase ? `<div class="tile"><div class="k">Tablebase (side to move)</div><div class="v">${esc(a.evaluation.tablebase.outcome)}</div></div>` : ""}
    </div>
    ${a.evaluation.tablebase ? `<div class="hint small"><strong>Syzygy:</strong> perfect play gives a ${esc(a.evaluation.tablebase.outcome)} for the side to move${a.evaluation.tablebase.best_moves ? `. Best: ${a.evaluation.tablebase.best_moves.slice(0, 3).map((m) => `${esc(m.san)} (${esc(m.outcome)}${m.wdl ? `, DTZ ${Math.abs(m.dtz)}` : ""})`).join(", ")}` : ""}.</div>` : ""}
    ${a.teaching_hint ? `<div class="hint"><strong>Teaching opportunity:</strong> ${esc(a.teaching_hint)}</div>` : ""}
    ${!["maia3", "own", "custom"].includes(a.human.source) ? `<div class="flag">Probabilities are from the heuristic stand-in, not a trained human-move model. Connect Maia-3 or your own model before showing these to students.</div>` : ""}
    <table>
      <thead><tr><th>Move</th><th>Probability @ ${a.human.rating}</th><th title="${bands.join(" / ")}">By rating ${bands[0]}→${bands[bands.length - 1]}</th><th>Eval</th>${a.evaluation.tablebase ? "<th>Tablebase</th>" : ""}<th>Loss</th><th></th></tr></thead>
      <tbody>${a.candidates.map((c) => `
        <tr class="cand" data-uci="${c.uci}">
          <td><strong>${esc(c.san)}</strong></td>
          <td><div class="bar" title="${pct(c.probability)}"><span style="width:${(c.probability / maxP) * 100}%"></span></div><span class="small muted">${pct(c.probability)}</span></td>
          <td><div class="bands" title="${bands.map((b) => `${b}: ${pct(c.by_rating[b])}`).join(" · ")}">${bands.map((b) => `<span style="height:${Math.max(2, c.by_rating[b] / maxP * 24)}px"></span>`).join("")}</div></td>
          <td>${esc(c.display)}</td>${a.evaluation.tablebase ? `<td class="${c.tablebase && c.tablebase.wdl < 0 ? "neg" : c.tablebase && c.tablebase.wdl > 0 ? "pos" : ""}">${c.tablebase ? esc(c.tablebase.outcome) : "—"}</td>` : ""}<td class="${c.loss > 0.05 ? "neg" : ""}">${c.loss ? "−" + pct(c.loss) : "0"}</td>
          <td><span class="tag ${c.tag.replace(/ /g, "-")}">${esc(c.tag)}</span></td>
        </tr>`).join("")}</tbody>
    </table>
    <p class="small muted">Hover a row to see it on the board; click to play it. Eval source: ${esc(a.evaluation.source)}. PV: ${esc(a.evaluation.pv.join(" "))}</p>`;
  const best = a.evaluation.best_uci;
  setOverlays({ arrows: [uciArrow(best, "good"), ...(a.candidates[0].uci !== best ? [uciArrow(a.candidates[0].uci, "bad")] : [])] });
  document.querySelectorAll("#predict-out tr.cand").forEach((tr) => {
    tr.addEventListener("mouseenter", () => setOverlays({ arrows: [uciArrow(tr.dataset.uci, tr.dataset.uci === best ? "good" : "move")] }));
    tr.addEventListener("click", async () => { const r = await api("/move", { fen: state.fen, move: tr.dataset.uci }); setPosition(r.fen); });
  });
});

/* ---------------------------------------------------------------- Features */
let lastFeat = null;
function featureOverlay() {
  if (!lastFeat) return;
  const v = $("#feat-overlay").value, W = lastFeat.sides.white, B = lastFeat.sides.black;
  const o = {};
  if (v === "heat") o.heat = lastFeat.control.heat;
  if (v === "outposts") o.highlight = [...W.weaknesses.outposts, ...B.weaknesses.outposts];
  if (v === "holes") o.highlight = [...W.weaknesses.holes, ...B.weaknesses.holes];
  if (v === "enprise") o.highlight = [...W.weaknesses.en_prise, ...B.weaknesses.en_prise].map((x) => x.slice(1));
  if (v === "mobility") {
    const side = lastFeat.turn === "white" ? W : B;
    o.dots = [...new Set(Object.values(side.mobility.per_piece).flatMap((p) => p.destinations))];
  }
  if (v === "breaks") {
    o.arrows = [...lastFeat.tension.available_breaks.white, ...lastFeat.tension.available_breaks.black]
      .map((b) => [b.move.slice(0, 2), b.move.slice(2, 4), "plan"]);
    o.highlight = lastFeat.tension.contacts.flat();
  }
  setOverlays(o);
}
$("#feat-overlay").onchange = featureOverlay;
const list = (a) => (a && a.length ? a.map(esc).join(", ") : "<span class='muted'>—</span>");
$("#btn-features").onclick = () => busy($("#btn-features"), $("#features-out"), async () => {
  const f = await api("/features", { fen: state.fen }); lastFeat = f;
  const side = (c) => {
    const s = f.sides[c], ps = s.pawn_structure;
    return `<div class="card"><h3>${c}</h3><dl class="kv">
      <dt>Useful mobility</dt><dd>${s.mobility.total_useful}</dd>
      <dt>Restricted pieces</dt><dd>${list(s.mobility.restricted)}</dd>
      <dt>Bad bishops</dt><dd>${list(s.mobility.bad_bishops)}</dd>
      <dt>Pawn islands</dt><dd>${ps.islands}</dd>
      <dt>Isolated</dt><dd>${list(ps.isolated)}</dd><dt>Doubled</dt><dd>${list(ps.doubled)}</dd>
      <dt>Backward</dt><dd>${list(ps.backward)}</dd><dt>Passed</dt><dd>${list(ps.passed)}</dd>
      <dt>Holes</dt><dd>${list(s.weaknesses.holes)}</dd><dt>Outposts</dt><dd>${list(s.weaknesses.outposts)}</dd>
      <dt>En prise</dt><dd>${list(s.weaknesses.en_prise)}</dd>
      <dt>King</dt><dd>${esc(s.king_safety.king)} · shield ${s.king_safety.pawn_shield} · zone hit ${s.king_safety.zone_squares_attacked}</dd>
      <dt>Pins</dt><dd>${list(s.dependencies.absolute_pins)}</dd>
      <dt>Overloaded</dt><dd>${list(s.dependencies.overloaded_defenders.map((o) => `${o.defender} (${o.guards.join(",")})`))}</dd>
      <dt>Undeveloped</dt><dd>${list(s.development.undeveloped_minors)}</dd>
      <dt>Pawn breaks</dt><dd>${list(f.tension.available_breaks[c].map((b) => `${b.san_hint}×${b.challenges.join("/")}`))}</dd>
    </dl></div>`;
  };
  $("#features-out").innerHTML = `
    <h3 class="small">The five strategic elements</h3>${f.elements ? elementProfile(f.elements) : ""}
    <div class="tiles">
      <div class="tile"><div class="k">Material (W−B)</div><div class="v">${(f.material.balance / 100).toFixed(1)}</div></div>
      <div class="tile"><div class="k">Centre pressure W/B</div><div class="v">${f.control.white_center_pressure} / ${f.control.black_center_pressure}</div></div>
      <div class="tile"><div class="k">Space W/B</div><div class="v">${f.control.white_squares_in_enemy_half} / ${f.control.black_squares_in_enemy_half}</div></div>
      <div class="tile"><div class="k">Pawn contacts</div><div class="v">${f.tension.contact_count}</div></div>
      <div class="tile"><div class="k">Open files</div><div class="v">${f.lines.open_files.join(" ") || "—"}</div></div>
    </div>
    <div class="cards">${side("white")}${side("black")}</div>`;
  featureOverlay();
});

/* ---------------------------------------------------------------- Compare */
const CONCEPTS = ["", "central_pawn_advance", "pawn_break", "development", "centralisation", "open_file", "outpost", "king_safety", "passed_pawn", "prophylaxis", "restriction"];
$("#cmp-concept").innerHTML = CONCEPTS.map((c) => `<option value="${c}">${c ? "Concept: " + c.replace(/_/g, " ") : "No concept filter"}</option>`).join("");
function deltaTable(d, n = 8) {
  const rows = d.scalar_changes.slice(0, n);
  if (!rows.length) return `<p class="muted small">No measurable feature change.</p>`;
  return `<table><thead><tr><th>Feature</th><th>Before</th><th>After</th><th>Favours</th></tr></thead><tbody>${rows.map((c) =>
    `<tr><td>${esc(c.label)}</td><td>${c.before}</td><td>${c.after}</td><td>${esc(c.favours || "")}</td></tr>`).join("")}</tbody></table>`;
}
$("#btn-cmp-moves").onclick = () => busy($("#btn-cmp-moves"), $("#compare-out"), async () => {
  const moves = [$("#cmp-m1").value.trim(), $("#cmp-m2").value.trim()].filter(Boolean);
  if (moves.length < 2) throw new Error("Enter two moves.");
  const r = await api("/compare", { fen: state.fen, moves });
  $("#compare-out").innerHTML = `<div class="hint">${esc(r.verdict)}</div><div class="cards">${r.moves.map((m, i) => `
    <div class="card">${mini(m.fen_after, { arrows: [uciArrow(m.uci, i === 0 ? "good" : "bad")] })}
      <h3>${esc(m.move)} · ${esc(m.eval)}</h3><p class="small moves">${esc(m.pv.join(" "))}</p>
      <p class="small muted">Human probability: ${pct(m.probability)}</p>${deltaTable(m.delta, 6)}</div>`).join("")}</div>`;
  setOverlays({ arrows: r.moves.map((m, i) => uciArrow(m.uci, i === 0 ? "good" : "bad")) });
});
$("#btn-cmp-pos").onclick = () => busy($("#btn-cmp-pos"), $("#compare-out"), async () => {
  const f2 = $("#cmp-fen2").value.trim() || state.lastCompose;
  if (!f2) throw new Error("Enter a second FEN or compose a position first.");
  const r = await api("/compare", { fens: [state.fen, f2], concept: $("#cmp-concept").value || null });
  const [p0, p1] = r.positions, c = r.comparisons[0];
  const diffSq = c.board_diff.filter((d) => d.square.length === 2).map((d) => d.square);
  $("#compare-out").innerHTML = `
    <div class="pair">
      <figure>${mini(p0.fen, { highlight: diffSq })}<figcaption>A · best ${esc(p0.best_move)} (${esc(p0.eval)})${p0.concept_move ? ` · concept ${esc(p0.concept_move)} −${pct(p0.concept_move_loss)}` : ""}</figcaption></figure>
      <figure>${mini(p1.fen, { highlight: diffSq })}<figcaption>B · best ${esc(p1.best_move)} (${esc(p1.eval)})${p1.concept_move ? ` · concept ${esc(p1.concept_move)} −${pct(p1.concept_move_loss)}` : ""}</figcaption></figure>
    </div>
    <div class="hint">${c.decision_changed ? "<strong>The decision changes.</strong> " : ""}${esc(c.summary)}</div>
    <h3>Feature differences (A → B)</h3>${deltaTable(c.delta)}
    <p class="small muted">Feature differences are candidate explanations, not proof of causality. Verify with the engine lines.</p>`;
});

/* ---------------------------------------------------------------- Compose */
async function sendFeedback(item_type, decision, fen, payload) {
  const note = decision === "approve" ? null : prompt("Note for this decision (optional):") || null;
  await api("/feedback", { item_type, decision, fen, payload, note });
  toast(`Recorded: ${decision}`);
}
// five strategic elements: seed → composed, per side
function elementTable(e) {
  const fmt = (v) => (Math.round(v * 10) / 10).toString();
  const rows = e.rows.map((r) => `<tr class="${r.changed ? "el-changed" : ""}${r.element === e.primary ? " el-primary" : ""}">
      <th>${esc(r.title)}</th>
      <td>${fmt(r.white[0])}${r.white[0] !== r.white[1] ? ` → <b>${fmt(r.white[1])}</b>` : ""}</td>
      <td>${fmt(r.black[0])}${r.black[0] !== r.black[1] ? ` → <b>${fmt(r.black[1])}</b>` : ""}</td>
    </tr>${r.changed && r.statements.length ? `<tr class="el-notes"><td colspan="3"><ul>${r.statements.map((s) => `<li>${esc(s)}</li>`).join("")}</ul></td></tr>` : ""}`).join("");
  return `<p class="small">${e.primary ? `Element changed: <span class="chip ok">${esc(e.primary_title)}</span>` : `<span class="muted">No element changed clearly.</span>`}</p>
    <table class="el-table small"><thead><tr><th>Element</th><th>White</th><th>Black</th></tr></thead><tbody>${rows}</tbody></table>`;
}
function elementProfile(p) {
  const order = ["king_safety", "material", "pawn_structure", "space", "activity"];
  return `<table class="el-table small"><thead><tr><th>Element</th><th>White</th><th>Black</th><th>Verdict</th></tr></thead><tbody>${
    order.map((k) => `<tr><th>${esc(p[k].title)}</th><td>${p[k].white}</td><td>${p[k].black}</td><td>${esc(p[k].verdict)}</td></tr>`).join("")
  }</tbody></table><p class="small muted">Scores are measured from board features (higher is better for that side), not engine evaluations.</p>`;
}
$("#btn-compose").onclick = () => busy($("#btn-compose"), $("#compose-out"), async () => {
  const body = {
    objective: $("#cmp-objective").value, seed_fen: $("#c-seed").checked ? state.fen : null,
    target_rating: +$("#cmp-rating").value, mode: $("#cmp-mode").value, style: $("#cmp-style").value || null,
    constraints: { preserve_material: $("#c-material").checked, avoid_unrelated_tactical_solutions: $("#c-tactics").checked,
                   include_human: $("#c-human").checked, max_piece_relocations: 2,
                   target_element: $("#cmp-element").value || null },
    output: { position_count: +$("#cmp-count").value },
  };
  const r = await api("/compose", body);
  window._compose = r;
  const head = `<p class="small muted">Concept: <strong>${esc(r.concept.replace(/_/g, " "))}</strong> · evaluator ${esc(r.evaluator)} · human ${esc(r.human_model)}</p>`;
  if (r.abstained) {
    $("#compose-out").innerHTML = head + `<div class="flag">${esc(r.abstain_reason)}</div><details><summary>Search log</summary><pre class="json">${esc(r.search_log.join("\n"))}</pre></details>`;
    return;
  }
  $("#compose-out").innerHTML = head + `<div class="cards">${r.positions.map((p, i) => `
    <div class="card">
      <div class="pair"><figure>${mini(p.pair_fen)}<figcaption>Seed · best ${esc(p.seed_best_move || "")}</figcaption></figure>
        <figure>${mini(p.fen)}<figcaption>Composed · best ${esc(p.best_move || "")}</figcaption></figure></div>
      <p><strong>${esc(p.mutation)}</strong></p>
      ${p.contrast ? `<div class="hint small">${esc(p.contrast)}</div>` : ""}
      ${p.elements ? elementTable(p.elements) : ""}
      <dl class="kv">
        <dt>Fitness</dt><dd>${p.fitness}</dd>
        <dt>C·H·S·R / N·D</dt><dd>${p.C} · ${p.H} · ${p.S} · ${p.R} / ${p.N} · ${p.D}</dd>
        ${p.concept_move ? `<dt>Concept move</dt><dd>${esc(p.concept_move)} (loss ${pct(p.concept_move_loss)}; seed ${pct(p.seed_concept_move_loss)})</dd>` : ""}
        ${p.eval ? `<dt>Eval</dt><dd>${esc(p.eval)}</dd>` : ""}
        ${p.human_regret != null ? `<dt>Human regret</dt><dd>${pct(p.human_regret)}</dd>` : ""}
        ${p.tablebase ? `<dt>Tablebase</dt><dd>seed ${esc(p.tablebase.seed)} → <b>${esc(p.tablebase.composed)}</b></dd>` : ""}
        <dt>Label</dt><dd>${esc(p.classification)}</dd>
        <dt>Legality</dt><dd>${p.validation ? (p.validation.valid ? `<span title="Legal board, no impossible promotions or same-coloured bishops, pawn captures accounted for, no caged bishop outside its cage. A proof game is not searched.">✓ legal &amp; reachable (checked)</span>` : `<span class="bad">✗ ${esc((p.validation.checks.material_issues || []).join("; ") || "invalid")}</span>`) : "—"}</dd>
      </dl>
      <div class="actions">
        <button data-load="${i}">Load on board</button><button data-cmp="${i}">Compare with seed</button>
        <button class="ok-btn" data-ok="${i}">Approve</button><button class="no-btn" data-no="${i}">Reject</button>
      </div>
    </div>`).join("")}</div>
    <details><summary class="small muted">Search log</summary><pre class="json">${esc(r.search_log.join("\n"))}</pre></details>`;
  $("#compose-out").querySelectorAll("button").forEach((b) => b.addEventListener("click", async () => {
    const i = +(b.dataset.load ?? b.dataset.cmp ?? b.dataset.ok ?? b.dataset.no), p = r.positions[i];
    if (b.dataset.load !== undefined) { state.lastCompose = p.fen; setPosition(p.fen); }
    if (b.dataset.cmp !== undefined) {
      state.lastCompose = p.fen; setPosition(p.pair_fen); $("#cmp-fen2").value = p.fen;
      document.querySelector('[data-tab="compare"]').click(); $("#btn-cmp-pos").click();
    }
    if (b.dataset.ok !== undefined) await sendFeedback("composition", "approve", p.fen, { ...p, objective: r.objective });
    if (b.dataset.no !== undefined) await sendFeedback("composition", "reject", p.fen, { ...p, objective: r.objective });
  }));
});

/* ---------------------------------------------------------------- Game review */
$("#pgn").value = `[Event "Club game"]
[White "Student"]
[Black "Opponent"]
[Result "0-1"]

1. e4 e5 2. Nf3 Nc6 3. Bc4 Nd4 {A well-known trap.} 4. Nxe5 Qg5 5. Nxf7 Qxg2 6. Rf1 Qxe4+ 7. Be2 Nf3# 0-1`;
function spark(scores, picked) {
  if (!scores.length) return "";
  const W = 600, H = 60, max = Math.max(...scores.map((s) => s.score), 0.01), n = scores.length;
  const x = (i) => (i / Math.max(1, n - 1)) * (W - 10) + 5, y = (v) => H - 6 - (v / max) * (H - 14);
  const pts = scores.map((s, i) => `${x(i)},${y(s.score)}`).join(" ");
  const marks = picked.map((p) => { const i = scores.findIndex((s) => s.ply === p.ply); return i < 0 ? "" : `<circle cx="${x(i)}" cy="${y(scores[i].score)}" r="4" fill="var(--accent)"/>`; }).join("");
  return `<svg class="spark" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none"><polyline points="${pts}" fill="none" stroke="var(--info)" stroke-width="1.5"/>${marks}</svg>`;
}
$("#btn-detect").onclick = () => busy($("#btn-detect"), $("#review-out"), async () => {
  const r = await api("/detect", { pgn: $("#pgn").value, rating: +$("#rv-rating").value, perspective: $("#rv-persp").value, ingest: $("#rv-ingest").checked });
  const h = r.headers;
  $("#review-out").innerHTML = `
    <p><strong>${esc(h.White || "?")} – ${esc(h.Black || "?")}</strong> ${esc(h.Event || "")} · ${r.plies_scanned} plies scanned · ${r.moments.length} teaching moments</p>
    <p class="small muted">Teaching-opportunity score per ply (dots = selected moments)</p>${spark(r.all_scores, r.moments)}
    <div class="cards">${r.moments.map((m, i) => `
      <div class="card">${mini(m.fen, { arrows: m.best_uci ? [uciArrow(m.best_uci, "good")] : [] })}
        <h3>${m.move_number}${m.side === "white" ? "." : "…"} ${esc(m.played)} · score ${m.score}</h3>
        <dl class="kv"><dt>Best</dt><dd>${esc(m.best)} (${esc(m.best_eval)})</dd>
          <dt>Most natural</dt><dd>${esc(m.human_top)} (${pct(m.human_top_prob)})</dd>
          <dt>Played loss</dt><dd>${pct(m.played_loss)}</dd>
          <dt>R·C·G·V</dt><dd>${m.components.R} · ${m.components.C} · ${m.components.G} · ${m.components.V}</dd>
          ${m.original_comment ? `<dt>Annotation</dt><dd><em>${esc(m.original_comment)}</em></dd>` : ""}</dl>
        <p>${m.detectors.map((d) => `<span class="tag">${esc(d)}</span>`).join(" ")}</p>
        <div class="actions"><button data-m="${i}">Load</button><button data-lesson="${i}">Make lesson</button><button class="ok-btn" data-ok="${i}">Approve</button></div>
      </div>`).join("")}</div><p class="small muted">${esc(r.note)}</p>`;
  $("#review-out").querySelectorAll("button").forEach((b) => b.addEventListener("click", async () => {
    const m = r.moments[+(b.dataset.m ?? b.dataset.lesson ?? b.dataset.ok)];
    if (b.dataset.m !== undefined) setPosition(m.fen);
    if (b.dataset.lesson !== undefined) { setPosition(m.fen); $("#ls-seed").checked = true; document.querySelector('[data-tab="teach"]').click(); $("#btn-lesson").click(); }
    if (b.dataset.ok !== undefined) await sendFeedback("moment", "approve", m.fen, { ...m, headers: h });
  }));
});

/* ---------------------------------------------------------------- Simulate */
let simFrames = [];
$("#btn-simulate").onclick = () => busy($("#btn-simulate"), $("#simulate-out"), async () => {
  const plan = $("#sim-plan").value.trim();
  const r = await api("/simulate", { fen: state.fen, mode: $("#sim-mode").value, plies: +$("#sim-plies").value,
    branches: +$("#sim-branches").value, rating: +$("#i-rating").value, forced_plan: plan ? plan.split(/\s+/) : null });
  const start = state.fen;
  $("#simulate-out").innerHTML = `<div class="flag">${esc(r.caveat)}</div>
    <table><thead><tr><th>#</th><th>Line</th><th>Final eval (W)</th><th></th></tr></thead><tbody>${r.branches.map((b) => `
      <tr><td>${b.branch + 1}</td><td class="moves">${b.moves.map((m, j) => `<a href="#" data-b="${b.branch}" data-f="${j}">${esc(typeof m === "string" ? m : "⚠")}</a>`).join(" ")}</td>
      <td>${esc(b.final_eval_white)}</td><td><button data-play="${b.branch}">Step through</button></td></tr>`).join("")}</tbody></table>
    <div id="sim-detail"></div>`;
  const show = (bi, fi) => {
    const b = r.branches[bi], f = b.frames[fi]; if (!f) return;
    state.fen = f.fen; state.overlays = {}; render();
    $("#sim-detail").innerHTML = `<p class="small">Branch ${bi + 1}, ply ${fi + 1}: <strong>${esc(f.move)}</strong> by ${esc(f.by)}
      <button data-prev>◀</button> <button data-next>▶</button> <button data-reset>Back to start</button></p>
      ${fi === b.frames.length - 1 ? `<h3>Strategic consequences (start → end)</h3>${deltaTable(b.delta, 6)}` : ""}`;
    $("#sim-detail [data-prev]").onclick = () => show(bi, Math.max(0, fi - 1));
    $("#sim-detail [data-next]").onclick = () => show(bi, Math.min(b.frames.length - 1, fi + 1));
    $("#sim-detail [data-reset]").onclick = () => { setPosition(start, { push: false }); $("#sim-detail").innerHTML = ""; };
  };
  $("#simulate-out").querySelectorAll("[data-play]").forEach((x) => x.onclick = () => { state.history.push(start); show(+x.dataset.play, 0); });
  $("#simulate-out").querySelectorAll("a[data-b]").forEach((x) => x.onclick = (e) => { e.preventDefault(); show(+x.dataset.b, +x.dataset.f); });
});

/* ---------------------------------------------------------------- Teach */
$("#btn-lesson").onclick = () => busy($("#btn-lesson"), $("#lesson-out"), async () => {
  const L = await api("/lesson", { objective: $("#ls-objective").value, rating: +$("#ls-rating").value, fen: $("#ls-seed").checked ? state.fen : null });
  window._lesson = L;
  const stepHtml = (s, i) => {
    let body = `<p>${esc(s.text || s.question || "")}</p>`;
    if (s.options) body += `<div class="opts" data-step="${i}">${s.options.map((o, j) => `<button data-o="${j}">${esc(o.san)}</button>`).join("")}</div><p class="small fb"></p>`;
    if (s.frames) body += `<div class="frames"><button data-frame="${i}" data-dir="-1">◀</button><span class="small fi">Frame 0/${s.frames.length - 1}</span><button data-frame="${i}" data-dir="1">▶</button></div><p class="small ftext muted"></p>`;
    if (s.compare) body += `<div class="hint small">${esc(s.compare)}</div>`;
    if (s.kind === "destination") body += `<div class="pair"><figure>${mini(s.fen)}<figcaption>Desired (${esc(s.classification)})</figcaption></figure>
      <figure>${mini(s.idealised_fen)}<figcaption>Idealised model</figcaption></figure></div>
      ${s.failed ? `<p class="small neg">${esc(s.failed.text)}</p>` : ""}<p class="small">Route ${s.route_viable ? "verified" : "not verified"}.</p>`;
    if (s.conditions) body += `<p class="small"><strong>Limits:</strong> ${esc(s.conditions)}</p>`;
    if (s.evidence) body += `<details><summary class="small muted">Evidence (${s.evidence.length})</summary><ul class="list small">${s.evidence.map((e) => `<li>${esc(e.text)} <span class="tag">${esc(e.evidence)}${e.hypothesis ? " · hypothesis" : ""}</span></li>`).join("")}</ul></details>`;
    if (s.answer) body += `<details><summary class="small">Show answer</summary><p><strong>${esc(s.answer)}</strong></p></details>`;
    if (s.classification) body += `<p class="small muted">Label: ${esc(s.classification)}</p>`;
    return `<div class="step" data-i="${i}"><h4><span class="num">${s.step}</span>${esc(s.title)} <button class="small" data-show="${i}" style="margin-left:auto">Show on board</button></h4>${body}</div>`;
  };
  $("#lesson-out").innerHTML = `<p class="small muted">Concept: <strong>${esc(L.concept.replace(/_/g, " "))}</strong> · ${esc(L.review_status)} · eval ${esc(L.provenance.evaluator)} · human ${esc(L.provenance.human_model)}</p>
    ${L.steps.map(stepHtml).join("")}
    <div class="actions"><button class="ok-btn" id="ls-ok">Approve lesson</button><button class="no-btn" id="ls-no">Reject</button></div>`;
  const frameIdx = {};
  const out = $("#lesson-out");
  out.querySelectorAll("[data-show]").forEach((b) => b.onclick = () => { const s = L.steps[+b.dataset.show]; setPosition(s.fen); });
  out.querySelectorAll(".opts").forEach((box) => box.querySelectorAll("button").forEach((b) => b.onclick = () => {
    const s = L.steps[+box.dataset.step], o = s.options[+b.dataset.o];
    b.classList.add(o.correct ? "right" : "wrong");
    box.nextElementSibling.textContent = o.feedback;
    setPosition(s.fen, { overlays: o.uci ? { arrows: [[o.uci.slice(0, 2), o.uci.slice(2, 4), o.correct ? "good" : "bad"]] } : {} });
  }));
  out.querySelectorAll("[data-frame]").forEach((b) => b.onclick = () => {
    const i = +b.dataset.frame, s = L.steps[i], n = s.frames.length;
    frameIdx[i] = Math.max(0, Math.min(n - 1, (frameIdx[i] || 0) + +b.dataset.dir));
    const f = s.frames[frameIdx[i]], wrap = b.closest(".step");
    wrap.querySelector(".fi").textContent = `Frame ${frameIdx[i]}/${n - 1}${f.move ? " · " + f.move : ""}`;
    wrap.querySelector(".ftext").textContent = f.text;
    state.fen = f.fen; state.heat = f.overlays.heat;
    state.overlays = { arrows: f.overlays.arrows || [], highlight: f.overlays.highlight || [] }; render();
  });
  $("#ls-ok").onclick = () => sendFeedback("lesson", "approve", L.steps[0].fen, L);
  $("#ls-no").onclick = () => sendFeedback("lesson", "reject", L.steps[0].fen, L);
  setPosition(L.steps[0].fen);
});

/* ---------------------------------------------------------------- Library */
$("#btn-retrieve").onclick = () => busy($("#btn-retrieve"), $("#retrieve-out"), async () => {
  const r = await api("/retrieve", { fen: state.fen, k: 6 });
  if (!r.results.length) { $("#retrieve-out").innerHTML = `<p class="muted">Library has ${r.indexed_positions} positions. Ingest games below (or tick “Add to library” in Game review).</p>`; return; }
  $("#retrieve-out").innerHTML = `<div class="cards">${r.results.map((p, i) => `<div class="card">${mini(p.fen)}
    <p class="small">Similarity ${p.similarity} · move ${p.move_number}<br>${esc(p.provenance?.White || "")} – ${esc(p.provenance?.Black || "")} ${esc(p.provenance?.Date || "")}</p>
    ${p.annotations.length ? `<p class="small"><em>${esc(p.annotations[0])}</em></p>` : ""}<button data-r="${i}">Load</button></div>`).join("")}</div>`;
  $("#retrieve-out").querySelectorAll("[data-r]").forEach((b) => b.onclick = () => setPosition(r.results[+b.dataset.r].fen));
});
$("#btn-ingest").onclick = () => busy($("#btn-ingest"), null, async () => {
  const r = await api("/ingest", { pgn: $("#ingest-pgn").value });
  $("#ingest-out").textContent = `${r.games_added} games, ${r.positions_added} positions added (total ${r.total_positions}).`; loadStatus();
});
$("#btn-feedback").onclick = () => busy($("#btn-feedback"), $("#feedback-out"), async () => {
  const rows = await api("/feedback");
  $("#feedback-out").innerHTML = rows.length ? `<table><thead><tr><th>When</th><th>Item</th><th>Decision</th><th>Note</th><th></th></tr></thead><tbody>${rows.map((r, i) => `
    <tr><td class="small">${new Date(r.at * 1000).toLocaleString()}</td><td>${esc(r.item_type)}</td><td class="${r.decision === "approve" ? "pos" : "neg"}">${esc(r.decision)}</td><td class="small">${esc(r.note || "")}</td>
    <td>${r.fen ? `<button data-f="${i}">Load</button>` : ""}</td></tr>`).join("")}</tbody></table>` : `<p class="muted">No reviews yet.</p>`;
  $("#feedback-out").querySelectorAll("[data-f]").forEach((b) => b.onclick = () => setPosition(rows[+b.dataset.f].fen));
});

/* ---------------------------------------------------------------- init */
buildPalette();
render();
loadStatus();
