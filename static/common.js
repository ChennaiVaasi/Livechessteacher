/* Shared by Chess Lab (teacher test bench) and the self tutor: API helpers and the board renderer. */
const START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
const DEFAULT_FEN = "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 w - - 5 8";
const GLYPH = { k: "♚", q: "♛", r: "♜", b: "♝", n: "♞", p: "♟" };
const FILES = "abcdefgh";
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const pct = (x) => (x == null ? "—" : `${Math.round(x * 100)}%`);



/* ---------------------------------------------------------------- API */
async function api(path, body) {
  const res = await fetch(path, body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    let d = data.detail || data.error || res.statusText;
    if (Array.isArray(d)) d = d.map((x) => x.msg || JSON.stringify(x)).join("; ");   // a validation error
    else if (typeof d === "object") d = JSON.stringify(d);
    throw new Error(d);
  }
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

function uciArrow(uci, kind) { return [uci.slice(0, 2), uci.slice(2, 4), kind]; }
