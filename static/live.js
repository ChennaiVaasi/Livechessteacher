/* Live teacher test bench: drives the /live/* API exactly as an integrating app would. */
(() => {
  const L = { fen: null, rating: 1400, base: 600, hints: null, shown: 0, t0: null, timer: null, full: null, fast: null };
  const rating = () => +$("#lv-rating").value || 1400;
  const base = () => +$("#lv-base").value || 600;
  const body = (extra = {}) => ({ fen: L.fen, rating: L.rating, base: L.base, ...extra });
  const fmtS = (s) => (s < 60 ? `${Math.round(s)} s` : `${Math.floor(s / 60)} min ${String(Math.round(s % 60)).padStart(2, "0")} s`);

  // plain words instead of engine numbers
  const evalWords = (d) => {
    if (!d) return "—";
    if (/M/.test(d)) return `${d.startsWith("-") ? "Black" : "White"} has a forced mate`;
    const v = parseFloat(d) * 100, a = Math.abs(v), side = v > 0 ? "White" : "Black";
    return a < 40 ? "about equal" : a < 120 ? `${side} is slightly better` : a < 300 ? `${side} is clearly better` : `${side} is winning`;
  };
  const lossWords = (l) => (l <= 0.03 ? "about as good" : l <= 0.08 ? "a little worse" : l <= 0.2 ? "clearly worse" : "much worse");

  // a move in the panel: click to play it on the board
  const mv = (san, attrs) => `<a class="mv" ${attrs} title="Play ${esc(san)} on the board">${esc(san)}</a>`;
  const answerMv = (san, move) => mv(san, `data-answer="${esc(move || san)}"`);

  // play one move from the question position and judge it as the student's answer
  async function playAnswer(move) {
    const before = L.fen;
    const r = await api("/move", { fen: before, move });
    setPosition(r.fen, { overlays: { arrows: [uciArrow(r.uci, "move")] } });
    onAnswer({ before, after: r.fen, uci: r.uci, san: r.san });
  }

  // step through the engine line up to move n, without the panel following (teacher explores)
  async function playLine(n) {
    const pv = (L.ev && L.ev.pv) || [];
    let fen = L.fen;
    L.lineFens = new Set();
    setPosition(L.fen);
    let last = null;
    for (let i = 0; i <= n && i < pv.length; i++) {
      const r = await api("/move", { fen, move: pv[i] });
      fen = r.fen; last = r.uci;
      L.lineFens.add(fen);
      setPosition(fen, { overlays: { arrows: [uciArrow(last, "move")] } });
    }
    $("#lv-status").textContent = `Showing the line up to ${pv.slice(0, n + 1).join(" ")}. Back goes one move back; the panel stays on the question.`;
  }

  // ------------------------------------------------------------------ demonstration lines (the panel stays on the question)
  const sleep = (ms) => new Promise((res) => setTimeout(res, ms));
  let demoToken = 0;
  async function demoLine(line, kind) {               // line: {start, steps, side} from /v1/board/lines
    const me = ++demoToken;
    L.demo = true;
    setPosition(line.start, { overlays: {} });
    for (const st of line.steps) {
      await sleep(line.steps.length > 1 ? 650 : 150);
      if (me !== demoToken) return;                   // another line was started meanwhile
      setPosition(st.fen, { overlays: { arrows: [uciArrow(st.uci, kind || (line.side === "them" ? "bad" : "move"))] } });
    }
    $("#lv-status").textContent = "Showing a line. The panel stays on the question: use “Back to the question” to return.";
  }
  function backToQuestion(q) {
    demoToken++; L.demo = false; L.explore = false;
    setPosition(q || L.fen, { overlays: {} });
  }
  async function linesFor(fens, lines) {              // for each line, the position where it is legal in full
    const tries = await Promise.all(fens.map((fen) => api("/v1/board/lines", { fen, lines })));
    return lines.map((sans, i) => {
      let best = null;
      for (const t of tries) {
        const l = t.lines[i];
        if (l && (!best || l.steps.length > best.steps.length)) best = l;
        if (best && best.steps.length === sans.length) break;
      }
      return best;
    });
  }

  // moves and squares written in the panel's text: hover to see them, click to play them on the board
  const MV = "(?:O-O-O|O-O|[KQRBN]?[a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?[+#]?)";
  const NUM = String.raw`(?:\d+\.(?:\.\.)?\s*)?`;
  const SEQ_RE = new RegExp(String.raw`(?<![\w-])(` + NUM + MV + String.raw`(?:\s+` + NUM + MV + String.raw`)*)(?![\w])`, "g");
  const placement = (fen) => (fen || "").split(" ")[0];
  async function linkMoves(root, fens) {
    if (!root) return;
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
      acceptNode: (n) => (n.parentElement.closest("button, a, table, summary, .mv-link, .sq-link, .spinner, .live-timer")
        ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT),
    });
    const nodes = [];
    while (walker.nextNode()) nodes.push(walker.currentNode);
    const moves = [];
    for (const node of nodes) {
      const text = node.nodeValue;
      const frag = document.createDocumentFragment();
      let last = 0, prevSquare = false, any = false;
      for (const m of text.matchAll(SEQ_RE)) {
        const tok = m[1], at = m.index;
        const lead = text.slice(Math.max(0, at - 5), at);
        const square = /^[a-h][1-8]$/.test(tok) && (/\bon $/.test(lead) || (prevSquare && /(, |and )$/.test(lead)));
        frag.append(text.slice(last, at));
        const span = document.createElement("span");
        span.textContent = tok;
        if (square) { span.className = "sq-link"; span.dataset.sq = tok; prevSquare = true; }
        else { span.className = "mv-link"; moves.push({ span, sans: tok.replace(/\d+\.(\.\.)?\s*/g, "").trim().split(/\s+/) }); prevSquare = false; }
        frag.append(span);
        last = at + tok.length; any = true;
      }
      if (!any) continue;
      frag.append(text.slice(last));
      node.replaceWith(frag);
    }
    let saved = null;
    const hover = (o) => { saved = state.overlays; setOverlays({ ...state.overlays, ...o }); };
    const unhover = () => { if (saved) { setOverlays(saved); saved = null; } };
    root.querySelectorAll(".sq-link").forEach((sp) => { sp.onmouseenter = () => hover({ highlight: [sp.dataset.sq] }); sp.onmouseleave = unhover; });
    if (!moves.length) return;
    const lines = await linesFor(fens, moves.map((x) => x.sans));
    moves.forEach(({ span }, i) => {
      const line = lines[i];
      if (!line) { span.className = ""; return; }     // not a move in these positions: plain text
      span.title = line.steps.length > 1 ? "Click to play this line on the board" : "Click to show this move on the board";
      span.classList.add(line.side === "them" ? "them" : "us");
      span.onmouseenter = () => {
        if (placement(state.fen) !== placement(line.start)) return;
        hover({ arrows: [...(state.overlays.arrows || []), uciArrow(line.steps[0].uci, line.side === "them" ? "bad" : "move")] });
      };
      span.onmouseleave = unhover;
      span.onclick = () => { saved = null; demoLine(line).catch((e) => toast(e.message)); };
    });
  }

  // after a wrong move: the opponent's answer, played on until its point is clear
  async function showConsequence(q, after, uci, rt, box) {
    const c = await api("/live/consequence", { fen: q, rating: rt, move: uci });
    const [line] = c.line.length ? await linesFor([after], [c.line]) : [null];
    box.innerHTML = `<div class="live-card bad-card">
      ${c.label ? `<div class="tag-line">${esc(c.label)}</div>` : ""}
      <p><strong>What happens:</strong> ${esc(c.message)}</p>
      <div class="row">${line ? `<button data-replay>Play it again</button>` : ""}
        ${c.added ? `<button data-takeback>Take ${esc(c.added.move)} back</button>` : ""}<button data-backq>Back to the question</button></div></div>`;
    box.querySelector("[data-backq]").onclick = () => backToQuestion(q);
    const tb = box.querySelector("[data-takeback]");
    if (tb) tb.onclick = async () => {                // the same position without the saving move: the blow now works
      const [bl] = await linesFor([c.added.without], [c.added.blow.slice(0, 5)]);
      if (bl) demoLine({ ...bl, side: "us" });
    };
    if (line) {
      box.querySelector("[data-replay]").onclick = () => demoLine({ ...line, side: "them" }, "bad");
      demoLine({ ...line, side: "them" }, "bad");
    }
    linkMoves(box, [after, q]).catch(() => {});
  }

  // after a good move (or the best move): the opponent's best defences, each played until its point is clear
  async function showDefences(q, move, rt, box) {
    const d = await api("/live/defences", { fen: q, rating: rt, move });
    if (!d.defences.length) { box.innerHTML = `<div class="live-card"><p>${esc(d.message)}</p></div>`; return; }
    const lines = await linesFor([d.after], d.defences.map((x) => x.line));
    box.innerHTML = `<div class="live-card">
      <h3>After ${esc(d.move)}: the defences</h3>
      ${d.defences.map((x, i) => `<p><strong>${esc(x.defence)}</strong>, ${esc(x.tag)}${x.chosen_by == null ? "" : ` <span class="small muted">(${pct(x.chosen_by)} of players at ${rt} choose it)</span>`}:
        ${esc(x.line.join(" "))}, ${esc(x.point)}. ${lines[i] ? `<button data-dline="${i}">Play it</button>` : ""}</p>`).join("")}
      <div class="row"><button data-backq>Back to the question</button></div></div>`;
    box.querySelectorAll("[data-dline]").forEach((b) => b.onclick = () => demoLine({ ...lines[+b.dataset.dline], side: "them" }));
    box.querySelector("[data-backq]").onclick = () => backToQuestion(q);
    if (lines[0]) demoLine({ ...lines[0], side: "them" });     // the best defence, played out
  }

  function startTimer() {
    clearInterval(L.timer);
    L.t0 = Date.now();
    L.nudgeShown = 0;
    $("#lv-nudge").innerHTML = "";
    L.timer = setInterval(() => {
      const t = (Date.now() - L.t0) / 1000;
      const el = $("#lv-timer");
      if (el) el.textContent = fmtS(t);
      const plan = L.full && L.full.nudges;
      if (!plan || !$("#lv-nudge-auto").checked || L.explore || L.calc) return;
      const due = plan.steps.filter((s) => s.after_s <= t).length;
      if (due > L.nudgeShown) { L.nudgeShown = due; renderNudge(); }
    }, 500);
  }

  function renderPanel() {
    const f = L.fast, full = L.full;
    if (!f) return;
    const ev = (full && full.evaluation) || f.evaluation;
    L.ev = ev;
    const tm = f.tempting_mistake;
    const w = f.wait;
    const teach = full ? full.what_to_teach : null;
    const script = full && full.script;
    const wasOpen = document.querySelector("#lv-panel details") && document.querySelector("#lv-panel details").open;
    const side = f.to_move === "white" ? "White" : "Black";
    const reply = L.cameFrom && f.likely_moves.length ? f.likely_moves : null;
    $("#lv-panel").innerHTML = `
      ${reply ? `<div class="live-card reply-card">
        <h3>After ${esc(L.cameFrom)}: ${side}'s most likely reply at ${L.rating}</h3>
        <p class="reply-main">${answerMv(reply[0].move, reply[0].uci)} <span class="muted">${pct(reply[0].probability)} of players</span>
          <span class="tag ${reply[0].tag.replace(/ /g, "-")}">${esc(reply[0].tag)}</span>
          <button data-answer="${esc(reply[0].uci)}">Play it</button></p>
        ${reply.length > 1 ? `<p class="small">Also likely: ${reply.slice(1, 4).map((m) => `${answerMv(m.move, m.uci)} ${pct(m.probability)}`).join(" · ")}</p>` : ""}
      </div>` : ""}
      ${showCard()}
      ${questionsCard()}
      <div class="live-card script-card">
        <h3>What to say <span class="live-timer" id="lv-timer">0 s</span></h3>
        ${script ? script.map((p) => `<p><strong>${esc(p.title.replace(/[.?]$/, ""))}${p.title.endsWith("?") ? "?" : "."}</strong> ${esc(p.text)}
            ${p.action ? `<span class="row script-actions"><button data-pass="${esc(p.action.fen)}">${esc(p.action.label)}</button>
              <button data-back-question>Back to the question</button></span>` : ""}</p>`).join("")
          : `<p class="muted"><span class="spinner"></span>Writing the teacher's script…</p>
             ${tm ? `<p><strong>Watch out for.</strong> ${esc(tm.move)}: ${esc(tm.why)}.</p>` : ""}`}
        <p class="small muted">${esc(w.advice)}</p>
      </div>
      ${humanCard()}
      <div class="live-card compose-card">
        <h3>Compose from this position</h3>
        <p class="small muted">The ideas here (the best move and what players at ${L.rating} want to play), each in a position
          where it works and one where it fails, one detail different. Use a pair as the next question. Takes 10–30 s.</p>
        <button id="lv-compose">Compose by ideas</button>
        <div id="lv-compose-out">${L.composeFen === L.fen && L.composeHtml ? L.composeHtml : ""}</div>
      </div>
      <details class="live-details"><summary>Details for the teacher (evaluation, likely moves, elements)</summary>
      <div class="live-grid">
        <div class="live-card">
          <h3>Teacher only</h3>
          <dl class="kv">
            <dt>Who is better</dt><dd>${esc(evalWords(ev.display_white))} · best move <strong>${answerMv(ev.best_move, ev.best_uci)}</strong>
              ${ev.depth === "full" ? "" : `<span class="small muted">checking…</span>`}
              <button data-best-defence class="small">Best defence after ${esc(ev.best_move)}</button></dd>
            ${ev.equally_good && ev.equally_good.length ? `<dt>Equally good</dt><dd>${ev.equally_good.map((m) => answerMv(m)).join(", ")} <span class="small muted">(as good as the best move: accept these too)</span></dd>` : ""}
            <dt>Main line</dt><dd class="small">${(ev.pv || []).map((m, i) => mv(m, `data-line="${i}"`)).join(" ")}</dd>
            <dt>Chance to find it</dt><dd>${pct(full ? full.p_find_best : f.p_find_best)} of players at ${L.rating}</dd>
            ${tm ? `<dt>Tempting mistake</dt><dd><strong>${answerMv(tm.move, tm.uci)}</strong> (${pct(tm.probability)} play it): ${esc(tm.why)}</dd>` : ""}
          </dl>
        </div>
        <div class="live-card">
          <h3>How long to wait</h3>
          <p><strong>${esc(w.verdict)}</strong>. ${esc(w.advice)}</p>
          ${w.find_curve ? `<p class="small">Chance to find it with ${w.find_curve.map((c) => `${fmtS(c.seconds_available)}: ${pct(c.p_find)}`).join(" · ")}</p>` : ""}
          <p class="small muted">Source: ${esc(w.source)}</p>
        </div>
      </div>
      <div class="live-card">
        <h3>Likely moves at ${L.rating} <span class="small muted">· click a move to play it as the student's answer</span></h3>
        <table><thead><tr><th>Move</th><th>${f.compare_model ? "CircleChess" : "Chosen by"}</th>${f.compare_model ? `<th title="${esc(f.compare_model)}, for comparison only">Maia</th>` : ""}<th>Compared with the best</th><th></th></tr></thead><tbody>
          ${f.likely_moves.map((m) => `<tr class="cand" data-uci="${m.uci}"><td><strong>${esc(m.move)}</strong></td><td>${pct(m.probability)}</td>${f.compare_model ? `<td class="muted">${m.p_compare == null ? "—" : pct(m.p_compare)}</td>` : ""}
            <td>${m.loss ? lossWords(m.loss) : "best"}</td><td><span class="tag ${m.tag.replace(/ /g, "-")}">${esc(m.tag)}</span></td></tr>`).join("")}
        </tbody></table>
      </div>
      <div class="live-card">
        <h3>What to teach here ${full ? `<span class="small muted">(${esc(full.level.name)}: ${esc(full.level.style)})</span>` : ""}</h3>
        ${teach ? `<ol>${teach.map((d) => `<li><strong>${esc(d.approach)}</strong>. ${esc(d.characteristic)}<div class="small muted">${esc(d.evidence || "")}</div></li>`).join("")}</ol>
          <p class="small muted">Goal for the side to move: ${esc((full.goals[f.to_move][0] || {}).name || "—")}${(full.goals[f.to_move][0] || {}).plan ? ` · plan: ${esc(full.goals[f.to_move][0].plan)}` : ""}</p>`
          : `<p class="muted"><span class="spinner"></span>Working out what to teach…</p>`}
      </div>
      <div class="live-card">
        <h3>Five elements</h3>
        <table><thead><tr><th>Element</th><th>White</th><th>Black</th><th></th></tr></thead><tbody>
          ${f.elements.map((e) => `<tr><td>${esc(e.title)}</td><td>${e.white}</td><td>${e.black}</td><td class="small muted">${esc(e.verdict)}</td></tr>`).join("")}
        </tbody></table>
      </div>
      </details>
      <p class="small muted">Ready in ${f.seconds} s${full ? ` · script ${full.seconds} s${full.cached ? " (prepared)" : ""}` : ""} · human model: ${esc(f.human_model)}</p>`;
    if (wasOpen) document.querySelector("#lv-panel details").open = true;
    document.querySelectorAll("#lv-panel tr.cand").forEach((tr) => {
      tr.addEventListener("mouseenter", () => { if (state.fen === L.fen) setOverlays({ arrows: [uciArrow(tr.dataset.uci, "move")] }); });
      tr.addEventListener("mouseleave", () => { if (state.fen === L.fen) setOverlays({}); });
      tr.addEventListener("click", () => playAnswer(tr.dataset.uci).catch((e) => toast(e.message)));
    });
    document.querySelectorAll("#lv-panel [data-answer]").forEach((a) =>
      a.addEventListener("click", () => playAnswer(a.dataset.answer).catch((e) => toast(e.message))));
    document.querySelectorAll("#lv-panel [data-pass]").forEach((b) => b.addEventListener("click", () => {
      L.explore = true;                               // explore from here: no judging, the panel stays on the question
      setPosition(b.dataset.pass);
      $("#lv-status").textContent = "Showing the position with the other side to move. Play their idea on the board; the panel stays on the question.";
    }));
    document.querySelectorAll("#lv-panel [data-back-question]").forEach((b) => b.addEventListener("click", () => {
      L.explore = false; setPosition(L.fen);
    }));
    document.querySelectorAll("#lv-panel [data-best-defence]").forEach((b) => b.addEventListener("click", () => {
      $("#lv-answer").innerHTML = `<div class="live-card"><p class="muted"><span class="spinner"></span>Finding the defences…</p></div>`;
      showDefences(L.fen, L.ev.best_uci, L.rating, $("#lv-answer")).catch((e) => { $("#lv-answer").innerHTML = `<div class="flag">${esc(e.message)}</div>`; });
    }));
    $("#lv-compose").onclick = () => busy($("#lv-compose"), $("#lv-compose-out"), async () => {
      const fen = L.fen;
      $("#lv-compose-out").innerHTML = `<p class="muted small"><span class="spinner"></span>Finding the ideas and testing them (10–30 s)…</p>`;
      const r = await api("/compose/ideas", { fen, rating: L.rating });
      if (fen !== L.fen) return;
      L.composeFen = fen;
      L.composeHtml = r.ideas.length ? r.ideas.map((c) => `<div class="idea-card">${ideaCard(c, fen)}</div>`).join("")
        : `<p class="muted small">No idea here has a clear “works / fails” pair.</p>`;
      $("#lv-compose-out").innerHTML = L.composeHtml;
    });
    wireShow();
    linkMoves($("#lv-panel"), [L.fen]).catch(() => {});
    document.querySelectorAll("#lv-panel [data-line]").forEach((a) =>
      a.addEventListener("click", () => playLine(+a.dataset.line).catch((e) => toast(e.message))));
    renderHints();
  }

  function renderNudge() {
    const plan = L.full && L.full.nudges;
    if (!plan || !L.nudgeShown) { $("#lv-nudge").innerHTML = ""; return; }
    const shown = plan.steps.slice(0, L.nudgeShown), cur = shown[shown.length - 1], more = L.nudgeShown < plan.steps.length;
    $("#lv-nudge").innerHTML = `<div class="live-card nudge-card">
      <h3>Nudge ${L.nudgeShown} of ${plan.steps.length} <span class="small muted">after ${fmtS(cur.after_s)}: ${esc(plan.why)} (${pct(plan.p_find)})</span></h3>
      <p class="nudge-text">${cur.kind === "question" ? `Ask: “${esc(cur.text)}”` : `Hint: ${esc(cur.text)}`}
        ${cur.framework ? `<span class="small muted">(${esc(cur.framework)})</span>` : ""}</p>
      ${cur.action ? `<span class="row script-actions"><button data-pass="${esc(cur.action.fen)}">${esc(cur.action.label)}</button><button data-back-question>Back to the question</button></span>` : ""}
      ${shown.length > 1 ? `<details><summary class="small">Earlier nudges</summary><ol class="small">${shown.slice(0, -1).map((s) => `<li>${esc(s.text)}</li>`).join("")}</ol></details>` : ""}
      <div class="row"><button id="lv-nudge-next" ${more ? "" : "disabled"}>${more ? "Next nudge now" : "No more nudges"}</button>
        <button id="lv-nudge-hide">Hide</button></div></div>`;
    $("#lv-nudge-next").onclick = () => { if (L.nudgeShown < plan.steps.length) { L.nudgeShown++; renderNudge(); } };
    $("#lv-nudge-hide").onclick = () => { $("#lv-nudge").innerHTML = ""; };
    linkMoves($("#lv-nudge"), [L.fen]).catch(() => {});
    $("#lv-nudge").querySelectorAll("[data-pass]").forEach((b) => b.onclick = () => { L.explore = true; setPosition(b.dataset.pass); });
    $("#lv-nudge").querySelectorAll("[data-back-question]").forEach((b) => b.onclick = () => { L.explore = false; setPosition(L.fen); });
  }

  // the one feature that explains this position, chosen by the teacher engine
  function showCard() {
    const s = L.full && L.full.show;
    if (!s || !s.feature) return "";
    return `<div class="live-card show-card">
      <h3>Show this first: ${esc(s.title)}</h3>
      <p class="small muted">${esc(s.why)}</p>
      <p>${esc(s.text)}</p>
      <div class="row"><button data-show>${esc(s.action.label)}</button>
        ${s.action.type === "compare" ? `<button data-show-alt>Play ${esc(s.action.lines[1][0])} instead</button>` : ""}
        <button data-show-back>Back to the question</button></div>
      ${s.also && s.also.length ? `<p class="small muted">Also useful here: ${s.also.map((a) => esc(a.title)).join(" · ")}</p>` : ""}
    </div>`;
  }
  function wireShow() {
    const s = L.full && L.full.show, btn = document.querySelector("#lv-panel [data-show]");
    if (!s || !s.feature || !btn) return;
    const a = s.action, q = L.fen;
    const play = async (sans, side) => {
      const [line] = await linesFor([q], [sans]);
      if (line) demoLine({ ...line, side: side || line.side }, side === "them" ? "bad" : undefined);
    };
    btn.onclick = () => {
      if (a.type === "pass") { L.explore = true; setPosition(a.fen); $("#lv-status").textContent = "Showing the position with the other side to move; the panel stays on the question."; }
      else if (a.type === "line") play(a.sans, a.side).catch((e) => toast(e.message));
      else if (a.type === "compare") play(a.lines[0]).catch((e) => toast(e.message));
      else if (a.type === "heat") $("#lv-heat").click();
      else if (a.type === "compose") { $("#lv-compose").click(); $("#lv-compose").scrollIntoView({ block: "center" }); }
      else if (a.type === "defence") document.querySelector("#lv-panel [data-best-defence]").click();
    };
    const alt = document.querySelector("#lv-panel [data-show-alt]");
    if (alt) alt.onclick = () => play(a.lines[1], "them").catch((e) => toast(e.message));
    document.querySelector("#lv-panel [data-show-back]").onclick = () => backToQuestion(q);
  }

  function questionsCard() {
    const q = L.full && L.full.questions;
    if (!L.full) return `<div class="live-card questions-card"><h3>Questions to ask</h3><p class="muted small"><span class="spinner"></span>Choosing the questions…</p></div>`;
    if (!q || !q.frameworks || !q.frameworks.length) return "";
    return `<div class="live-card questions-card">
      <h3>Questions to ask</h3>
      <p class="small muted">${esc(q.why_this_order || "")}${q.student_gap ? ` <strong>${esc(q.student_gap)}</strong>` : ""}</p>
      ${q.frameworks.map((fw, i) => `<div class="fw">
        <div class="fw-head"><span class="fw-num">${i + 1}</span> <strong>${esc(fw.name)}</strong> <span class="small muted">${esc(fw.purpose)}</span></div>
        ${fw.questions.map((x) => `<div class="fw-q">
          <p class="fw-ask">“${esc(x.ask)}”</p>
          ${x.likely_wrong ? `<p class="small fw-wrong">Students will likely say: ${esc(x.likely_wrong)}</p>` : ""}
          <details><summary class="small">Answer</summary><p class="small">${esc(x.answer)}</p>
            ${x.follow_up ? `<p class="small">Then ask: “${esc(x.follow_up)}”</p>` : ""}</details>
          ${x.action ? `<span class="row script-actions"><button data-pass="${esc(x.action.fen)}">${esc(x.action.label)}</button>
            <button data-back-question>Back to the question</button></span>` : ""}
        </div>`).join("")}
      </div>`).join("")}
    </div>`;
  }

  function humanCard() {
    const h = L.human;
    if (!h) return `<div class="live-card"><h3>How players play this position</h3><p class="muted small"><span class="spinner"></span>Asking the CircleChess human model…</p></div>`;
    if (!h.available) return `<div class="live-card"><h3>How players play this position</h3><p class="muted small">${esc(h.note)}</p></div>`;
    return `<div class="live-card human-card">
      <h3>How players play this position <span class="small muted">CircleChess human model · ${esc(h.time_control)}</span></h3>
      <p>At ${h.rating}, <strong>${pct(h.p_good_move)}</strong> of players find a good move here${h.risk ? `; <strong>${pct(h.risk.mistake)}</strong> make a mistake (${pct(h.risk.blunder)} a serious one)` : ""}.
        ${h.typical_think_s != null ? `<span class="small muted">Typical thinking time: ${fmtS(h.typical_think_s)}.</span>` : ""}</p>
      <table><thead><tr><th>Move</th>${h.bands.map((b) => `<th${+b === h.rating ? ' class="cur-band"' : ""}>${b}</th>`).join("")}
        <th>Think time</th>${h.compare_model ? `<th title="${esc(h.compare_model)}, comparison only">Maia ${h.rating}</th>` : ""}<th></th></tr></thead><tbody>
        ${h.rows.map((m) => `<tr class="cand" data-uci="${m.uci}"><td><strong>${esc(m.move)}</strong></td>
          ${h.bands.map((b) => `<td${+b === h.rating ? ' class="cur-band"' : ""}>${pct(m.by_rating[b] || 0)}</td>`).join("")}
          <td class="small">${m.think_s != null ? fmtS(m.think_s) : "—"}</td>
          ${h.compare_model ? `<td class="muted">${m.maia == null ? "—" : pct(m.maia)}</td>` : ""}
          <td><span class="tag ${m.quality === "best" ? "best-move" : m.quality === "about as good" ? "good-alternative" : m.quality === "much worse" ? "blunder" : "inaccuracy"}">${esc(m.quality)}</span></td></tr>`).join("")}
      </tbody></table></div>`;
  }

  function renderHints() {
    const hints = L.hints;
    $("#lv-hints").innerHTML = `
      <div class="live-card">
        <h3>Hint ladder</h3>
        <div class="row">${[1, 2, 3, 4].map((n) => `<button data-hint="${n}" ${!hints || n > L.shown + 1 ? "disabled" : ""}
          class="${n <= L.shown ? "used" : ""}">${["Goal", "Element", "Area", "Move"][n - 1]} (${n})</button>`).join("")}
          <button id="lv-heat" title="Shade the area where the action is, without showing the move">Where to look (heat map)</button></div>
        ${L.heatMsg ? `<p class="small">${esc(L.heatMsg)}</p>` : ""}
        ${!hints ? `<p class="small muted"><span class="spinner"></span>Preparing hints…</p>` : ""}
        ${L.shown ? `<p class="small muted">What the student sees:</p><ol class="hint-list">${hints.slice(0, L.shown).map((h) =>
          `<li>${esc(h.text)} <span class="small muted">· evidence: ${esc(h.evidence)}</span></li>`).join("")}</ol>` : ""}
      </div>`;
    $("#lv-heat").onclick = () => busy($("#lv-heat"), null, async () => {
      const fen = L.fen, h = await api("/live/heat", { fen });
      if (fen !== L.fen) return;
      L.heatMsg = `What the student sees: ${h.message}`;
      if (state.fen !== fen) backToQuestion(fen);
      setOverlays({ heat: h.heat });
      renderHints();
    });
    document.querySelectorAll("#lv-hints [data-hint]").forEach((b) => b.addEventListener("click", async () => {
      const n = +b.dataset.hint;
      const h = await api("/live/hint", body({ level: n }));
      L.shown = Math.max(L.shown, n);
      if (h.squares) setOverlays({ highlight: h.squares });
      if (h.move) setOverlays({ arrows: [uciArrow(h.move, "good")] });
      renderHints();
    }));
  }

  async function openPanel(opts = {}) {
    L.cameFrom = opts.cameFrom || null; L.explore = false; L.demo = false; demoToken++;        // the move that led here, when the panel moved on after a move
    L.fen = state.fen; L.rating = rating(); L.base = base();
    L.fast = null; L.full = null; L.hints = null; L.shown = 0; L.lineFens = null; L.heatMsg = null;
    if (!opts.keepAnswer) $("#lv-answer").innerHTML = "";
    $("#lv-class-out").innerHTML = "";
    $("#lv-panel").innerHTML = `<p class="muted"><span class="spinner"></span>Opening the panel…</p>`;
    $("#lv-hints").innerHTML = "";
    const fen = L.fen;
    L.human = null;
    api("/live/human", body()).then((h) => { if (fen === L.fen) { L.human = h; renderPanel(); } })
      .catch(() => { if (fen === L.fen) { L.human = { available: false, note: "The CircleChess human model did not answer." }; renderPanel(); } });
    L.fast = await api("/live/panel", body());
    if (fen !== L.fen) return;
    L.hints = L.fast.hints;
    startTimer();
    renderPanel();
    $("#lv-class-box").classList.remove("hidden");
    $("#lv-status").textContent = "Panel open. Play the student's answer on the board.";
    try {
      const prev = opts.cameFrom && L.prevMove && L.prevMove.after === fen ? { prev_fen: L.prevMove.fen, last_move: L.prevMove.uci } : {};
      L.full = await api("/live/panel/full", body(prev));
      if (fen !== L.fen) return;
      L.hints = L.full.hints;
      renderPanel();
    } catch (e) { toast(e.message); }
  }

  // follow the board: any new position (a move, Load, Back) refreshes the panel for that position
  let followTimer = null;
  window.onPositionChange = (fen) => {
    if (L.calc) { syncCalc(fen); return; }
    if (L.demo) return;                              // a demonstration line: the panel stays on the question
    if (L.explore) { if (fen === L.fen) L.explore = false; return; }          // recording a line: the board shows the line, not a new question
    if (!$("#lv-follow").checked || !L.fen || fen === L.fen) return;
    if (L.lineFens && L.lineFens.has(fen)) return;    // stepping through the engine line: stay on the question
    clearTimeout(followTimer);
    followTimer = setTimeout(() => { if (state.fen === fen) busy($("#btn-lv-panel"), null, openPanel); }, 350);
  };

  async function onAnswer({ before, after, uci, san }) {
    if (L.calc) { recordCalc(before, after, uci, san); return; }
    if (before === L.fen) { L.nudgeShown = 999; $("#lv-nudge").innerHTML = ""; }   // the student answered: no more nudges
    if (L.explore) return;                            // exploring (e.g. the other side to move): nothing is judged
    if (!L.fen || before !== L.fen) return;           // only moves played from the position the panel shows
    const q = L.fen, qRating = L.rating;
    clearTimeout(followTimer);                        // the answer is judged; the panel stays on the question
    const seconds = L.t0 ? (Date.now() - L.t0) / 1000 : null;
    $("#lv-answer").innerHTML = `<div class="live-card"><p class="muted"><span class="spinner"></span>Checking ${esc(san)}…</p></div>`;
    try {
      const r = await api("/live/respond", body({ move: uci, seconds, hints_used: L.shown }));
      const good = ["best", "good"].includes(r.verdict);
      const allow = r.what_it_allows;
      // the idea to contrast: a recapture answers the previous move, so the idea worth teaching is that move
      const prev = L.prevMove && L.prevMove.after === q ? L.prevMove : null;
      const recapture = prev && uci.slice(2, 4) === prev.uci.slice(2, 4);
      const focus = recapture ? { fen: prev.fen, uci: prev.uci, san: prev.san } : (good ? { fen: q, uci, san: r.move } : null);
      $("#lv-answer").innerHTML = `
        <div class="live-card ${good ? "ok-card" : "bad-card"}">
          <h3>${q.split(" ")[1] === "w" ? "White" : "Black"} played ${esc(r.move)} · <span class="${good ? "pos" : "neg"}">${esc(r.verdict)}</span>${r.tempting_mistake ? " · the tempting mistake" : ""}</h3>
          <p><strong>Say to the student:</strong> ${esc(r.say_to_student)}</p>
          <ul>${r.teacher_notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul>
          <p class="small muted">Took ${seconds ? fmtS(seconds) : "—"} with ${r.hints_used} hint(s) · chosen by ${pct(r.chosen_by_at_rating)} at ${qRating}</p>
          <div class="row">
            <button id="lv-back">Back to the question</button>
            ${!good ? `<button id="lv-refute">Show what happens</button>` : ""}
            ${good ? `<button id="lv-defence">Best defence after ${esc(r.move)}</button>` : ""}
            ${focus ? `<button id="lv-contrast">Contrast: when ${esc(focus.san)} works and when not</button>` : ""}
          </div>
          <div id="lv-extra"></div>
        </div>`;
      const follow = $("#lv-follow").checked;
      $("#lv-back").onclick = () => { setPosition(q); if (!$("#lv-follow").checked) openPanel(); };
      $("#lv-answer").insertAdjacentHTML("beforeend", `<p class="small muted">${follow
        ? "The panel now shows the position after this move: the next move played is judged the same way."
        : "Turn on “Follow the board” to judge every move as the game goes on."}</p>`);
      if ($("#lv-refute")) $("#lv-refute").onclick = () => busy($("#lv-refute"), $("#lv-extra"), () => showConsequence(q, after, uci, qRating, $("#lv-extra")));
      if ($("#lv-defence")) $("#lv-defence").onclick = () => busy($("#lv-defence"), $("#lv-extra"), () => showDefences(q, uci, qRating, $("#lv-extra")));
      linkMoves($("#lv-answer"), [q, after]).catch(() => {});
      if ($("#lv-contrast")) $("#lv-contrast").onclick = () => busy($("#lv-contrast"), $("#lv-extra"), async () => {
        const c = await api("/live/contrast", { fen: focus.fen, move: focus.uci, rating: qRating });
        $("#lv-extra").innerHTML = ideaCard(c, focus.fen);
      });
      L.prevMove = { fen: q, uci, san: r.move, after };   // so the next move can be read as an answer to this one
      // move on: the position after the move becomes the next question, so the next move is judged too
      if (follow && state.fen === after) await openPanel({ keepAnswer: true, cameFrom: `${q.split(" ")[1] === "w" ? "" : "…"}${r.move}` });
    } catch (e) { $("#lv-answer").innerHTML = `<div class="flag">${esc(e.message)}</div>`; }
  }
  window.onBoardMove = onAnswer;

  // one idea: where it works and where it fails (shared with the Compose tab)
  function ideaCard(c, fen) {
    const works = c.works_in_question;
    const head = `<p><strong>${esc(c.move)}${c.idea_title ? ` · ${esc(c.idea_title)}` : ""}.</strong> ${esc(c.question_text || "")}
      <span class="small muted">${pct(c.p_human)} of players play it here.</span></p>`;
    if (!c.contrasts.length) return head + `<p class="muted small">${esc(c.abstain_reason || "No contrast found.")}</p>`;
    return head + c.contrasts.map((p) => `
      <div class="pair"><figure>${mini(fen)}<figcaption>${esc(c.move)} ${works ? "works" : "fails"} here</figcaption></figure>
        <figure>${mini(p.fen)}<figcaption>…${works ? "fails" : "works"} here (${esc(p.changed)})</figcaption></figure></div>
      <p class="small">${esc(p.explanation)}</p>
      <p class="small muted">${esc(p.human_note)}</p>
      <div class="row"><button data-use-contrast="${esc(p.fen)}">Use as the next question</button></div>`).join("");
  }
  window.ideaCard = ideaCard;
  document.addEventListener("click", (e) => {
    const b = e.target.closest("[data-use-contrast]");
    if (b) { setPosition(b.dataset.useContrast); document.querySelector('[data-tab="live"]').click(); openPanel(); }
  });

  // ---------------------------------------------------------------- calculation: position A -> position B
  const moveNo = (fen, k) => {                      // "1." / "1…" label for the k-th move of a line from fen
    const [, turn, , , , full] = fen.split(" ");
    const blackFirst = turn === "b", n = (+full || 1) + Math.floor((k + (blackFirst ? 1 : 0)) / 2);
    const white = blackFirst ? k % 2 === 1 : k % 2 === 0;
    return white ? `${n}.` : (k === 0 ? `${n}…` : "");
  };
  const lineText = (fen, sans) => sans.map((m, k) => `${moveNo(fen, k)}${m}`).join(" ");

  function startCalc() {
    L.calc = { start: state.fen, fens: [state.fen], moves: [], sans: [] };
    clearTimeout(followTimer);
    renderCalc();
  }
  function recordCalc(before, after, uci, san) {
    const c = L.calc, i = c.fens.indexOf(before);
    if (i < 0) return;
    c.fens.length = i + 1; c.moves.length = i; c.sans.length = i;
    c.fens.push(after); c.moves.push(uci); c.sans.push(san);
    renderCalc();
  }
  function syncCalc(fen) {                          // Back on the board shortens the line
    const c = L.calc, i = c.fens.indexOf(fen);
    if (i >= 0 && i < c.fens.length - 1) { c.fens.length = i + 1; c.moves.length = i; c.sans.length = i; renderCalc(); }
  }
  function renderCalc() {
    const c = L.calc;
    const side = c.start.split(" ")[1] === "w" ? "White" : "Black";
    $("#lv-calc").innerHTML = `<div class="live-card calc-card">
      <h3>Calculating from position A <span class="small muted">(${side} to move)</span></h3>
      <p>${c.sans.length ? `<strong>${esc(lineText(c.start, c.sans))}</strong>` : `<span class="muted">Play the line on the board: your moves and the replies you expect. Back removes the last move.</span>`}</p>
      <div class="row">
        <button class="primary" id="lv-calc-check" ${c.moves.length ? "" : "disabled"}>Check the line</button>
        <button id="lv-calc-undo" ${c.moves.length ? "" : "disabled"}>Undo last move</button>
        <button id="lv-calc-cancel">Cancel</button>
      </div></div>`;
    $("#lv-calc-check").onclick = () => busy($("#lv-calc-check"), null, checkCalc);
    $("#lv-calc-undo").onclick = () => setPosition(c.fens[c.fens.length - 2], { push: false });
    $("#lv-calc-cancel").onclick = () => { setPosition(c.start); L.calc = null; $("#lv-calc").innerHTML = ""; };
  }
  async function checkCalc() {
    const c = L.calc;
    $("#lv-calc").insertAdjacentHTML("beforeend", `<p class="muted" id="lv-calc-wait"><span class="spinner"></span>Checking ${c.moves.length} moves…</p>`);
    let r;
    try { r = await api("/live/calculate", { fen: c.start, moves: c.moves, rating: rating() }); }
    catch (e) { $("#lv-calc-wait").remove(); toast(e.message); return; }
    L.calc = null;                                  // recording ends; the result stays
    const A = c.start, B = r.end_fen;
    $("#lv-calc").innerHTML = `<div class="live-card calc-card">
      <h3>Calculation check: ${esc(lineText(A, r.steps.map((s) => s.move)))}</h3>
      ${r.say.map((t) => `<p>${esc(t)}</p>`).join("")}
      <div class="pair"><figure>${mini(A)}<figcaption>A · ${esc(evalWords(r.eval_a))}</figcaption></figure>
        <figure>${mini(B)}<figcaption>B · ${esc(evalWords(r.eval_b))}</figcaption></figure></div>
      <table><thead><tr><th>Move</th><th>Verdict</th><th>Stronger was</th><th>At ${r.rating}</th></tr></thead><tbody>
        ${r.steps.map((s, k) => `<tr class="${r.breaks_at === s.ply ? "calc-break" : ""}">
          <td>${moveNo(A, k)}<strong>${esc(s.move)}</strong> <span class="small muted">${s.mine ? "" : "(expected reply)"}</span></td>
          <td><span class="tag ${["best", "good"].includes(s.verdict) ? "best-move" : s.verdict}">${esc(s.verdict)}</span></td>
          <td>${s.best && s.loss > 0.03 ? `${esc(s.best.move)} <span class="small muted">${esc(s.best.line.slice(1, 4).join(" "))}</span>` : "—"}</td>
          <td class="small">${pct(s.chosen_by)} play ${esc(s.move)}${s.best && s.loss > 0.03 ? ` · ${pct(s.best.found_by)} find ${esc(s.best.move)}` : ""}</td></tr>`).join("")}
      </tbody></table>
      ${r.after_b.length ? `<p class="small">After B the best continuation is: ${esc(r.after_b.join(" "))}</p>` : ""}
      <div class="row">
        <button id="lv-calc-a">Show A</button><button id="lv-calc-b">Show B</button>
        ${r.after_b.length ? `<button id="lv-calc-after">Play on from B</button>` : ""}
        <button id="lv-calc-again">Calculate another line from A</button>
        <button id="lv-calc-close">Close</button>
      </div></div>`;
    const quietShow = (fen) => { L.lineFens = new Set([fen]); setPosition(fen); };
    $("#lv-calc-a").onclick = () => quietShow(A);
    $("#lv-calc-b").onclick = () => quietShow(B);
    if ($("#lv-calc-after")) $("#lv-calc-after").onclick = async () => {
      let fen = B; L.lineFens = new Set([B]); setPosition(B);
      for (const m of r.after_b) {
        const x = await api("/move", { fen, move: m }); fen = x.fen; L.lineFens.add(fen);
        setPosition(fen, { overlays: { arrows: [uciArrow(x.uci, "move")] } });
        await new Promise((res) => setTimeout(res, 600));
      }
    };
    $("#lv-calc-again").onclick = () => { L.lineFens = new Set([A]); setPosition(A); startCalc(); };
    $("#lv-calc-close").onclick = () => { $("#lv-calc").innerHTML = ""; };
  }
  $("#btn-lv-calc").onclick = startCalc;

  $("#btn-lv-panel").onclick = () => busy($("#btn-lv-panel"), null, openPanel);
  $("#btn-lv-prepare").onclick = () => busy($("#btn-lv-prepare"), null, async () => {
    const r = await api("/live/prepare", { fens: [state.fen], rating: rating() });
    $("#lv-status").textContent = r.queued ? "Preparing this position in the background (5–10 s)…" : "This position is already prepared.";
    if (r.queued) {
      const fen = state.fen, rt = rating();
      const poll = setInterval(async () => {
        const s = await api("/live/prepare/status", { fens: [fen], rating: rt });
        if (s.ready === s.total) { clearInterval(poll); $("#lv-status").textContent = "Prepared: the panel will now open instantly."; }
      }, 2000);
    }
  });
  $("#btn-lv-class").onclick = () => busy($("#btn-lv-class"), $("#lv-class-out"), async () => {
    const answers = $("#lv-class").value.split(/[\s,]+/).filter(Boolean);
    const r = await api("/live/class", body({ answers }));
    $("#lv-class-out").innerHTML = `<p><strong>${esc(r.summary)}</strong> (${esc(r.verdict)})</p>
      <table><thead><tr><th>Move</th><th>Class</th><th>Predicted at ${L.rating}</th></tr></thead><tbody>
      ${r.rows.map((x) => `<tr><td>${esc(x.move)}${x.is_best ? " ★" : ""}</td><td>${pct(x.class_share)}</td><td>${pct(x.predicted_share)}</td></tr>`).join("")}
      </tbody></table>`;
  });
})();
