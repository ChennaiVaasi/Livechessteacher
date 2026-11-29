/* Live teacher test bench: drives the /live/* API exactly as an integrating app would. */
(() => {
  const L = { fen: null, rating: 1400, base: 600, hints: null, shown: 0, t0: null, timer: null, full: null, fast: null };
  const rating = () => +$("#lv-rating").value || 1400;
  const base = () => +$("#lv-base").value || 600;
  const body = (extra = {}) => ({ fen: L.fen, rating: L.rating, base: L.base, ...extra });
  const fmtS = (s) => (s < 60 ? `${Math.round(s)} s` : `${Math.floor(s / 60)} min ${String(Math.round(s % 60)).padStart(2, "0")} s`);

  function startTimer() {
    clearInterval(L.timer);
    L.t0 = Date.now();
    L.timer = setInterval(() => {
      const el = $("#lv-timer");
      if (el) el.textContent = fmtS((Date.now() - L.t0) / 1000);
    }, 500);
  }

  function renderPanel() {
    const f = L.fast, full = L.full;
    if (!f) return;
    const ev = (full && full.evaluation) || f.evaluation;
    const tm = f.tempting_mistake;
    const w = f.wait;
    const teach = full ? full.what_to_teach : null;
    const script = full && full.script;
    const wasOpen = document.querySelector("#lv-panel details") && document.querySelector("#lv-panel details").open;
    $("#lv-panel").innerHTML = `
      <div class="live-card script-card">
        <h3>What to say <span class="live-timer" id="lv-timer">0 s</span></h3>
        ${script ? script.map((p) => `<p><strong>${esc(p.title)}.</strong> ${esc(p.text)}</p>`).join("")
          : `<p class="muted"><span class="spinner"></span>Writing the teacher's script…</p>
             ${tm ? `<p><strong>Watch out for.</strong> ${esc(tm.move)}: ${esc(tm.why)}.</p>` : ""}`}
        <p class="small muted">${esc(w.advice)}</p>
      </div>
      <details class="live-details"><summary>Details for the teacher (evaluation, likely moves, elements)</summary>
      <div class="live-grid">
        <div class="live-card">
          <h3>Teacher only</h3>
          <dl class="kv">
            <dt>Evaluation</dt><dd>${esc(ev.display_white)} (White) · best <strong>${esc(ev.best_move)}</strong>
              <span class="small muted">${ev.depth === "full" ? "full search" : "fast search, refining…"}</span></dd>
            ${ev.equally_good && ev.equally_good.length ? `<dt>Equally good</dt><dd>${esc(ev.equally_good.join(", "))} <span class="small muted">(within 3% expected score: accept these too)</span></dd>` : ""}
            <dt>Line</dt><dd class="small">${esc((ev.pv || []).join(" "))}</dd>
            <dt>Chance to find it</dt><dd>${pct(full ? full.p_find_best : f.p_find_best)} of players at ${L.rating}</dd>
            ${tm ? `<dt>Tempting mistake</dt><dd><strong>${esc(tm.move)}</strong> (${pct(tm.probability)} play it): ${esc(tm.why)}</dd>` : ""}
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
        <h3>Likely moves at ${L.rating}</h3>
        <table><thead><tr><th>Move</th><th>Chosen by</th><th>Loss</th><th></th></tr></thead><tbody>
          ${f.likely_moves.map((m) => `<tr class="cand" data-uci="${m.uci}"><td><strong>${esc(m.move)}</strong></td><td>${pct(m.probability)}</td>
            <td>${m.loss ? "−" + pct(m.loss) : "0"}</td><td><span class="tag ${m.tag.replace(/ /g, "-")}">${esc(m.tag)}</span></td></tr>`).join("")}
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
      <p class="small muted">Fast part ${f.seconds} s${full ? ` · full part ${full.seconds} s${full.cached ? " (prepared)" : ""}` : ""} · ${esc(f.human_model)} · ${esc(f.evaluator)}</p>`;
    if (wasOpen) document.querySelector("#lv-panel details").open = true;
    document.querySelectorAll("#lv-panel tr.cand").forEach((tr) => {
      tr.addEventListener("mouseenter", () => setOverlays({ arrows: [uciArrow(tr.dataset.uci, "move")] }));
      tr.addEventListener("mouseleave", () => setOverlays({}));
    });
    renderHints();
  }

  function renderHints() {
    const hints = L.hints;
    $("#lv-hints").innerHTML = `
      <div class="live-card">
        <h3>Hint ladder</h3>
        <div class="row">${[1, 2, 3, 4].map((n) => `<button data-hint="${n}" ${!hints || n > L.shown + 1 ? "disabled" : ""}
          class="${n <= L.shown ? "used" : ""}">${["Goal", "Element", "Area", "Move"][n - 1]} (${n})</button>`).join("")}</div>
        ${!hints ? `<p class="small muted"><span class="spinner"></span>Preparing hints…</p>` : ""}
        ${L.shown ? `<p class="small muted">What the student sees:</p><ol class="hint-list">${hints.slice(0, L.shown).map((h) =>
          `<li>${esc(h.text)} <span class="small muted">· evidence: ${esc(h.evidence)}</span></li>`).join("")}</ol>` : ""}
      </div>`;
    document.querySelectorAll("#lv-hints [data-hint]").forEach((b) => b.addEventListener("click", async () => {
      const n = +b.dataset.hint;
      const h = await api("/live/hint", body({ level: n }));
      L.shown = Math.max(L.shown, n);
      if (h.squares) setOverlays({ highlight: h.squares });
      if (h.move) setOverlays({ arrows: [uciArrow(h.move, "good")] });
      renderHints();
    }));
  }

  async function openPanel() {
    L.fen = state.fen; L.rating = rating(); L.base = base();
    L.fast = null; L.full = null; L.hints = null; L.shown = 0;
    $("#lv-answer").innerHTML = ""; $("#lv-class-out").innerHTML = "";
    $("#lv-panel").innerHTML = `<p class="muted"><span class="spinner"></span>Opening the panel…</p>`;
    $("#lv-hints").innerHTML = "";
    const fen = L.fen;
    L.fast = await api("/live/panel", body());
    if (fen !== L.fen) return;
    L.hints = L.fast.hints;
    startTimer();
    renderPanel();
    $("#lv-class-box").classList.remove("hidden");
    $("#lv-status").textContent = "Panel open. Play the student's answer on the board.";
    try {
      L.full = await api("/live/panel/full", body());
      if (fen !== L.fen) return;
      L.hints = L.full.hints;
      renderPanel();
    } catch (e) { toast(e.message); }
  }

  // follow the board: any new position (a move, Load, Back) refreshes the panel for that position
  let followTimer = null;
  window.onPositionChange = (fen) => {
    if (!$("#lv-follow").checked || !L.fen || fen === L.fen) return;
    clearTimeout(followTimer);
    followTimer = setTimeout(() => { if (state.fen === fen) busy($("#btn-lv-panel"), null, openPanel); }, 350);
  };

  async function onAnswer({ before, uci, san }) {
    if (!L.fen || before !== L.fen) return;           // only moves played from the question position
    clearTimeout(followTimer);                        // the answer is judged; the panel stays on the question
    const seconds = L.t0 ? (Date.now() - L.t0) / 1000 : null;
    $("#lv-answer").innerHTML = `<div class="live-card"><p class="muted"><span class="spinner"></span>Checking ${esc(san)}…</p></div>`;
    try {
      const r = await api("/live/respond", body({ move: uci, seconds, hints_used: L.shown }));
      const good = ["best", "good"].includes(r.verdict);
      const allow = r.what_it_allows;
      $("#lv-answer").innerHTML = `
        <div class="live-card ${good ? "ok-card" : "bad-card"}">
          <h3>Student played ${esc(r.move)} · <span class="${good ? "pos" : "neg"}">${esc(r.verdict)}</span>${r.tempting_mistake ? " · the tempting mistake" : ""}</h3>
          <p><strong>Say to the student:</strong> ${esc(r.say_to_student)}</p>
          <ul>${r.teacher_notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul>
          <p class="small muted">Took ${seconds ? fmtS(seconds) : "—"} with ${r.hints_used} hint(s) · chosen by ${pct(r.chosen_by_at_rating)} at ${L.rating}</p>
          <div class="row">
            <button id="lv-back">Back to the question</button>
            ${allow && allow.refutation_uci_first ? `<button id="lv-refute">Show the refutation</button>` : ""}
            ${good ? `<button id="lv-contrast">Make a contrast position</button>` : ""}
          </div>
          <div id="lv-extra"></div>
        </div>`;
      $("#lv-back").onclick = () => setPosition(L.fen);
      $("#lv-answer").insertAdjacentHTML("beforeend", `<p class="small muted">Play ${esc(r.verdict === "best" || r.verdict === "good" ? "the opponent's reply" : "on")} from here and the panel follows the new position.</p>`);
      if ($("#lv-refute")) $("#lv-refute").onclick = () => setOverlays({ arrows: [uciArrow(allow.refutation_uci_first, "bad")] });
      if ($("#lv-contrast")) $("#lv-contrast").onclick = () => busy($("#lv-contrast"), $("#lv-extra"), async () => {
        const c = await api("/compose", { seed_fen: L.fen, target_rating: L.rating, mode: "minimal_contrast", constraints: {}, output: { position_count: 1 } });
        if (!c.positions.length) { $("#lv-extra").innerHTML = `<p class="muted">${esc(c.abstain_reason)}</p>`; return; }
        const p = c.positions[0];
        $("#lv-extra").innerHTML = `<div class="pair"><figure>${mini(L.fen)}<figcaption>Question · best ${esc(p.seed_best_move)}</figcaption></figure>
          <figure>${mini(p.fen)}<figcaption>Contrast · best ${esc(p.best_move)}</figcaption></figure></div>
          <p class="small"><strong>${esc(p.mutation)}</strong>${p.contrast ? ` · ${esc(p.contrast)}` : ""}</p>
          <button id="lv-use-contrast">Use as the next question</button>`;
        $("#lv-use-contrast").onclick = () => { setPosition(p.fen); openPanel(); };
      });
    } catch (e) { $("#lv-answer").innerHTML = `<div class="flag">${esc(e.message)}</div>`; }
  }
  window.onBoardMove = onAnswer;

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
