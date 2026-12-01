/* Position intelligence view: goals · threats · traps · resources · constraints · plans · compare · predict */
(() => {
  let R = null; // last report
  const sec = () => document.querySelector("#pos-subtabs .active")?.dataset.sec || "goals";
  const LABEL = { R: "relevance", F: "feasibility", B: "benefit", U: "urgency", D: "durability", C: "cost", K: "counterplay risk" };
  const metricChips = (g) => ["R", "F", "B", "U", "D", "C", "K"].map((k) => `<span title="${LABEL[k]}">${k} ${g[k] ?? "—"}</span>`).join("");
  const tags = (arr) => (arr || []).map((m) => `<span class="tag">${esc(m)}</span>`).join(" ");

  function summary(r) {
    const p = r.practical;
    return `
      <div class="tiles">
        <div class="tile"><div class="k">Evaluation (White)</div><div class="v">${esc(r.evaluation.display_white)}</div></div>
        <div class="tile"><div class="k">Practical</div><div class="v" style="font-size:16px">${esc(p.label)}</div></div>
        <div class="tile"><div class="k">Find acceptable move @${r.rating}</div><div class="v">${pct(p.p_find_acceptable)}</div>
          ${r.models && r.models.compare ? `<div class="small muted">Maia: ${pct(r.models.p_find_acceptable_compare)}</div>` : ""}</div>
        <div class="tile"><div class="k">Acceptable moves</div><div class="v">${p.acceptable_moves.length}</div></div>
        <div class="tile"><div class="k">Ease</div><div class="v">${pct(p.ease)}</div></div>
      </div>
      ${r.provenance.human_model.includes("heuristic") ? `<div class="flag">Human likelihoods come from the heuristic stand-in: the human model service is not running.</div>` : ""}
      ${r.models && r.models.compare ? `<details class="models-box" open><summary class="small">Human models compared: ${esc(r.models.primary)} (used) vs ${esc(r.models.compare)} (comparison only)</summary>
        <table><thead><tr><th>Move</th><th>${esc(r.models.primary)}</th><th>${esc(r.models.compare)}</th><th>Loss</th><th></th></tr></thead><tbody>
        ${r.models.rows.map((m) => `<tr><td><strong>${esc(m.move)}</strong></td><td>${pct(m.primary)}</td><td class="muted">${m.compare == null ? "—" : pct(m.compare)}</td>
          <td>${m.loss ? "−" + pct(m.loss) : "0"}</td><td><span class="tag ${m.tag.replace(/ /g, "-")}">${esc(m.tag)}</span></td></tr>`).join("")}
        </tbody></table></details>` : ""}
      <h3>What to teach (${esc(r.level.name)}: ${esc(r.level.style)})</h3>
      ${r.teaching_decisions.map((d) => `<div class="decision"><div class="ap">${esc(d.approach)} <span class="tag">${esc(d.experience)}</span></div>
        <div class="ch">${esc(d.characteristic)}</div><div class="small">${esc(d.evidence)}</div></div>`).join("")}
      <details><summary class="small muted">The ten teaching dimensions</summary><dl class="kv">${Object.entries(r.values).map(([k, v]) =>
        `<dt>${esc(k)}</dt><dd>${esc(v || "—")}</dd>`).join("")}</dl></details>
      <details><summary class="small muted">Why this position is ${esc(p.label)}</summary>
        <div class="two"><div><h3>Makes it easier</h3><ul class="list small">${p.reasons_easy.map((x) => `<li>${esc(x)}</li>`).join("") || "<li>—</li>"}</ul></div>
        <div><h3>Makes it harder</h3><ul class="list small">${p.reasons_hard.map((x) => `<li>${esc(x)}</li>`).join("") || "<li>—</li>"}</ul></div></div></details>`;
  }

  function ladder(h) {
    if (!h) return "";
    const d = h.desired_position || {};
    return `<ol class="ladder">
      <li><span class="lv">Strategic goal</span>${esc(h.goal)}</li>
      <li><span class="lv">Strategic plan</span>${esc(h.plan)}</li>
      <li><span class="lv">Required conditions</span>${h.conditions.map((c) => `<div class="small"><span class="st-${esc(c.status).replace(/ /g, "-")}">●</span> ${esc(c.text)} <span class="muted">(${esc(c.status)}${c.evidence ? ": " + esc(c.evidence) : ""})</span></div>`).join("")}</li>
      <li><span class="lv">Actions</span><span class="moves">${esc((h.actions || []).join(" ")) || "—"}</span></li>
      <li><span class="lv">Desired position</span>${esc(d.metric)}: ${d.before ?? "?"} → ${d.after ?? "?"} ${d.reached ? "<span class='pos'>(reached)</span>" : "<span class='muted'>(partial)</span>"}</li>
      <li><span class="lv">Exploitation</span>${esc(h.exploitation)}</li></ol>`;
  }

  function goalsSection(r) {
    const col = (side) => `<div><h3>${side}'s goals${side === r.to_move ? " (to move)" : ""}</h3>${r.goals.goals[side].map((g, i) => `
      <div class="goal-row" data-side="${side}" data-id="${esc(g.id)}">
        <div><div class="cat">${esc(g.category)}${i === 0 ? " · primary" : ""}</div><strong>${esc(g.name)}</strong>
          <div class="small muted">${esc(g.relevance_evidence)}</div></div>
        <div style="text-align:right"><div class="small muted">G</div><strong>${g.G}</strong></div>
        <div class="metrics">${metricChips(g)}</div></div>`).join("")}</div>`;
    return `<div class="two">${col("white")}${col("black")}</div>
      ${r.goals.conflicts.length ? `<h3>Strategic conflict</h3>${r.goals.conflicts.map((c) => `<div class="hint small"><strong>White:</strong> ${esc(c.white)} · <strong>Black:</strong> ${esc(c.black)}<br>${esc(c.explanation)}</div>`).join("")}` : ""}
      <p class="small muted">${esc(r.goals.note)} Click a goal to see its current, desired, failed and idealised positions.</p>
      <div id="goal-detail"></div>`;
  }

  async function showGoal(side, id) {
    const box = document.querySelector("#goal-detail");
    box.innerHTML = `<p class="muted"><span class="spinner"></span>Composing goal positions…</p>`;
    try {
      const c = await api("/goals/compose", { fen: R.fen, goal_id: id, side });
      const P = c.positions;
      const fig = (p, label) => p ? `<figure>${mini(p.fen)}<figcaption>${label}<br>${esc(p.classification || "")}</figcaption></figure>` :
        `<figure><div class="muted small" style="aspect-ratio:1;display:grid;place-items:center;border:1px dashed var(--border);border-radius:6px">none found</div><figcaption>${label}</figcaption></figure>`;
      box.innerHTML = `<h3>${esc(c.goal.name)} — ${esc(side)}</h3>
        <div class="quad">${fig(P.current, "Current")}${fig(P.desired, "Desired")}${fig(P.failed, "Failed")}${fig(P.idealised, "Idealised")}</div>
        ${P.desired ? `<p class="small">${esc(P.desired.text)}</p>` : ""}
        ${P.failed ? `<p class="small neg">${esc(P.failed.text)}</p>` : `<p class="small muted">Careless pursuit found no failure line, so the goal holds up here.</p>`}
        <p class="small muted">${esc(P.idealised.note)}</p>
        <p><strong>Route ${c.route_viable ? "<span class='pos'>viable</span>" : "<span class='neg'>not verified</span>"}</strong></p>
        ${ladder(c.hierarchy)}
        <div class="actions">${P.desired ? `<button data-load="desired">Show desired on board</button>` : ""}<button data-load="idealised">Show idealised</button>
          ${P.failed ? `<button data-load="failed">Show failed</button>` : ""}<button class="ok-btn" data-ok>Approve</button><button class="no-btn" data-no>Reject</button></div>`;
      box.querySelectorAll("[data-load]").forEach((b) => b.onclick = () => setPosition(P[b.dataset.load].fen));
      box.querySelector("[data-ok]").onclick = () => sendFeedback("goal", "approve", R.fen, c);
      box.querySelector("[data-no]").onclick = () => sendFeedback("goal", "reject", R.fen, c);
    } catch (e) { box.innerHTML = `<div class="flag">${esc(e.message)}</div>`; }
  }

  const lineRow = (x, extra) => `<li><strong>${esc(x.move || x.capture || x.preparatory_move)}</strong> ${extra ? esc(extra) : ""} ${tags(x.motifs)}
     <span class="moves small">${esc((x.line || x.refutation || []).join(" "))}</span>
     ${x.detail && x.detail.length ? `<div class="small muted">${esc(x.detail.join("; "))}</div>` : ""}</li>`;

  function threatsSection(r) {
    const t = r.tactics, ag = t.threats.against_us, ou = t.threats.ours;
    return `<div class="two"><div><h3>Opponent threatens</h3><ul class="list">${ag.threats.map((x) => lineRow(x, `(${x.eval_if_allowed} if allowed)`)).join("") || "<li class='muted'>No direct threats.</li>"}</ul>
        ${ag.loose_targets?.length ? `<p class="small">Our loose pieces: ${esc(ag.loose_targets.join(", "))}</p>` : ""}</div>
      <div><h3>Our threats (if we moved twice)</h3><ul class="list">${ou.threats.map((x) => lineRow(x)).join("") || "<li class='muted'>None.</li>"}</ul></div></div>
      <h3>Tactical opportunities now</h3><ul class="list">${t.opportunities.map((x) => lineRow(x, `${x.eval}, +${x.gain_vs_quiet}cp vs quiet play`)).join("") || "<li class='muted'>No forcing sequence beats quiet play.</li>"}</ul>
      <h3>Latent tactics (after a preparatory move)</h3><ul class="list">${t.latent.map((x) => `<li><strong>${esc(x.preparatory_move)}</strong> prepares <strong>${esc(x.threatens)}</strong> ${tags(x.motifs)} <span class="small moves">${esc(x.line.join(" "))}</span></li>`).join("") || "<li class='muted'>None found.</li>"}</ul>
      ${ag.threats.length && ou.threats.length ? `<div class="hint small">Both sides have forcing ideas, so move order matters.</div>` : ""}`;
  }

  function trapsSection(r) {
    const T = r.tactics.traps;
    return `${T.primary_teaching_opportunity ? `<div class="hint"><strong>Primary teaching opportunity:</strong> ${esc(T.primary_teaching_opportunity)}</div>` : ""}
      <p class="small muted">Trap score T = P(a ${T.rating} player chooses it) × L(expected-score loss) × C(confidence the loss has a tactical cause). Human model: ${esc(T.human_model)}</p>
      <table><thead><tr><th>Move</th><th>Chosen by</th><th>Loss</th><th>Kind</th><th>T</th><th></th></tr></thead><tbody>
      ${T.traps.map((t, i) => `<tr class="cand" data-i="${i}"><td><strong>${esc(t.move)}</strong></td><td>${pct(t.probability)}</td>
        <td class="neg">${t.eval_loss_pawns != null ? t.eval_loss_pawns.toFixed(1) + " pawns" : pct(t.loss)}</td><td>${esc(t.kind)}</td><td>${t.trap_score}</td>
        <td><button data-rm="${i}">Remove trap</button></td></tr>`).join("")}
      ${T.sound_alternatives.map((t) => `<tr><td>${esc(t.move)}</td><td>${pct(t.probability)}</td><td>0.0</td><td class="pos">sound</td><td></td><td></td></tr>`).join("")}</tbody></table>
      <p class="small muted">Click a row to see why it is a trap.</p>
      <div id="trap-detail"></div>
      <div class="actions"><button id="btn-trap-create">Create a trap from this position</button><button id="btn-trap-iso">Isolate the motif</button></div>
      <div id="trap-compose"></div>`;
  }

  function trapDetail(t) {
    const e = t.explanation;
    if (!e) return "";
    return `<h3>Why ${esc(t.move)} is a trap</h3><ol class="ladder">
      <li><span class="lv">Attraction</span>${esc(e.attraction)} (${pct(t.probability)} of players choose it)</li>
      <li><span class="lv">Hidden relationship</span>${esc(e.hidden_relationship)}</li>
      <li><span class="lv">Trigger</span>${esc(e.trigger)}</li>
      <li><span class="lv">Consequence</span>${esc(e.consequence)}</li>
      <li><span class="lv">Refutation</span><span class="moves">${esc(e.refutation)}</span></li>
      <li><span class="lv">Prevention</span>${esc(e.prevention)}</li>
      <li><span class="lv">Comparison</span>Use “Remove trap” to compose the position where ${esc(t.move)} works.</li></ol>`;
  }

  async function composeTactic(mode, move) {
    const box = document.querySelector("#trap-compose");
    box.innerHTML = `<p class="muted"><span class="spinner"></span>Composing…</p>`;
    try {
      const c = await api("/tactics/compose", { fen: R.fen, mode, move, rating: R.rating });
      if (!c.positions.length) { box.innerHTML = `<div class="flag">No verified composition found (${esc(mode)}).</div>`; return; }
      box.innerHTML = `<div class="cards">${c.positions.map((p, i) => `<div class="card"><div class="pair"><figure>${mini(R.fen)}<figcaption>Original</figcaption></figure>
        <figure>${mini(p.fen)}<figcaption>${esc(p.classification)}</figcaption></figure></div>
        <p class="small">${esc(p.text || (p.removed ? "Removed: " + p.removed.join(", ") : ""))}</p><button data-l="${i}">Load</button></div>`).join("")}</div>`;
      box.querySelectorAll("[data-l]").forEach((b) => b.onclick = () => { state.lastCompose = c.positions[+b.dataset.l].fen; setPosition(state.lastCompose); });
    } catch (e) { box.innerHTML = `<div class="flag">${esc(e.message)}</div>`; }
  }

  function resourcesSection(r) {
    const t = r.tactics;
    return `<h3>Hidden resources</h3><ul class="list">${t.resources.map((x) => `<li><strong>${esc(x.move)}</strong> <span class="tag">${esc(x.kind)}</span> ${x.only_move ? '<span class="tag">only move</span>' : ""} — found by ${pct(x.probability)} · ${esc(x.eval)} <span class="small moves">${esc(x.line.join(" "))}</span></li>`).join("") || "<li class='muted'>None: the strong moves are also the natural ones.</li>"}</ul>
      <h3>Poisoned material</h3><ul class="list">${t.poisoned.map((x) => `<li><strong>${esc(x.capture)}</strong> takes the ${esc(x.target)} but loses ${pct(x.loss)} ${tags(x.motifs)} <span class="small moves">${esc(x.refutation.join(" "))}</span></li>`).join("") || "<li class='muted'>No poisoned captures.</li>"}</ul>
      <h3>Tactical transformations</h3><ul class="list">${t.transformations.map((x) => `<li><strong>${esc(x.move)}</strong> <span class="tag">${esc(x.type)}</span> ${esc(x.eval)} <span class="small moves">${esc(x.line.join(" "))}</span>${x.enables.length ? ` → enables ${esc(x.enables.join(", "))}` : ""}</li>`).join("") || "<li class='muted'>None.</li>"}</ul>`;
  }

  function constraintsSection(r) {
    const deps = r.tactics.dependencies;
    const dep = (s) => {
      const d = deps[s];
      const items = [...d.pins.map((p) => `<li>Pinned: ${esc(p)}</li>`),
        ...d.sole_defenders.map((x) => `<li>The ${esc(x.defender)} is the only guard of the ${esc(x.guards)}</li>`),
        ...d.overloaded.map((o) => `<li>Overloaded: ${esc(o.defender)} guards ${esc(o.guards.join(", "))}</li>`)];
      return `<div><h3>${s}: defensive dependencies</h3><ul class="list small">${items.join("") || "<li class='muted'>None.</li>"}</ul></div>`;
    };
    return `<h3>What prevents the strategic plan?</h3>${r.obstacles.map((o) => `
      <div class="card" style="margin:8px 0"><ol class="ladder">
        <li><span class="lv">Strategic goal</span>${esc(o.goal)}</li>
        <li><span class="lv">Desired action</span><strong>${esc(o.desired_action)}</strong> ${o.status === "executable now" ? '<span class="pos">— sound now</span>' : `<span class="neg">— loses ${pct(o.loss_now)}</span>`}</li>
        ${o.obstacle ? `<li><span class="lv">Tactical obstacle</span>${tags(o.obstacle.motifs)} <span class="moves">${esc(o.obstacle.refutation.join(" "))}</span>${o.obstacle.detail.length ? `<div class="small muted">${esc(o.obstacle.detail.join("; "))}</div>` : ""}</li>` : ""}
        ${o.preparation ? `<li><span class="lv">Preparatory action</span><strong>${esc(o.preparation.move)}</strong> (reply ${esc(o.preparation.reply)})</li>` : ""}
        ${o.reassessment ? `<li><span class="lv">Reassessment</span>${esc(o.reassessment)}</li>` : ""}
        ${o.execution ? `<li><span class="lv">Goal execution</span>${esc(o.execution)}</li>` : ""}
      </ol>${o.preparation ? `<button data-prep="${esc(o.preparation.fen)}">Show position after preparation</button>` : ""}</div>`).join("") || "<p class='muted'>No goal-advancing action to test for the side to move.</p>"}
      <h3>Move-order traps</h3><ul class="list">${r.tactics.move_order.map((m) => `<li>${esc(m.text)}</li>`).join("") || "<li class='muted'>None found.</li>"}</ul>
      <div class="two">${dep("white")}${dep("black")}</div>`;
  }

  function plansSection(r) {
    return r.goals.goals[r.to_move].filter((g) => g.hierarchy).slice(0, 3).map((g) => `<div class="card" style="margin:8px 0">
      <div class="small muted">${esc(g.category)} · G ${g.G}</div>${ladder(g.hierarchy)}
      ${g.hierarchy.desired_position.fen ? `<button data-fen="${esc(g.hierarchy.desired_position.fen)}">Show desired position</button>` : ""}</div>`).join("") ||
      "<p class='muted'>No verified plans.</p>";
  }

  const compareSection = () => `<p class="muted">Two positions can share an evaluation and still differ in how hard they are to play.</p>
      <input id="prac-fen2" placeholder="Second FEN (defaults to last composed position)" spellcheck="false" style="width:100%">
      <div class="row"><button class="primary" id="btn-prac">Compare practical value</button></div><div id="prac-out"></div>`;

  async function practicalCompare() {
    const f2 = document.querySelector("#prac-fen2").value.trim() || state.lastCompose;
    const box = document.querySelector("#prac-out");
    if (!f2) { box.innerHTML = `<div class="flag">Enter a second FEN.</div>`; return; }
    box.innerHTML = `<p class="muted"><span class="spinner"></span>Comparing…</p>`;
    const c = await api("/practical", { fens: [R.fen, f2], rating: R.rating });
    box.innerHTML = `<div class="hint">${esc(c.verdict)}</div><div class="two">${c.positions.map((p, i) => `<div class="card">${mini(p.fen)}
      <h3>Position ${"AB"[i]} · ${esc(p.evaluation)}</h3><p><strong>${esc(p.label)}</strong>: ${pct(p.p_find_acceptable)} find an acceptable move</p>
      <ul class="list small">${p.reasons_easy.map((x) => `<li class="pos">+ ${esc(x)}</li>`).join("")}${p.reasons_hard.map((x) => `<li class="neg">− ${esc(x)}</li>`).join("")}</ul></div>`).join("")}</div>`;
  }

  async function predictSection() {
    const box = document.querySelector("#position-section");
    box.innerHTML = `<p class="muted"><span class="spinner"></span>Building goal → plan → move → consequence exercise…</p>`;
    const ex = await api("/goals/exercise", { fen: R.fen, rating: R.rating });
    const [g, p, m, c] = ex.stages;
    box.innerHTML = `
      <div class="step"><h4><span class="num">1</span>${esc(g.question)}</h4>${g.context ? `<p class="small muted">${esc(g.context)}</p>` : ""}
        <div class="opts" id="ex-goal">${g.options.map((o, i) => `<button data-i="${i}">${esc(o.text)}</button>`).join("")}</div><p class="small fb"></p></div>
      <div class="step"><h4><span class="num">2</span>${esc(p.question)}</h4><details><summary>Reveal the plan</summary><p>${esc(p.answer || "—")}</p>
        <ul class="list small">${(p.conditions || []).map((x) => `<li>${esc(x.text)} <span class="muted">(${esc(x.status)})</span></li>`).join("")}</ul></details></div>
      <div class="step"><h4><span class="num">3</span>${esc(m.question)}</h4><div class="opts" id="ex-move">${m.options.map((o, i) => `<button data-i="${i}">${esc(o.san)}</button>`).join("") || "<span class='muted small'>Not this side's move.</span>"}</div></div>
      <div class="step"><h4><span class="num">4</span>${esc(c.question)}</h4><details><summary>Reveal the destination</summary>
        ${c.answer && c.answer.fen ? mini(c.answer.fen) : ""}<p class="small">${esc(c.answer?.metric || "")}: ${c.answer?.before ?? "?"} → ${c.answer?.after ?? "?"}. Then: ${esc(c.exploitation || "")}</p></details></div>`;
    box.querySelectorAll("#ex-goal button").forEach((b) => b.onclick = () => {
      const o = g.options[+b.dataset.i]; b.classList.add(o.correct ? "right" : "wrong"); b.parentElement.nextElementSibling.textContent = o.feedback;
    });
    box.querySelectorAll("#ex-move button").forEach((b) => b.onclick = () => b.classList.add(m.options[+b.dataset.i].correct ? "right" : "wrong"));
  }

  function renderSection() {
    if (!R) return;
    const box = document.querySelector("#position-section"), s = sec();
    if (s === "predict") { predictSection().catch((e) => box.innerHTML = `<div class="flag">${esc(e.message)}</div>`); return; }
    box.innerHTML = { goals: goalsSection, threats: threatsSection, traps: trapsSection, resources: resourcesSection,
                      constraints: constraintsSection, plans: plansSection, compare: compareSection }[s](R);
    box.querySelectorAll(".goal-row").forEach((row) => row.onclick = () => showGoal(row.dataset.side, row.dataset.id));
    box.querySelectorAll("[data-fen],[data-prep]").forEach((b) => b.onclick = () => setPosition(b.dataset.fen || b.dataset.prep));
    if (s === "traps") {
      const T = R.tactics.traps.traps;
      box.querySelectorAll("tr.cand").forEach((tr) => tr.onclick = (ev) => {
        if (ev.target.dataset.rm !== undefined) return;
        const t = T[+tr.dataset.i];
        document.querySelector("#trap-detail").innerHTML = trapDetail(t);
        setOverlays({ arrows: [[t.uci.slice(0, 2), t.uci.slice(2, 4), "bad"]] });
      });
      box.querySelectorAll("[data-rm]").forEach((b) => b.onclick = () => composeTactic("trap_removal", T[+b.dataset.rm].move));
      document.querySelector("#btn-trap-create").onclick = () => composeTactic("trap_creation");
      document.querySelector("#btn-trap-iso").onclick = () => composeTactic("motif_isolation", T[0]?.move);
    }
    if (s === "compare") document.querySelector("#btn-prac").onclick = () => practicalCompare().catch((e) => toast(e.message));
  }

  document.querySelectorAll("#pos-subtabs button").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll("#pos-subtabs button").forEach((x) => x.classList.toggle("active", x === b));
    renderSection();
  }));

  document.querySelector("#btn-position").onclick = () => busy(document.querySelector("#btn-position"), document.querySelector("#position-summary"), async () => {
    document.querySelector("#position-section").innerHTML = "";
    R = await api("/position", { fen: state.fen, rating: +document.querySelector("#pos-rating").value });
    document.querySelector("#position-summary").innerHTML = summary(R);
    document.querySelector("#pos-subtabs").classList.remove("hidden");
    renderSection();
  });

  /* strategic goal timeline for a game (Game review tab) */
  const COLORS = ["#2f6f4f", "#2d6cb5", "#b7791f", "#8a4fb5", "#c2413a", "#3a8a8a", "#6b6f2f"];
  document.querySelector("#btn-track").onclick = () => busy(document.querySelector("#btn-track"), document.querySelector("#review-out"), async () => {
    const t = await api("/goals/track", { pgn: document.querySelector("#pgn").value });
    const ids = [...new Set([...t.timeline.white, ...t.timeline.black].map((s) => s.goal))];
    const bar = (segs) => `<div class="timeline">${segs.map((s) =>
      `<span title="${esc(s.name)} (moves ${s.from_move}–${s.to_move}): ${esc(s.status)}" style="flex:${Math.max(1, s.to_ply - s.from_ply + 1)};background:${COLORS[ids.indexOf(s.goal) % COLORS.length]}">${esc(s.name)}</span>`).join("")}</div>`;
    const list = (segs) => `<ul class="list small">${segs.map((s) => `<li><strong>Moves ${s.from_move}–${s.to_move}:</strong> ${esc(s.name)}: <em>${esc(s.status)}</em> <span class="tag">${esc(s.basis)}</span>
      ${s.annotations.map((a) => `<div class="muted">“${esc(a.comment)}” (${a.move_number}. ${esc(a.move)})</div>`).join("")}</li>`).join("")}</ul>`;
    document.querySelector("#review-out").innerHTML = `<h3>Strategic timeline · White</h3>${bar(t.timeline.white)}${list(t.timeline.white)}
      <h3>Strategic timeline · Black</h3>${bar(t.timeline.black)}${list(t.timeline.black)}<p class="small muted">${esc(t.note)}</p>`;
  });
})();
