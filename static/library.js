/* Board input: paste a FEN or a PGN. Every loaded FEN/PGN is kept in the saved list (server side, SQLite),
   and a PGN opens as a game you can step through move by move. */
(() => {
  const G = { game: null };   // {label, start, moves: [{san, uci, fen}]}
  const isFen = (t) => /^[pnbrqkPNBRQK1-8]+(\/[pnbrqkPNBRQK1-8]+){7}(\s|$)/.test(t);

  async function save(kind, text, label = "") {
    try { await api("/saved", { kind, text, label }); renderSaved(); } catch (e) { /* saving is a convenience */ }
  }

  async function loadFen(fen, { remember = true } = {}) {
    const v = await api("/legal", { fen });
    closeGame();
    setPosition(fen);
    if (!v.valid) toast("Position is not legal: " + v.status.join(", "));
    if (remember) save("fen", fen);
  }

  async function loadPgn(pgn, { remember = true, label = "" } = {}) {
    const g = await api("/pgn/parse", { pgn });
    G.course = null;                                  // set again by the caller for a course position
    G.game = { label: label || g.label, start: g.start_fen, moves: g.moves };
    $("#game-nav").classList.remove("hidden");
    $("#game-label").textContent = G.game.label;
    goTo(0);
    if (remember) save("pgn", pgn, g.label);
  }

  async function loadText(text, opts = {}) {
    text = text.trim();
    if (!text) return;
    try {
      if (isFen(text)) await loadFen(text, opts);
      else await loadPgn(text, opts);
    } catch (e) { toast((isFen(text) ? "Invalid FEN: " : "Could not read the PGN: ") + e.message); }
  }

  // ------------------------------------------------------------------ game navigation
  function fens() { return [G.game.start, ...G.game.moves.map((m) => m.fen)]; }
  function ply() { return G.game ? fens().indexOf(state.fen) : -1; }

  function goTo(i) {
    if (!G.game) return;
    const all = fens();
    i = Math.max(0, Math.min(all.length - 1, i));
    const m = G.game.moves[i - 1];
    setPosition(all[i], { overlays: m ? { arrows: [uciArrow(m.uci, "move")] } : {} });
    renderMoves();
  }

  function renderMoves() {
    if (!G.game) return;
    const cur = ply();
    const blackFirst = G.game.start.split(" ")[1] === "b";
    const n0 = +G.game.start.split(" ")[5] || 1;
    let html = "";
    G.game.moves.forEach((m, k) => {
      const white = blackFirst ? k % 2 === 1 : k % 2 === 0;
      const num = n0 + Math.floor((k + (blackFirst ? 1 : 0)) / 2);
      if (white) html += `<span class="mvnum">${num}.</span>`;
      else if (k === 0) html += `<span class="mvnum">${num}…</span>`;
      html += `<a class="gm ${cur === k + 1 ? "cur" : ""}" data-ply="${k + 1}">${esc(m.san)}</a> `;
    });
    $("#game-moves").innerHTML = html || `<span class="muted small">No moves: only the start position.</span>`;
    $("#game-moves").querySelectorAll("[data-ply]").forEach((a) => a.onclick = () => goTo(+a.dataset.ply));
    const c = $("#game-moves .cur");
    if (c) c.scrollIntoView({ block: "nearest" });
  }

  function closeGame() { G.game = null; G.course = null; $("#game-nav").classList.add("hidden"); }

  $("#gn-first").onclick = () => goTo(0);
  $("#gn-prev").onclick = () => goTo(Math.max(0, ply() - 1));
  $("#gn-next").onclick = () => goTo(ply() < 0 ? 0 : ply() + 1);
  $("#gn-last").onclick = () => G.game && goTo(G.game.moves.length);
  $("#gn-close").onclick = closeGame;
  document.addEventListener("keydown", (e) => {
    if (!G.game || /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement.tagName)) return;
    if (e.key === "ArrowLeft") { e.preventDefault(); $("#gn-prev").click(); }
    if (e.key === "ArrowRight") { e.preventDefault(); $("#gn-next").click(); }
  });

  // keep the move list highlight right when the board changes some other way (a move, Back)
  const prevChange = window.onPositionChange;
  window.onPositionChange = (fen) => {
    if (prevChange) prevChange(fen);
    if (G.game) renderMoves();
  };

  // ------------------------------------------------------------------ the Load box and the saved list
  $("#btn-load").onclick = () => loadText($("#fen").value);
  $("#fen").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && isFen($("#fen").value.trim())) { e.preventDefault(); $("#btn-load").click(); }
  });
  $("#fen").addEventListener("paste", () => setTimeout(() => {
    if (!isFen($("#fen").value.trim())) $("#fen").rows = 6;     // room for a pasted PGN
  }, 0));
  $("#fen").addEventListener("blur", () => { $("#fen").rows = 1; });

  async function renderSaved() {
    let rows = [];
    try { rows = await api("/saved"); } catch (e) { return; }
    $("#saved-count").textContent = rows.length ? `(${rows.length})` : "";
    $("#saved-list").innerHTML = rows.length ? rows.map((r) => `
      <div class="saved-row" data-id="${r.id}">
        <span class="tag">${r.kind === "pgn" ? "Game" : "Position"}</span>
        <a class="saved-open" data-id="${r.id}" title="${esc(r.text.slice(0, 300))}">${esc(r.label)}</a>
        <span class="muted small">${new Date(r.created * 1000).toLocaleDateString()}</span>
        <button class="saved-del" data-id="${r.id}" title="Remove from the list">✕</button>
      </div>`).join("")
      : `<p class="muted small">Nothing saved yet: every FEN or PGN you load appears here.</p>`;
    $("#saved-list").querySelectorAll(".saved-open").forEach((a) => a.onclick = () => {
      const r = rows.find((x) => x.id === +a.dataset.id);
      loadText(r.text, { remember: true, label: r.kind === "pgn" ? r.label : "" });
    });
    $("#saved-list").querySelectorAll(".saved-del").forEach((b) => b.onclick = async () => {
      await fetch(`/saved/${b.dataset.id}`, { method: "DELETE" });
      renderSaved();
    });
  }
  renderSaved();

  // side by side with the self tutor: open the board position there; accept ?fen= from it
  const tb = document.getElementById("btn-lv-tutor");
  if (tb) tb.onclick = () => {
    const r = $("#lv-rating").value, c = G.course;
    // a course position shown at its puzzle position: open the course puzzle itself (lead-in, solution, moments)
    const atPuzzle = c && G.game && ply() === c.puzzlePly;
    window.open(atPuzzle ? `/tutor?course=${encodeURIComponent(c.course)}&module=${encodeURIComponent(c.module)}&index=${c.index}&rating=${r}`
      : `/tutor?fen=${encodeURIComponent(state.fen)}&rating=${r}`, "selftutor");
  };
  const qs = new URLSearchParams(location.search), qf = qs.get("fen");
  if (qs.get("course")) {                            // a course position: the truncated PGN, at the solving position
    api(`/v1/courses/${encodeURIComponent(qs.get("course"))}/${encodeURIComponent(qs.get("module"))}/${+qs.get("index") || 0}/pgn`)
      .then(async (r) => {
        await loadPgn(r.pgn, { remember: false });
        const puzzlePly = r.check && r.check.lead_in ? 1 : 0;
        G.course = { course: qs.get("course"), module: qs.get("module"), index: +qs.get("index") || 0, puzzlePly };
        goTo(puzzlePly);
      })
      .catch((e) => toast("Could not open the course position: " + e.message));
  } else if (qf) loadText(qf, { remember: false });
})();

/* Compose tab: compose by ideas */
(() => {
  const btn = document.getElementById("btn-compose-ideas");
  if (!btn) return;
  btn.onclick = () => busy(btn, $("#compose-ideas-out"), async () => {
    const fen = state.fen;
    $("#compose-ideas-out").innerHTML = `<p class="muted"><span class="spinner"></span>Finding the ideas and simulating them (10–30 s)…</p>`;
    const r = await api("/compose/ideas", { fen, rating: +$("#ci-rating").value || 1400 });
    $("#compose-ideas-out").innerHTML = `<p class="small muted">Human model: ${esc(r.human_model)} · ${esc(r.evaluator)}</p>`
      + r.ideas.map((c) => `<div class="live-card idea-card">${window.ideaCard(c, fen)}</div>`).join("");
  });
})();
