/* Self Tutor: the student practises a position alone. Uses /tutor/* only: the server keeps the answers. */
(() => {
  if ("scrollRestoration" in history) history.scrollRestoration = "manual";   // always open at the top (course picker)
  window.scrollTo(0, 0);
  const T = {
    fen: DEFAULT_FEN, question: null, session: null, flipped: false, selected: null, overlays: {},
    t0: null, timer: null, nudgeTimes: [], nudgesAsked: 0, done: false, exploring: false, busy: false,
    tourStep: 0, walk: null, walkStop: null,
  };
  const sleep = (ms) => new Promise((res) => setTimeout(res, ms));
  const rating = () => +$("#t-rating").value || 1400;
  const student = () => ($("#t-student").value || "").trim() || null;
  try { $("#t-student").value = localStorage.getItem("tutor-student") || ""; } catch (e) { /* storage blocked */ }
  $("#t-student").addEventListener("change", () => { try { localStorage.setItem("tutor-student", $("#t-student").value.trim()); } catch (e) { /* ignore */ } });
  const fmtS = (s) => (s < 60 ? `${Math.round(s)} s` : `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, "0")}`);
  const sideOf = (fen) => (fen.split(" ")[1] === "w" ? "White" : "Black");

  // ------------------------------------------------------------------ board
  function render() {
    const heat = T.heat && T.fen === T.question ? { heat: T.heat } : {};
    $("#board").innerHTML = boardSVG(T.fen, { ...T.overlays, ...heat, flipped: T.flipped, selected: T.selected });
    $("#t-status").textContent = T.exploring ? `Exploring: ${sideOf(T.fen)} to move` : `${sideOf(T.fen)} to move`;
    $("#t-back-q").classList.toggle("hidden", !T.question || T.fen === T.question);
  }
  function show(fen, arrows) { T.fen = fen; T.selected = null; T.overlays = arrows ? { arrows } : {}; render(); }

  $("#board").addEventListener("click", async (ev) => {
    const t = ev.target.closest("[data-sq]"); if (!t || T.busy) return;
    const sq = t.dataset.sq;
    if (!T.selected) { if (parseFen(T.fen)[sq]) { T.selected = sq; render(); } return; }
    if (T.selected === sq) { T.selected = null; render(); return; }
    const from = T.selected; T.selected = null;
    let r;
    try { r = await api("/move", { fen: T.fen, from_sq: from, to_sq: sq }); }
    catch (e) { if (parseFen(T.fen)[sq]) T.selected = sq; render(); return; }
    const before = T.fen;
    show(r.fen, [[from, sq, "move"]]);
    if (before === T.question && !T.done && !T.exploring) {
      if (!T.session) {                                 // the position is still being prepared: not an answer yet
        show(before);
        say("One moment: the position is still being prepared. Play your move when the first question appears.", "tutor hint", null);
        return;
      }
      answer(r);
    }
  });
  $("#t-flip").onclick = () => { T.flipped = !T.flipped; render(); };
  $("#t-back-q").onclick = () => { T.exploring = false; T.playing = (T.playing || 0) + 1; show(T.question); };

  // ------------------------------------------------------------------ chat
  // ctx: the position the message talks about (default: the question). null = do not make moves clickable.
  function say(html, cls = "tutor", ctx) {
    const d = document.createElement("div");
    d.className = `msg ${cls}`;
    d.innerHTML = html;
    $("#t-chat").appendChild(d);
    const chat = $("#t-chat");                         // scroll the chat itself, never the whole page
    chat.scrollTo({ top: chat.scrollHeight, behavior: "smooth" });
    const fen = ctx === undefined ? T.question : ctx;
    if (fen && !cls.includes("student")) linkify(d, fen).catch(() => {});
    return d;
  }

  // ------------------------------------------------------------------ moves and squares in messages, live on the board
  const MV = "(?:O-O-O|O-O|[KQRBN]?[a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?[+#]?)";
  const NUM = String.raw`(?:\d+\.(?:\.\.)?\s*)?`;
  const SEQ_RE = new RegExp(String.raw`(?<![\w-])(` + NUM + MV + String.raw`(?:\s+` + NUM + MV + String.raw`)*)(?![\w])`, "g");
  const placement = (fen) => (fen || "").split(" ")[0];

  async function linkify(root, fen) {
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
      acceptNode: (n) => (n.parentElement.closest("button, .mv-link, .sq-link, .typing") ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT),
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
    root.querySelectorAll(".sq-link").forEach((sp) => {
      sp.onmouseenter = () => { T.hoverSave = T.overlays; T.overlays = { ...T.overlays, highlight: [sp.dataset.sq] }; render(); };
      sp.onmouseleave = () => { if (T.hoverSave) { T.overlays = T.hoverSave; T.hoverSave = null; render(); } };
    });
    if (!moves.length) return;
    const res = await api("/v1/board/lines", { fen, lines: moves.map((x) => x.sans) });
    moves.forEach(({ span }, i) => {
      const line = res.lines[i];
      if (!line) { span.className = ""; return; }                    // not a move in this position: plain text
      span.title = line.steps.length > 1 ? "Click to play this line on the board" : "Click to show this move on the board";
      span.classList.add(line.side === "them" ? "them" : "us");
      const first = line.steps[0];
      span.onmouseenter = () => {
        if (placement(T.fen) !== placement(line.start)) return;
        T.hoverSave = T.overlays;
        T.overlays = { ...T.overlays, arrows: [...(T.overlays.arrows || []), uciArrow(first.uci, line.side === "them" ? "bad" : "move")] };
        render();
      };
      span.onmouseleave = () => { if (T.hoverSave) { T.overlays = T.hoverSave; T.hoverSave = null; render(); } };
      span.onclick = () => playLine(line);
    });
  }

  async function playLine(line) {
    T.hoverSave = null;
    T.exploring = true;                                 // a demonstration: nothing played here is judged
    T.playing = (T.playing || 0) + 1;
    const me = T.playing;
    show(line.start);
    for (const st of line.steps) {
      await sleep(line.steps.length > 1 ? 650 : 150);
      if (T.playing !== me) return;                     // another line was clicked meanwhile
      show(st.fen, [uciArrow(st.uci, line.side === "them" ? "bad" : "move")]);
    }
  }
  function thinking() { return say(`<span class="typing">Thinking…</span>`); }

  // ------------------------------------------------------------------ a practice session
  async function start(fen, prev = {}) {
    clearInterval(T.timer);
    const token = T.startToken = (T.startToken || 0) + 1;     // a newer start makes this one stale
    T.question = fen; T.done = false; T.exploring = false; T.nudgesAsked = 0; T.session = null; T.tourStep = 0; T.touring = false; T.heat = null;
    if (!prev.walkStop && prev.walkStop !== 0) T.walkStop = null;
    if (fen) show(fen, prev.arrow ? [prev.arrow] : null);  // a course position: its FEN comes from the server
    if (fen) $("#t-teacher-link").href = `/?fen=${encodeURIComponent(fen)}`;
    setActions(false);                                // nothing to ask for until the position is prepared
    const wait = thinking();
    let s;
    try {
      s = prev.course
        ? await api("/v1/courses/sessions", { ...prev.course, rating: rating(), student: student() })
        : await api("/v1/tutor/sessions", { fen, rating: rating(), prev_fen: prev.prev_fen, last_move: prev.last_move, student: student() });
    }
    catch (e) { wait.remove(); if (token === T.startToken) say(`Something went wrong: ${esc(e.message)}`, "tutor bad"); return; }
    wait.remove();
    if (token !== T.startToken) return;                        // the student already moved on
    if (s.finished) { say(`<strong>${esc(s.message)}</strong>`, "tutor good", null); loadProgress(); return; }
    if (s.kind === "game") {                          // a complete game from a course: walk through it
      T.course = null;
      const c = s.course;
      const co = COURSES.find((x) => x.id === c.course), mo = co && co.modules.find((m) => m.id === c.module);
      say(`<div class="tag-line">${esc(co ? co.name : c.course)} · ${esc(mo ? mo.name : c.module)} · game ${c.index + 1} of ${c.total}</div>`, "tutor", null);
      beginWalk(s.walk, c);
      return;
    }
    T.course = s.course || null;
    const teacherLink = () => (T.course ? `/?course=${encodeURIComponent(T.course.course)}&module=${encodeURIComponent(T.course.module)}&index=${T.course.index}`
      : null);
    if (s.fen !== fen) { T.question = s.fen; show(s.fen); $("#t-teacher-link").href = `/?fen=${encodeURIComponent(s.fen)}`; }
    if (T.course) say(`<div class="tag-line">${esc(courseLabel())}</div>`, "tutor", null);
    if (teacherLink()) $("#t-teacher-link").href = teacherLink();   // the teacher panel opens the truncated PGN
    T.session = s.session; T.nudgeTimes = s.nudge_times;
    s.messages.forEach((m, i) => say(i === 0 ? `<strong>${esc(m)}</strong>` : `<div class="q">${esc(m)}</div>`, i === 0 ? "tutor" : "tutor question"));
    T.t0 = Date.now();
    T.timer = setInterval(tick, 500);
    setActions(true);
  }

  function tick() {
    const t = (Date.now() - T.t0) / 1000;
    $("#t-timer").textContent = T.done ? "" : fmtS(t);
    const nextAt = T.nudgeTimes[T.nudgesAsked];
    const showNext = !T.done && !T.touring && nextAt != null;
    const el = $("#t-next");
    if (!showNext) { if (el.dataset.on) { el.innerHTML = ""; el.dataset.on = ""; } }
    else {
      if (!el.dataset.on) {
        el.innerHTML = `<span id="t-next-text"></span><button id="t-next-now">Next nudge now</button>`;
        el.dataset.on = "1";
        $("#t-next-now").onclick = () => nudge();
      }
      $("#t-next-text").textContent = `Next nudge ${T.nudgesAsked + 1} of ${T.nudgeTimes.length} in ${fmtS(Math.max(0, nextAt - t))}`;
    }
    if (T.done || T.busy || T.touring) return;
    if (T.nudgesAsked < T.nudgeTimes.length && t >= T.nudgeTimes[T.nudgesAsked]) nudge();
  }

  async function nudge() {
    if (!T.session || T.done) return;
    T.nudgesAsked++;
    const n = await api("/v1/tutor/nudge", { session: T.session });
    if (!n.text) return;
    const d = say(`<div class="tag-line">${n.kind === "hint" ? "Hint" : "Think about this"}${n.framework ? ` · ${esc(n.framework)}` : ""}</div>
      <div class="q">${esc(n.text)}</div>
      ${n.action ? `<div class="btns"><button data-explore="${esc(n.action.fen)}">${esc(n.action.label)}</button></div>` : ""}`,
      `tutor ${n.kind === "hint" ? "hint" : "question"}`);
    d.querySelectorAll("[data-explore]").forEach((b) => b.onclick = () => {
      T.exploring = true; show(b.dataset.explore);
      say("Play their move on the board to see it. Then press “Back to the position”.", "tutor");
    });
    if (n.done) $("#t-help").disabled = true;
  }

  // a calculation puzzle: one critical moment found, the course line goes on to the next one
  async function nextMoment(a) {
    T.busy = true;
    const res = await api("/v1/board/lines", { fen: T.question, lines: [a.segment_san] });
    const line = res.lines[0];
    if (line) {
      show(line.start);
      for (const [i, st] of line.steps.entries()) {
        await sleep(i ? 750 : 200);
        show(st.fen, [uciArrow(st.uci, i % 2 ? "bad" : "good")]);
      }
    } else show(a.fen);
    T.question = a.fen; T.exploring = false; T.heat = null;
    $("#t-teacher-link").href = `/?fen=${encodeURIComponent(a.fen)}`;
    // the author's notes wait for the end: they often give the rest of the line away
    say(`<div class="tag-line">Critical moment ${a.moment - 1} of ${a.moments} found</div>${esc(a.message)}`, "tutor good", null);
    T.t0 = Date.now(); T.nudgesAsked = 0;
    T.busy = false;
  }

  async function answer(r) {
    T.busy = true;
    say(r.san, "student");
    const seconds = (Date.now() - T.t0) / 1000;
    const wait = thinking();
    let a;
    try { a = await api("/v1/tutor/move", { session: T.session, move: r.uci, seconds }); }
    catch (e) { wait.remove(); T.busy = false; say(esc(e.message), "tutor bad"); return; }
    wait.remove();
    T.busy = false;
    if (a.correct && a.continue) { nextMoment(a); return; }
    if (a.correct) { finish(a, "good"); return; }
    const d = say(`${a.label ? `<div class="tag-line">${esc(a.label)}</div>` : ""}${esc(a.message)}
      <div class="btns">${a.can_show_why ? `<button data-why>Show me what happens</button>` : ""}<button data-retry>Try again</button></div>`,
      `tutor ${a.close ? "hint" : "bad"}`);
    d.querySelector("[data-retry]").onclick = () => { T.exploring = false; show(T.question); };
    const why = d.querySelector("[data-why]");
    if (why) why.onclick = async () => {
      why.disabled = true;
      const w = await api("/v1/tutor/why-not", { session: T.session, move: r.uci });
      T.exploring = true;
      let fen = r.fen;
      show(fen, [uciArrow(r.uci, "move")]);
      for (const m of w.line.slice(0, 10)) {          // until the point of the line is visible
        await new Promise((res) => setTimeout(res, 750));
        const x = await api("/move", { fen, move: m }); fen = x.fen;
        show(fen, [uciArrow(x.uci, "bad")]);
      }
      const end = say(`${w.label ? `<div class="tag-line">${esc(w.label)}</div>` : ""}${esc(w.message)}${srcTag(w)}
        <div class="btns"><button class="primary" data-backq>Back to the position</button><button data-replay>Play it again</button>
          ${w.added ? `<button data-takeback>Take ${esc(w.added.move)} back</button>` : ""}</div>`, "tutor", r.fen);
      const tb = end.querySelector("[data-takeback]");
      if (tb) tb.onclick = async () => {                // the same position without the saving move: now the blow works
        const res = await api("/v1/board/lines", { fen: w.added.without, lines: [w.added.blow.slice(0, 5)] });
        T.exploring = true;
        show(w.added.without);
        say(`Here is the same position without ${esc(w.added.move)}. Now there is ${esc(w.added.blow[0])}:
          ${esc(w.added.blow.slice(0, 5).join(" "))}. That is why ${esc(w.added.move)} matters.`, "tutor hint");
        if (res.lines[0]) { await new Promise((ok) => setTimeout(ok, 900)); playLine({ ...res.lines[0], side: "us" }); }
      };
      end.querySelector("[data-backq]").onclick = () => { T.exploring = false; T.playing = (T.playing || 0) + 1; show(T.question); };
      end.querySelector("[data-replay]").onclick = async () => {
        const res = await api("/v1/board/lines", { fen: r.fen, lines: [w.line] });
        if (res.lines[0]) playLine({ ...res.lines[0], side: "them" });
      };
    };
  }

  function finish(a, cls) {
    T.done = true;
    clearInterval(T.timer); $("#t-timer").textContent = "";
    setActions(false);
    say(`<strong>${esc(a.message)}</strong>${a.also_good && a.also_good.length ? ` <span class="small muted">(${esc(a.also_good.join(", "))} would also have been fine.)</span>` : ""}`, `tutor ${cls}`);
    if (a.idea && a.idea.line.length > 1) playIdea(a.idea);   // the whole idea, until its point is clear
    const dq = say(`<div class="btns"><button data-defence>What is the best defence?</button></div>`, "tutor", null);
    dq.querySelector("[data-defence]").onclick = (e) => { e.target.disabled = true; showDefences(); };
    if (a.explanation && a.explanation.length) {
      say(`<div class="tag-line">Why</div>${a.explanation.map((p) => `<h4>${esc(p.title)}</h4><p>${esc(p.text)}</p>`).join("")}
        ${a.lesson && a.lesson.length ? `<p class="small muted">Ways of thinking that helped here: ${esc(a.lesson.join(" · "))}</p>` : ""}`, "tutor lesson");
    }
    if (T.walkStop != null) { walkAfterStop(); return; }
    if (T.course) {
      const c = T.course, more = c.index + 1 < c.total;
      const d = say(`<div class="btns">${more ? `<button class="primary" data-cnext>Next position</button>` : ""}
        <button data-cagain>Practise this position again</button></div>`, "tutor", null);
      if (more) d.querySelector("[data-cnext]").onclick = () => start(null, { course: { course: c.course, module: c.module, index: c.index + 1 } });
      d.querySelector("[data-cagain]").onclick = () => start(null, { course: { course: c.course, module: c.module, index: c.index } });
      loadProgress();
      return;
    }
    if (a.next) {
      const d = say(`Your opponent's best answer is <strong>${esc(a.next.reply)}</strong>.
        <div class="btns"><button class="primary" data-next>Continue from there</button><button data-again>Practise this position again</button></div>`, "tutor");
      d.querySelector("[data-next]").onclick = () => {
        const u = a.next.reply_uci;
        start(a.next.fen, { prev_fen: a.next.prev_fen, last_move: u, arrow: [u.slice(0, 2), u.slice(2, 4), "move"] });
      };
      d.querySelector("[data-again]").onclick = () => start(T.question);
    }
  }

  const SRC = { course: "from the course", "course, then engine": "from the course, continued by the engine", engine: "engine line" };
  function srcTag(x) { return x && x.source ? ` <span class="small muted src-${x.source === "engine" ? "engine" : "course"}">· ${esc(SRC[x.source] || x.source)}</span>` : ""; }
  function notesHtml(notes) {
    return notes && notes.length ? `<ul class="course-notes">${notes.map((n) => `<li><strong>${esc(n.san)}</strong>: ${esc(n.text)}</li>`).join("")}</ul>` : "";
  }

  async function showDefences() {
    const wait = thinking();
    let d;
    try { d = await api("/v1/tutor/defences", { session: T.session }); }
    catch (e) { wait.remove(); say(esc(e.message), "tutor bad"); return; }
    wait.remove();
    if (!d.defences.length) { say(esc(d.message), "tutor"); return; }
    const pctTxt = (x) => (x == null ? "" : ` <span class="small muted">(${Math.round(x * 100)}% of players choose it)</span>`);
    const msg = say(`<div class="tag-line">After ${esc(d.move)}: the defences</div>
      ${d.defences.map((x, i) => `<p><strong>${esc(x.defence)}</strong>, ${esc(x.tag)}${pctTxt(x.chosen_by)}:
        ${esc(x.line.join(" "))}${x.point ? `, ${esc(x.point)}` : ""}.${srcTag(x)} <button data-dline="${i}">Play it</button></p>${notesHtml(x.notes)}`).join("")}`, "tutor lesson", d.after);
    const res = await api("/v1/board/lines", { fen: d.after, lines: d.defences.map((x) => x.line) });
    msg.querySelectorAll("[data-dline]").forEach((b) => b.onclick = () => {
      const line = res.lines[+b.dataset.dline];
      if (line) playLine({ ...line, side: "them" });
    });
    if (res.lines[0]) playLine({ ...res.lines[0], side: "them" });       // the best defence, played out
  }

  async function playIdea(idea) {
    const q = T.question;
    const res = await api("/v1/board/lines", { fen: q, lines: [idea.line] });
    const line = res.lines[0];
    if (!line) return;
    const msg = say(`<div class="tag-line">The whole idea</div>${esc(idea.line.join(" "))}, ${esc(idea.point)}.${srcTag(idea)}${notesHtml(idea.notes)}
      <div class="btns"><button data-ideaplay>Play it again</button><button data-ideaback>Back to the position</button></div>`, "tutor good");
    msg.querySelector("[data-ideaplay]").onclick = () => playLine({ ...line, side: "us" });
    msg.querySelector("[data-ideaback]").onclick = () => { T.exploring = false; T.playing = (T.playing || 0) + 1; show(q); };
    await sleep(600);
    playLine({ ...line, side: "us" });
  }

  function setActions(on) {
    $("#t-help").disabled = !on; $("#t-solution").disabled = !on; $("#t-tour").disabled = !on; $("#t-heat").disabled = !on;
  }

  // ------------------------------------------------------------------ walk me through this position
  async function tourStep(reveal) {
    if (!T.session || T.done) return;
    const s = await api("/v1/tutor/tour", { session: T.session, step: T.tourStep, reveal });
    if (s.done) { say(`<strong>${esc(s.text)}</strong>`, "tutor question"); $("#t-tour").disabled = true; return; }
    if (!reveal) {
      const d = say(`<div class="tag-line">Step ${s.step + 1} of ${s.total} · ${esc(s.framework)}</div>
        <div class="small muted">${esc(s.purpose)}</div><div class="q">${esc(s.question)}</div>
        <div class="btns"><button data-show>Think first, then show me</button><button data-skip>${s.step + 1 < s.total ? "Skip to the next step" : "Skip: let me find the move"}</button>
        ${s.action ? `<button data-explore="${esc(s.action.fen)}">${esc(s.action.label)}</button>` : ""}</div>`, "tutor question");
      d.querySelector("[data-show]").onclick = (e) => { e.target.disabled = true; d.querySelector("[data-skip]").disabled = true; tourStep(true); };
      d.querySelector("[data-skip]").onclick = (e) => { e.target.disabled = true; d.querySelector("[data-show]").disabled = true; T.tourStep++; tourStep(false); };
      d.querySelectorAll("[data-explore]").forEach((b) => b.onclick = () => { T.exploring = true; show(b.dataset.explore); });
      return;
    }
    if (s.show && (s.show.arrows.length || s.show.highlight.length)) {      // draw the answer on the board
      T.exploring = false;
      T.fen = T.question; T.selected = null;
      T.overlays = { arrows: s.show.arrows, highlight: s.show.highlight };
      render();
    }
    const d = say(`${esc(s.answer)}${s.follow_up ? `<div class="small muted">Then ask yourself: ${esc(s.follow_up)}</div>` : ""}
      <div class="btns"><button class="primary" data-next>${s.step + 1 < s.total ? "Next step" : "Now find the move"}</button></div>`, "tutor");
    d.querySelector("[data-next]").onclick = (e) => { e.target.disabled = true; T.tourStep++; tourStep(false); };
  }
  $("#t-tour").onclick = () => {
    T.touring = true;                                 // a walkthrough: no automatic nudges while it runs
    $("#t-tour").disabled = true;
    tourStep(false);
  };

  // ------------------------------------------------------------------ walk me through a game
  async function walkGame(pgn) {
    $("#t-chat").innerHTML = "";
    const wait = say(`<span class="typing">Reading the game and finding its key moments (this takes a little while)…</span>`);
    let w;
    try { w = await api("/v1/tutor/walks", { pgn, rating: rating(), side: $("#t-walk-side").value }); }
    catch (e) { wait.remove(); say(esc(e.message), "tutor bad"); return; }
    wait.remove();
    beginWalk(w, null);
  }

  // a walkthrough, from a pasted PGN or a course game (course: {course, module, index, total} or null)
  function beginWalk(w, course) {
    T.walk = { ...w, ply: 0, next: 0, course };
    clearInterval(T.timer); T.done = true; T.session = null; setActions(false);
    show(w.start_fen); T.question = null;
    say(`<strong>${esc(w.white)} – ${esc(w.black)}${w.result && w.result !== "*" ? ` · ${esc(w.result)}` : ""}</strong>
      ${w.event ? `<div class="small muted">${esc(w.event)}</div>` : ""}
      <p>We will play through the game and stop at ${w.stops.length} key moment${w.stops.length === 1 ? "" : "s"}. At each one, find the move yourself first.</p>
      <div class="btns"><button class="primary" data-go>Start</button></div>`, "tutor").querySelector("[data-go]").onclick = (e) => { e.target.disabled = true; playToNextStop(); };
  }

  async function playToNextStop() {
    const W = T.walk;
    const stop = W.stops[W.next];
    const until = stop ? stop.ply : W.moves.length;
    const played = [];
    while (W.ply < until) {
      const m = W.moves[W.ply];
      show(m.fen, [uciArrow(m.uci, "move")]);
      played.push(m.san);
      W.ply++;
      await sleep(350);
    }
    if (played.length) say(`<span class="small muted">${esc(played.join(" "))}</span>`, "tutor", null);
    if (!stop) {
      const end = say(`<strong>That's the end of the game${W.result && W.result !== "*" ? ` (${esc(W.result)})` : ""}.</strong>
        ${W.course && W.course.index + 1 < W.course.total ? `<div class="btns"><button class="primary" data-nextgame>Next game</button></div>` : ""}`, "tutor good", null);
      const nb = end.querySelector("[data-nextgame]");
      if (nb) nb.onclick = () => { $("#t-chat").innerHTML = ""; start(null, { course: { course: W.course.course, module: W.course.module, index: W.course.index + 1 } }); };
      return;
    }
    const m = W.moves[stop.ply];
    const prev = stop.ply > 0 ? W.moves[stop.ply - 1] : null;
    say(`<div class="tag-line">Key moment ${W.next + 1} of ${W.stops.length}</div>
      <strong>Move ${stop.move_number}, ${esc(stop.side)} to move.</strong> This is ${esc(stop.label)}.`, "tutor question");
    T.walkStop = W.next;
    await start(m.fen_before, { walkStop: W.next, prev_fen: prev ? prev.fen_before : undefined, last_move: prev ? prev.uci : undefined });
  }

  async function walkAfterStop() {
    const W = T.walk, i = T.walkStop;
    const r = await api("/v1/tutor/walks/reveal", { walk: W.walk, index: i });
    T.walkStop = null;
    say(`${esc(r.message)}${r.comment ? `<div class="small muted">Comment in the game: ${esc(r.comment)}</div>` : ""}
      <div class="btns"><button class="primary" data-cont>Continue the game</button></div>`, "tutor").querySelector("[data-cont]").onclick = (e) => {
      e.target.disabled = true;
      W.next = i + 1;
      playToNextStop();
    };
  }

  $("#t-walk-game").onclick = () => {
    const text = $("#t-input").value.trim();
    if (!text) { toast("Paste a PGN first"); return; }
    $("#t-setup").open = false;
    walkGame(text);
  };
  $("#t-help").onclick = () => { if (T.nudgesAsked < T.nudgeTimes.length) nudge(); };
  $("#t-heat").onclick = async () => {
    if (!T.session || T.done) return;
    const h = await api("/v1/tutor/heat", { session: T.session });
    T.heat = h.heat; T.exploring = false; show(T.question);
    say(`<div class="tag-line">Hint · where to look</div>${esc(h.message)}`, "tutor hint");
  };
  $("#t-solution").onclick = async () => {
    if (!T.session || T.done) return;
    const a = await api("/v1/tutor/solution", { session: T.session });
    show(T.question, [uciArrow(a.uci, "good")]);
    finish(a, "hint");
  };

  // ------------------------------------------------------------------ courses
  let COURSES = [];
  function courseLabel() {
    const c = T.course, co = COURSES.find((x) => x.id === c.course), mo = co && co.modules.find((m) => m.id === c.module);
    return `${co ? co.name : c.course} · ${mo ? mo.name : c.module} · position ${c.index + 1} of ${c.total}${c.theme ? ` · ${c.theme}` : ""}`;
  }
  function fillModules() {
    const co = COURSES.find((c) => c.id === $("#t-course").value);
    $("#t-module").innerHTML = co ? co.modules.map((m) => `<option value="${esc(m.id)}">${esc(m.name)} (${m.positions})</option>`).join("") : "";
    loadProgress();
  }
  async function loadProgress() {
    const s = student(), cid = $("#t-course").value;
    if (!s || !cid) { $("#t-course-progress").textContent = s ? "" : "Enter your name to keep your progress."; return; }
    try {
      const p = await api(`/v1/students/${encodeURIComponent(s)}/progress?course=${encodeURIComponent(cid)}`);
      const m = p.modules[`${cid}/${$("#t-module").value}`];
      $("#t-course-progress").textContent = m ? `This module: ${m.solved} solved, ${m.solved_with_hints} with hints, ${m.shown_the_answer} shown` : "Not started yet.";
    } catch (e) { $("#t-course-progress").textContent = ""; }
  }
  (async () => {
    try {
      COURSES = (await api("/v1/courses")).courses;
      $("#t-course").innerHTML = COURSES.map((c) => `<option value="${esc(c.id)}">${esc(c.name)}</option>`).join("");
      fillModules();
    } catch (e) { $("#t-course").innerHTML = `<option value="">No courses found</option>`; }
  })();
  $("#t-course").onchange = fillModules;
  $("#t-module").onchange = loadProgress;
  $("#t-course-go").onclick = () => {
    if (!$("#t-course").value) return;
    $("#t-chat").innerHTML = "";
    start(null, { course: { course: $("#t-course").value, module: $("#t-module").value } });   // next unsolved
  };

  // ------------------------------------------------------------------ setting up a position
  $("#t-load").onclick = async () => {
    const text = $("#t-input").value.trim();
    if (!text) return;
    try {
      let fen = text;
      if (!/^[pnbrqkPNBRQK1-8]+(\/[pnbrqkPNBRQK1-8]+){7}(\s|$)/.test(text)) {
        const g = await api("/pgn/parse", { pgn: text });
        fen = g.moves.length ? g.moves[g.moves.length - 1].fen : g.start_fen;
      }
      $("#t-chat").innerHTML = "";
      $("#t-setup").open = false;
      start(fen);
    } catch (e) { toast(e.message); }
  };

  const q = new URLSearchParams(location.search);
  if (q.get("rating")) $("#t-rating").value = q.get("rating");
  if (q.get("course")) start(null, { course: { course: q.get("course"), module: q.get("module"), index: +q.get("index") || 0 } });
  else if (q.get("fen")) start(q.get("fen"));
  else {
    show(START);
    say(`<strong>Welcome!</strong> Choose a course above and press <em>Practise this module</em>, or set up your own position or game below the board.`, "tutor", null);
  }
})();
