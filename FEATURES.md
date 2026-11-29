# CircleChess Teacher Engine: feature list

This is shared chess-intelligence infrastructure, with **Chess Lab** as its internal interface. It answers one central question: *what does a human need to understand to play this position well?*

- **Stockfish** verifies.
- **Maia-3** predicts what humans will play.
- **Syzygy** gives perfect endgame results.
- **The Teacher Engine** decides what to teach and how.

_Status as of 29 Nov 2026. This is an MVP: the items marked "heuristic" are measurements still to be calibrated by coaches._

---

## 0. Live teacher (the integration product)

This is a stateless API that other apps call during a lesson. Chess Lab's **Live teacher** tab is its test bench.

- **Prepare:** compute and cache a lesson's positions in the background, so the panel opens in about 1 s.
- **Teacher panel:**
  - the evaluation and line (teacher only), plus every equally good move;
  - the likely moves at the student's rating;
  - the tempting mistake and what it gives away;
  - the chance of finding the best move;
  - how long to wait before a hint;
  - what to teach at this level, the goals and plan, and the five elements.
- **Hint ladder:** goal → element (what the right move changes) → area (the piece) → the move. Each rung carries its evidence, and student-facing text never contains engine numbers.
- **Respond:** classifies the student's move (best / good / inaccuracy / mistake / blunder, or the tempting mistake). It gives what to say to the student and notes for the teacher. For good moves that's what the move gains; for mistakes it's the element given away and the refutation.
- **Class:** compares a group's answers with the predicted spread at its rating.
- **Endpoints:** `/live/prepare`, `/live/prepare/status`, `/live/panel`, `/live/panel/full`, `/live/hint`, `/live/respond`, `/live/class`.

---

## 1. Engines and data sources

| Component | What it does | Status |
|---|---|---|
| **Stockfish 19** | Objective evaluation of every legal move (MultiPV across all legal moves, 120k nodes per 4 moves, 4 threads, 256 MB hash). It also searches with the Syzygy tables. | Connected (`engines/stockfish`) |
| **Fallback evaluator** | A small alpha-beta search with material and piece-square tables, used if Stockfish is missing. It is flagged as weak everywhere it's used. | Built in |
| **Maia-3 (23M)** | Human move prediction conditioned on both players' ratings. Returns the full policy-head probability for every legal move, plus Maia's win/draw/loss outcome prediction. | Connected (separate process, port 8766) |
| **Heuristic human model** | A rating-conditioned softmax stand-in. It is labelled "heuristic" whenever it's used, and Chess Lab falls back to it automatically if the Maia service stops. | Built in |
| **Syzygy tablebases** | Perfect win/draw/loss and distance-to-zeroing for every position with 3–5 pieces (290 files, 940 MB). | Connected (`engines/syzygy`) |
| **Maia-3 service** (`maia_service.py`) | Exposes the full move distribution, which Maia's UCI front end doesn't print (it only shows the top 20). Uses the real game history when moves are supplied. Runs as its own process because Maia-3 is AGPL-3.0. | `POST /policy`, `GET /health` |

---

## 2. Human decision analysis (Engine A)

- **Move probabilities** for the player's rating and the opponent's rating, plus a breakdown across rating bands (1100 → 2300).
- **Metrics on the expected-score scale:**
  - **Expected regret:** the average expected-score loss of a human's move choice.
  - **Temptation:** the probability of choosing a clearly bad move.
  - **Discovery difficulty:** how rarely humans find the best move.
  - **Decision uncertainty:** the entropy of the move distribution, in bits.
  - **Expertise gap:** the total-variation distance between the move distributions of weak and strong players.
- **Candidate tags:** best move, good alternative, playable, inaccuracy, tempting mistake, hidden strong move, blunder.
- **Teaching hint:** for example, "dxc5 is strong but rarely found by humans: what does it achieve?"
- **Tablebase column:** in endgames, each move is labelled with its perfect-play result (win, draw or loss).

### Custom probability engine (on top of Maia, for every rating range)

- **The model:** score = α_r · log p_Maia + Σ w_r,i · feature_i, then a softmax over the legal moves.
- **Features:** capture, recapture, check, castling, king move, pawn move, retreat, hangs the moved piece, wins material, promotion, engine loss (optional), and time trouble × log p.
- **Separate weights per rating band** (<1000 … 2400+):
  - a pooled fit over all ratings first, with each band shrunk towards it;
  - thin bands (under 200 positions) fall back to the pooled weights;
  - weights are interpolated between band centres, so every rating has its own model.
- **Fitting** (`scripts/fit_predictor.py`) uses your rated PGN games (from your students, your club or a Lichess sample). It maximises the likelihood of the moves actually played.
- **Evaluation:** a held-out set of games, per band: log-loss, top-1 accuracy and calibration, custom vs plain Maia. Results go to `data/custom_predictor_report.md`.
- **Activation:** `--activate` turns the model on only if it beats Maia on held-out games. `HUMAN_MODEL=custom` / `maia` override that.
- **Self-test** (`--selftest`): self-play games are generated with known rating-dependent habits (beginners grab material and give checks; strong players avoid hanging pieces), and the fit must recover them.
- **Personalisation:** fit on one student's games to model that student.

### Your own human-move model (`own_model/`)

This is written from scratch, with no Maia code, so the AGPL doesn't apply to it.

- **Data converter:** turns Lichess `.pgn`/`.pgn.zst` into balanced per-rating training shards and a held-out evaluation set. It runs across many CPU cores, skips bullet and opening theory, and keeps clock times.
- **Network:** a residual network conditioned on both players' ratings and the time situation (about 8.9M parameters by default). It predicts the move played, the game result, and **how long a player of that rating thinks before each move**.
- **Timestamps (`%clk`):** both clocks, the time control, the share of time left, the clock lead, and the opponent's last think time are inputs. The think time on the played move is a training target. Games without timestamps are still used for the move and result predictions.
- **Time to find** (`POST /find`): per rating, how long the move takes to find when it is found, and the probability of finding it with 5 s … 10 min available or with a full clock ("if he can").
- **GPU training:** with batches balanced across rating bands, per-band held-out evaluation, and checkpointing and resuming.
- **Service:** uses the same contract as the Maia service (port 8767). `HUMAN_BASE=own` makes Chess Lab use it, and the per-rating adjustment layer can be fitted on top of it.

---

## 3. Strategic features (Engine B)

These are measurable relationships, never vague claims.

- **Material** and the material balance.
- **Square control** (shown as a heat map), pressure on the centre, and space (squares controlled in the enemy half).
- **Pawn structure:** islands, isolated, doubled, backward and passed pawns, and chain members.
- **Pawn tension:** points of pawn contact, and the pawn breaks available to each side.
- **Files:** open and half-open files.
- **Weaknesses:** holes, outposts, and pieces en prise.
- **Mobility:** useful mobility (squares not attacked by enemy pawns), restricted pieces, and bad bishops.
- **King safety:** the pawn shield, attacked squares around the king, open files near the king, and castling rights.
- **Dependencies:** absolute pins, overloaded defenders, and enemy pieces attacked twice.
- **Development:** undeveloped minor pieces.
- **Feature delta (ΔF):** what changed between two positions, and which side each change favours.
- **Board overlays:** square control, outposts, holes, pieces en prise, useful mobility, pawn breaks.

### The five strategic elements

Every strategic statement belongs to exactly one of these elements. Each is scored for both sides, where higher is better for that side. These are heuristic measurements, not evaluations.

| Element | Measured from |
|---|---|
| **King safety** | The pawn shield (a pawn that has stepped forward counts half), open files near the king, attacked squares around the king, holes next to the king, and an uncastled king in the centre. Weighted less once the queens are off. |
| **Material** | Piece values plus the bishop pair. When positions are compared, the balance between the sides is used, so an even trade is not a material change. |
| **Pawn structure** | Isolated, doubled and backward pawns, extra pawn islands, passed pawns (worth more the further they've advanced), and holes. |
| **Space** | Squares controlled in the enemy half, how far the central pawns have advanced, and safe room behind the pawns. |
| **Piece activity** | Useful mobility, restricted pieces, bad bishops, undeveloped minor pieces, and pieces on outposts. In endgames it also counts how central the king is, how close it is to the pawns, and whether it stands in front of its own pawn. |

Each element also gets a verdict: level, slightly better, or clearly better. Comparing two positions shows the element-by-element change and names the element that changed most.

---

## 4. Strategic goals

Goals form a six-level hierarchy:

> goal → plan → conditions → actions → desired position → exploitation

There are **21 measurable goals in 12 categories**, plus dynamic prophylaxis goals ("prevent the opponent's goal"):

| Category | Goals |
|---|---|
| Piece improvement | Activate a restricted piece; complete development and secure the king; establish a piece on an outpost |
| Restriction | Reduce the opponent's mobility; prevent counterplay |
| Pawn structure | Create a weakness; remove our own weakness; create a passed pawn |
| Central control | Occupy the centre; undermine the opponent's centre; open the centre |
| Space | Gain space |
| Exchanges | Trade the bad bishop; eliminate the opponent's strongest piece |
| King safety | Secure our own king; expose the opponent's king |
| Penetration | Control an open file; penetrate into the opponent's camp |
| Coordination | Concentrate pieces against a target |
| Initiative | Seize the initiative with successive threats |
| Transformation | Simplify into a favourable endgame |

- **Ranking:** goals are ranked for both players with G = wR·R + wF·F + wB·B + wU·U + wD·D − wC·C − wK·K. The terms are relevance, feasibility, benefit, urgency, durability, cost and risk.
- **Feasibility check:** a beam search looks for a route of up to three of our moves against Stockfish's best replies. Urgency is tested by giving the opponent a free move.
- **Conflicts** between our goal and the opponent's.
- **Four positions per goal:**
  - **current;**
  - **desired:** a real continuation;
  - **failed:** what happens if the goal is pursued carelessly;
  - **idealised:** a simplified board, labelled as composed.
- **Goal-prediction exercises:** goal → plan → move → consequence.
- **Goal tracking through a game:** goals are established, pursued, achieved, abandoned, prevented or replaced. Intentions are only asserted when an annotation supports them; otherwise they're marked "inferred".

---

## 5. Tactical landscape

- **Threats** for both sides, current **opportunities**, and **latent tactics** that appear after one quiet preparatory move.
- **Mechanism detectors:** fork, discovered attack, pin, back-rank weakness, removal of the defender, check, loose piece.
- **Traps:** scored as T(m) = P(a human at this rating plays it) × L (expected-score loss) × C (confidence that the loss has a tactical cause).
- **Seven explanation layers per trap:** attraction, hidden relationship, trigger, consequence, refutation, prevention, comparison.
- **Other detectors:** poisoned material, defensive dependencies, hidden resources, move-order traps, and transformations (pawn breaks and exchanges).
- **Strategy meets tactics:** goal → desired action → tactical obstacle → preparatory move → reassessment → execution.
- **Tactical composition:** remove a trap, create a trap, or isolate the motif.

---

## 6. Practical value and the orchestrator

- **Practical value:**
  - the number of acceptable moves;
  - the chance of finding an acceptable move at the student's rating;
  - temptation and defensive responsibilities;
  - how clear the plan is, and the tactical risk;
  - how hard the next decision is, with an overall ease score and label;
  - reasons the position is easy or hard to play.
- **Practical comparison** of two positions with the same evaluation.
- **The orchestrator** decides what to teach from the position's characteristics (PRD §5). The number of points scales with level: fewer for beginners, more for advanced players. It also fills in values for the **ten teaching dimensions**.
- **Full position report** (`POST /position`): goals, threats, traps, resources, constraints, plans, comparison and prediction, together with the teaching decisions.

---

## 7. Composition engine (Engine C)

Positions are built by a constrained two-stage beam search: a fast screen, then full Stockfish evaluation.

**Modes:** minimal contrast, exception, temptation, concept isolation (simplification), difficulty progression, plan preparation.

**Strategic changes** (the default). Each composed position changes exactly one strategic fact:

| Kind | Examples |
|---|---|
| Pawn tension resolved by either side, from legal moves | ...cxd4 exd4 / cxd4 / Nxd4; dxc5 Bxc5; or the capture alone, so the recapture becomes the decision |
| A pawn one step further, or not yet advanced | ...h6 or g3 hooks; the c5–c4 lock; ...e5 instead of ...e6 |
| A piece on another square it could reach, or back home | Bishop on c8 instead of d7; knight on c4 instead of d2; rook on e1 instead of f1 |
| An exchange | Queens; same-coloured bishops; knights; bishop for knight when it decides who keeps the bishop pair |
| Material (only when material is the target) | A pawn down; the exchange down |
| Endgame (queens off or few pieces) | Either king on a nearby square; the other side to move (opposition); the pawn on a neighbouring file or two squares further |

**Target element:** compose a contrast about king safety, material, pawn structure, space or piece activity. Only candidates where that element is the main change are kept.

**Endgames** in tablebase range are judged by perfect play. A change that flips the result is preferred ("seed is a draw, this position is a win for White").

**Fitness:** F = wC·C + wH·H + wS·S + wR·R − wN·N − wD·D, plus a bonus for naming a strategic change and for hitting the target element.

**Filters:**
- **Unrelated tactics:** changes that only leave a piece en prise, and decisive scores outside tablebase range, are rejected.
- **Concept filter:** applied only when the seed contains the concept.

**Composition cards show:**
- the seed and composed boards with each one's best move, and the contrast;
- the five-element table (seed → composed), the element that changed most, and the reasons under each element;
- fitness and its components, the concept move's loss, the evaluation and human regret;
- the tablebase result (seed → composed), the label (artificial composition) and legality;
- Load on board / Compare with seed / Approve / Reject.

**Explained give-ups:** when nothing is found, the message says why, for example "30 mutations → 0 … did not change piece activity", or that no legal change was possible.

**Legacy option:** `mutation_style: "local"` restores the old random relocations.

---

## 8. Legality and reachability

Every composed, idealised or tactical-mutation position must pass these checks:

- **A valid board:** kings, no pawns on the first or last rank, no impossible checks, correct castling and en passant rights.
- **No impossible promotions.** By default, no promoted pieces at all, such as two light-squared bishops or an extra queen.
- **Pawn captures accounted for:** pawn file changes can't need more captures than the opponent's missing pieces allow.
- **No escaped bishops:** a bishop can't be away from home while both pawns that wall it in (b2 and d2 for the c1 bishop) are unmoved.
- **Bishops** only ever move within their own square colour.
- **Seeds:** if your own board already has a problem, a composed position is only rejected for new problems.

These rule out positions that are certainly impossible, but passing them isn't a full proof: no search for an actual move sequence from the starting position is done.

---

## 9. Comparative reasoning (Engine D)

- **Move vs move:** which strategic differences explain the different evaluations.
- **Position vs position:** the feature delta, the concept move in each position, and the control shift.
- **Composed vs seed:** element-by-element differences with statements.

---

## 10. Game review: teaching opportunities (Engine E)

- **Detection** with T = αR + βC + γG + δV: regret, clarity, generality, value.
- **Original annotations are kept.**
- **Perspective:** White, Black or both. Option to add the game to the library.
- **Goal tracking:** a strategic timeline for the whole game.

---

## 11. Plan simulation (Engine F)

- **Modes:** human vs engine (punishing a natural move), engine vs human (practical exploitation), human vs human, engine vs engine, forced plan vs engine.
- **Branching continuations** with a set number of plies and branches.

---

## 12. Lessons and visual explanation (Engine G)

- **Goal-first lesson:**
  1. present
  2. **goal question** ("What are you trying to achieve?")
  3. **see the destination** (desired and idealised positions)
  4. predict
  5. reveal
  6. contrast
  7. predict
  8. principle
  9. transfer
- **Ten rule-detected concepts:** central pawn advance, pawn break, development, centralisation, open file, outpost, king safety, passed pawn, prophylaxis, restriction.
- **Explanations:**
  - tagged with their evidence;
  - the engine abstains when nothing supports a claim;
  - claims that need a coach's review are flagged;
  - templated, with no LLM yet.
- **Storyboards:** multi-move frames with arrows and highlights.

---

## 13. Knowledge library

- **PGN ingestion** of annotated games.
- **Similar-position retrieval:** cosine similarity on a 128-dimension pawn signature, plus feature distance.
- **Coach review log:** approvals and rejections.
- **Storage:** JSON files in `data/` (games, positions, feedback). These stand in for PostgreSQL and pgvector, with the same record shapes.

---

## 14. Chess Lab interface

- **Header chips:** the evaluator, the human model, Syzygy (on, ≤5 pieces) and library size.
- **Board:** flip, back, start position, heat map, edit mode with a piece palette, FEN load. Hovering previews arrows, and clicking plays the move.
- **Tabs:**

| Tab | Contents |
|---|---|
| **Live teacher** (default) | The test bench for the live teacher API: panel, timer, wait guidance, hint ladder, the student's answer played on the board, class answers. |
| **Position** | Teaching summary, practical value, what to teach, the ten dimensions. Sub-tabs: Goals, Threats, Traps, Resources, Constraints, Plans, Compare, Predict. |
| **Predict** | Human move distribution by rating, metrics, tags, tablebase results. |
| **Features** | The five-element profile, feature tiles and per-side detail, board overlays. |
| **Compare** | Move vs move, position vs position. |
| **Compose** | Objective, mode, style, rating, count, target element, constraints, composition cards. |
| **Game review** | Teaching-moment detection, Track goals. |
| **Simulate** | Plan simulation. |
| **Teach** | Lesson generator. |
| **Library** | Similar positions, PGN ingestion, coach review log. |

- **Themes:** light and dark.

---

## 15. API

| Endpoint | Purpose |
|---|---|
| `GET /status` | Evaluator, human model (and any error), tablebase and size, library stats |
| `POST /predict` | Human candidates per rating band, with metrics and tablebase labels |
| `POST /evaluate` | Per-move objective evaluation, plus a tablebase probe |
| `POST /features` | Strategic features and the five-element profile |
| `POST /delta` | Feature delta between two positions |
| `POST /compare` | Move vs move, or position vs position |
| `POST /compose` | Composition engine (modes, `constraints.target_element`, `mutation_style`) |
| `POST /simplify` | Concept isolation by removing pieces |
| `POST /simulate` | Plan simulation |
| `POST /detect` | Teaching moments in a PGN game |
| `POST /explain` | Evidence-tagged explanation |
| `POST /lesson`, `POST /storyboard` | Lesson and storyboard frames |
| `POST /validate` | Legality, reachability labelling, evaluation |
| `POST /retrieve`, `POST /ingest` | Position library |
| `GET/POST /feedback` | Coach review |
| `GET /goals/ontology`, `POST /goals`, `/goals/compose`, `/goals/exercise`, `/goals/track` | Strategic goals |
| `POST /tactics`, `/tactics/obstacles`, `/tactics/compose` | Tactical landscape |
| `POST /practical` | Practical value |
| `POST /position` | The full position report |
| `POST /live/prepare`, `/live/prepare/status`, `/live/panel`, `/live/panel/full`, `/live/hint`, `/live/respond`, `/live/class` | Live teacher API |
| `POST /move`, `POST /legal` | Board helpers |

Interactive API docs are at `http://localhost:8765/docs`.

---

## 16. Running it

- **Launch configs** in `.claude/launch.json`:
  - `maia3`: the Maia-3 service on port 8766. Start it first.
  - `chess-lab`: Chess Lab on port 8765. It detects Maia automatically at startup.
- **Maia environment:** a separate virtualenv in your home folder (`$HOME\.maia3-venv`). It lives in a short path because PyTorch's files exceed the Windows path-length limit inside this folder.
- **Environment variables:**
  - `STOCKFISH_PATH`
  - `SYZYGY_PATH`
  - `MAIA3_URL`
  - `MAIA3_MODEL` (5M / 23M / 79M)
  - `MAIA3_AUTODETECT=0`
  - `HUMAN_MODEL` (`auto` / `custom` / `maia`)

---

## 17. Known limitations and next steps

- **Calibration:** goal ranking and the element weights are heuristic. They need tuning against coach-labelled positions (the 200-position benchmark) and coach feedback.
- **Statements:** some are approximate. Back-rank rooks are often called "restricted", and a hole can occasionally be reported on an occupied square.
- **Hidden tactics:** a composed contrast can still turn on a tactic (for example, Nxe5 after ...e5).
- **Trap composition** in the Position tab still uses local piece moves rather than strategic changes.
- **Reachability:** only necessary conditions are checked; no proof game is searched.
- **Tablebase size:** only 5 pieces are covered (6- and 7-piece tables can be connected through `SYZYGY_PATH`).
- **Not built yet:**
  - student models and personalisation;
  - GSAP animations (the storyboard data exists);
  - an LLM rewording layer (it may only rephrase verified statements);
  - PostgreSQL storage.
- **Licence:** Maia-3 is AGPL-3.0, so legal should review it before any commercial deployment (PRD §18).
