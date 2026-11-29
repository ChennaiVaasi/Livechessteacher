# CircleChess Teacher Engine: MVP

This is a backend service (FastAPI) with the **Chess Lab** internal interface. It implements the PRD's engines A–G behind one API.

## Run

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m uvicorn app:app --port 8765
```

Open http://localhost:8765 for Chess Lab. The interactive API docs are at http://localhost:8765/docs.

## Engines and how to connect the real ones

| PRD component | Module | Out of the box | Production hookup |
|---|---|---|---|
| Objective evaluation | `teacher_engine/evaluator.py` | `fallback-alphabeta`: a small material and PST search. It is weak and gets flagged in the UI and in every explanation. | Set `STOCKFISH_PATH` to the binary, or drop it into `engines/`. It's detected automatically and uses MultiPV for every legal move. |
| Endgame verification | `evaluator.Tablebase` | Syzygy 3–5 piece WDL+DTZ in `engines/syzygy` (290 files, 940 MB, from tablebase.lichess.ovh). Detected automatically and also given to Stockfish as `SyzygyPath`. | Set `SYZYGY_PATH` to use another folder (e.g. 6- or 7-piece tables). |
| Human prediction (Engine A) | `teacher_engine/human.py` | `heuristic`: a rating-conditioned softmax. Always labelled as a heuristic. | Set `MAIA3_URL` (and optionally `MAIA3_MODEL=5M/23M/79M`) to a Maia-3 inference service. |

**Maia-3 service contract.** The engine sends `POST {MAIA3_URL}/policy` with
`{"fen", "elo_self", "elo_oppo", "moves": [uci...], "model"}`. The service must return
`{"policy": {"e2e4": 0.31, ...}}`, taken from the model's **policy output**. Maia's UCI value outputs are not used.
Keep that service as its own process: Maia-3 is AGPL-3.0, so legal should review it before any commercial deployment (PRD §18).

## Live teacher API (for integrating apps)

The live teacher is a stateless JSON API: the integrating app keeps its own lesson and session state and calls these endpoints. Chess Lab's **Live teacher** tab is the test bench for it, and interactive docs are at `/docs` under "live teacher". All requests take `fen` and `rating` (the student's rating); `base` is the time control in seconds.

| Endpoint | When the app calls it | Returns |
|---|---|---|
| `POST /live/prepare` `{fens, rating}` | Before class, for the lesson's positions | Queues background work. `POST /live/prepare/status` reports readiness. A prepared panel opens in about 1 s. |
| `POST /live/panel` | A position is shown | Fast part, about 1 s: teacher-only evaluation, likely moves at the rating with tags, the tempting mistake and why, the chance of finding the best move, wait guidance, the five-element profile, and hints if prepared |
| `POST /live/panel/full` | Right after `/live/panel` | What to teach at this level (orchestrator), goals and plan, practical value, the full-depth evaluation with the equally good moves, and the hint ladder. Takes 5–8 s the first time, then is cached. |
| `POST /live/hint` `{level}` | The student asks for help | One rung of the ladder: 1 goal, 2 element (what the right move changes), 3 area (the piece), 4 the move. Each rung carries its evidence. |
| `POST /live/respond` `{move, seconds?, hints_used?}` | The student plays a move | The verdict (best / good / inaccuracy / mistake / blunder, plus whether it was the tempting mistake), what to say to the student (no engine numbers), teacher notes, how popular the move is at the rating, and for mistakes the element given away plus the refutation line |
| `POST /live/class` `{answers}` | A group answers | The class's moves against the predicted spread at the rating, and whether the class is ahead of, at, or behind its level |

- **Teacher-only data:** fields marked `teacher_only` (evaluations, lines) are for the teacher's screen. Student-facing text (hints, `say_to_student`) never contains engine numbers.
- **Wait guidance:** uses the own model's learned think times (`/find`) when that service is running. Until then it is a heuristic from the human model's probability, and labelled as such.
- **Storage:** the analysis cache and preparation queue live in `data/coach.db` (SQLite, the same tables planned for PostgreSQL).

## Position intelligence (the central framework)

The Teacher Engine answers "what does a human need to understand to play this position well?". It does this through three pillars, which the orchestrator combines.

| Engine | Module | Key outputs |
|---|---|---|
| Strategic Goal Engine | `teacher_engine/goals.py` | A fixed ontology of 21 measurable goals across 12 categories, plus dynamic prophylaxis goals. Goals are ranked with G = wR·R + wF·F + wB·B + wU·U + wD·D − wC·C − wK·K for both sides. Each goal carries the six-level hierarchy, conflicts and current, desired, failed and idealised positions. There are also goal-prediction exercises and goal tracking through a game. |
| Tactical Landscape Engine | `teacher_engine/tactics.py` | Threats for both sides, opportunities and latent tactics. Traps are scored with T = P_human × L × C and come with a seven-layer explanation. Also poisoned material, dependencies, hidden resources, move-order traps, transformations, and the goal → obstacle → preparation → reassessment chain. Tactical composition covers trap removal, trap creation and motif isolation. |
| Practical Value Engine | `teacher_engine/practical.py` | Acceptable-move count, the chance a player finds an acceptable move, temptation, defensive responsibilities, plan clarity, trap risk, how hard the next decision is, and an ease score. It also compares two positions' practical value. |
| Orchestrator | `teacher_engine/orchestrator.py` | Decides what to teach from the position's characteristics (PRD §5), scaled to the student's level, and covers the ten teaching dimensions. |

Endpoints: `POST /position` (the full report), `/goals`, `/goals/compose`, `/goals/exercise`, `/goals/track`, `GET /goals/ontology`, `/tactics`, `/tactics/obstacles`, `/tactics/compose` and `/practical`.
Lessons now open with goal prediction and "see the destination" before any move prediction.

## Connecting Maia-3 (cloned in `vendor/maia3`)

Maia-3's UCI front end only prints its top 20 moves. `maia_service.py` runs the model in its own process and returns the policy-head probabilities for every legal move:

```powershell
python -m venv $HOME\.maia3-venv
& $HOME\.maia3-venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
& $HOME\.maia3-venv\Scripts\python -m pip install huggingface-hub numpy chess
& $HOME\.maia3-venv\Scripts\python maia_service.py --model maia3-23m --port 8766
.venv\Scripts\python -m uvicorn app:app --port 8765
```

The virtualenv lives in a short path because PyTorch's dependencies exceed Windows' 260-character path limit inside deeply nested folders. The first start downloads the checkpoint (23M: 92 MB) into the Hugging Face cache.
Chess Lab finds a service on `127.0.0.1:8766` by itself at startup. Set `MAIA3_URL` to use another address, or `MAIA3_AUTODETECT=0` to turn detection off. If the service stops answering, predictions fall back to the heuristic, and `/status` reports `human_model_error`.

## Custom probability engine (over Maia-3, for every rating range)

```
score(move) = alpha_r · log p_maia(move) + Σ w_r,i · feature_i(move)        p = softmax over legal moves
```

- **Features** (`teacher_engine/move_features.py`): capture, recapture, check, castling, king move, pawn move, retreat, hangs the moved piece, wins material, promotion, engine loss (optional), and time trouble × log p.
- **Rating bands** (default): <1000, 1000–1200, …, 2200–2400, 2400+. Each band gets its own `alpha` and `w`. A pooled fit over all ratings comes first, and each band is shrunk towards it, so bands with little data stay sensible. Bands with under 200 training positions use the pooled weights. For a rating between two band centres, the weights are interpolated, so every rating gets its own model.
- **Fitting** (`scripts/fit_predictor.py`, run with the Maia virtualenv while the Maia service is running): maximum likelihood of the moves actually played, split by game into train and held-out sets.
  - **Report:** log-loss, top-1 accuracy and calibration (ECE) per band, custom vs plain Maia. It is written to `data/custom_predictor_report.md`.
  - **Cache:** Maia policies are cached in `data/maia_policy_cache.jsonl`, so refitting is fast.

```powershell
& $HOME\.maia3-venv\Scripts\python scripts\fit_predictor.py --selftest
& $HOME\.maia3-venv\Scripts\python scripts\fit_predictor.py --pgn C:\path\to\games --activate
& $HOME\.maia3-venv\Scripts\python scripts\fit_predictor.py --pgn C:\path\to\games --stockfish engines\stockfish\stockfish-windows-x86-64-universal.exe --activate
```

- **Games:** they need `WhiteElo`/`BlackElo` headers. `%clk` comments (as in Lichess exports) enable the time-trouble feature. Decompress `.pgn.zst` files first.
- **Activation:** `--activate` switches Chess Lab to the model only if it beats Maia on held-out games. Restart Chess Lab afterwards; the header then reads "custom over maia3-23M".
- **Overrides:** `HUMAN_MODEL=custom` forces the custom model, and `HUMAN_MODEL=maia` ignores it.
- **Personalisation:** to model one student, pass only their games (or one club's).

## Your own human-move model (`own_model/`, own code, no Maia code)

A rating-conditioned residual network trained from scratch on rated games (e.g. the Lichess open database, CC0). It uses the same HTTP contract as the Maia service, so Chess Lab, the custom probability engine and the fitting script all work with it unchanged.

| Step | Command (Maia virtualenv) | Notes |
|---|---|---|
| 1. Prepare data | `python -m own_model.prepare_data lichess_db_standard_rated_2018-01.pgn.zst --per-band 1000000` | Multiprocess. Rated standard games with both ratings; bullet skipped (`--min-base 180`); bands balanced; about 2% of games held out for evaluation (with legal moves stored). Reading `.zst` needs the `zstandard` package. |
| 2. Train | `python -m own_model.train --steps 200000` | GPU with mixed precision if available. Each batch is balanced across bands. Loss = move + 0.5 × game result. Evaluated per band on held-out games (log-loss, top-1, illegal moves masked). Writes `checkpoints/best.pt`, `last.pt`, `metrics.jsonl` and `report.md`; `--resume` continues. |
| 3. Serve | `python -m own_model.serve` | `POST /policy`, `GET /health` on port 8767. |
| 4. Use in Chess Lab | `$env:HUMAN_BASE = "own"` before starting Chess Lab | The header shows the model's name. `fit_predictor.py --maia-url http://127.0.0.1:8767` fits the per-rating adjustment layer on top of it. |

- **Encoding** (`own_model/encoding.py`): the side to move is always "at the bottom", with 4 positions of history. Moves are from × to (4096) plus 72 under-promotion slots. Ratings use 100-point bins (600–2800+); the clock uses 8 bins.
- **Model** (`own_model/model.py`): 10 residual blocks × 128 channels by default, about 8.9M parameters. Ratings and time modulate every block (FiLM).
  - **Heads:** the move, the game result, and a per-move **think time**.
- **Time (from Lichess `%clk` timestamps):** both players' clocks, the base time and increment, the share of base time left, who is ahead on the clock, and how long the opponent took on their last move. The training target is the time spent on the played move.
  - **Games without timestamps** (or without a time control) are kept. Their time inputs are marked "unknown", and they train the move and result heads; only the think-time loss skips them.
- **"How long would a player of this level need to find this move, if they can?"** `POST /find` on the model service answers this, for each rating:
  - the think time when that move is played;
  - the probability of finding it with 5 s, 15 s, 30 s, 1 min, 3 min and 10 min available;
  - the probability with a full clock ("if he can");
  - a verdict, from "usually finds it" to "almost never finds it".
- **Importing your own PGN files:** point the converter at a file, a folder (searched recursively) or a wildcard. Every game needs `WhiteElo` and `BlackElo` headers. Timestamps and the `TimeControl` header are optional. Convert each source separately into the same folder with its own `--tag`, then train once on everything.

```powershell
& $HOME\.maia3-venv\Scripts\python -m own_model.prepare_data C:\chess-data\my-games --tag own --default-tc 5400+30 --rating-offset 0 --min-ply 8
& $HOME\.maia3-venv\Scripts\python -m own_model.prepare_data lichess_db_standard_rated_2018-01.pgn.zst --tag lichess --rated-only
& $HOME\.maia3-venv\Scripts\python -m own_model.train --steps 200000
```

  - **`--default-tc`:** the time control for games without a `TimeControl` header. FIDE-style headers like `40/5400+30:1800+30` are read automatically.
  - **`--bands`:** rating band edges used to balance positions. For strong-player collections, split the top, e.g. `--bands 0,1800,2000,2200,2300,2400,2500,2600,2700,3400`. All sources in one output folder must use the same bands.
  - **`--rating-offset`:** shifts that source's ratings onto a common scale, e.g. if mixing FIDE-rated games with Lichess ratings.
  - **Games without timestamps:** they train the move and result predictions; only the think-time output needs `%clk`.
  - **Smoke test:** done on 120 Maia self-play games (`data/sample`). Conversion, training, the per-band report, serving, `/find` and the Chess Lab adapter all work.
- **GPU training** needs the CUDA build of PyTorch: `pip install torch --index-url https://download.pytorch.org/whl/cu124`, about 2.5 GB.

## API (PRD §13)

| Endpoint | Purpose |
|---|---|
| `POST /predict` | Human candidate moves for each rating band. Returns regret, temptation, discovery difficulty, entropy and expertise gap. |
| `POST /evaluate` | Per-move objective evaluation, plus a tablebase probe. |
| `POST /features`, `POST /delta` | Strategic features (Engine B) and ΔF between two positions. |
| `POST /compare` | Move vs move (`fen` + `moves`) or position vs position (`fens`). |
| `POST /compose` | Composition engine. Modes: `minimal_contrast`, `exception`, `temptation`, `concept_isolation`, `difficulty_progression`, `plan_preparation`. |
| `POST /simplify` | Concept isolation: removes pieces while the best move is preserved. |
| `POST /simulate` | Maia/Stockfish mixes and a forced plan, with branching continuations. |
| `POST /detect` | Teaching moments in a PGN game, using T = αR + βC + γG + δV. |
| `POST /explain` | Evidence-tagged statements. Abstains when nothing supports a claim, and flags anything that needs coach review. |
| `POST /lesson`, `POST /storyboard` | The 7-step lesson and multi-move storyboard frames. |
| `POST /validate` | Legality, material consistency, evaluation and reachability labelling. |
| `POST /retrieve`, `POST /ingest` | Position library with pawn-structure similarity. |
| `POST/GET /feedback` | Coach approvals and rejections. |

## What's MVP vs the full PRD

- **Storage.** JSON files in `data/` stand in for PostgreSQL and pgvector. The record shapes match §12.
- **Composition.** Mutation search runs in Python with a two-stage beam (a fast screen, then a full evaluation). It uses the fitness F = wC·C + wH·H + wS·S + wR·R − wN·N − wD·D. Mutations that only hang a piece are rejected as "unrelated tactics". Evolutionary search and a C++ core are not built yet.
- **The five strategic elements.** Every strategic statement belongs to king safety, material, pawn structure, space or piece activity.
  - `teacher_engine/elements.py` scores each element for both sides from measured features. These are heuristic measurements, not evaluations.
  - `differences.py` tags each statement with its element.
  - The Features tab shows the profile, and each composed card shows a seed → composed table with the element that changed most.
  - Compose → "Strategic element" (`constraints.target_element`) keeps only contrasts where that element is the dominant change. Targeting material adds pawn-down and exchange-down mutations.
- **Strategic mutations.** By default (`constraints.mutation_style = "strategic"`), `teacher_engine/strategic_mutations.py` changes one strategic fact at a time:
  - **pawn tension** resolved by either side, from legal moves (...cxd4 exd4/cxd4/Nxd4, dxc5 Bxc5, or the capture alone so the recapture becomes the decision);
  - **a pawn** one step further or less advanced (...h6 hook, c5–c4 lock, central advances);
  - **a piece** on another square it could reach, or back home (bishop on c8 instead of d7). Rooks only change file along their rank, and bishops keep their square colour;
  - **an exchange** (queens, same-coloured bishops, knights, bishop for knight when it decides who keeps the bishop pair).

  Each card lists "What changes strategically" (files, tension, holes, pawn weaknesses, outposts, bishop pair, activity). Fitness rewards a named strategic change. `mutation_style = "local"` restores the old random relocations.
- **Legality.** `teacher_engine/legality.py` filters every composed, idealised and tactical-mutation position. It rejects invalid boards, impossible or (by default) any promoted pieces, two same-coloured bishops, pawn file changes that the opponent's missing material can't pay for, and a bishop outside its unopened cage. Bishops are only relocated within their square colour. These are necessary conditions: no proof game is searched.
- **Concepts.** Ten concepts are detected by rule, and objectives are mapped to them by keyword. Seed positions are in `compose.SEEDS`.
- **Explanations.** They are templated from engine lines and feature deltas. No LLM is used yet. When one is added, it should only rephrase the `statements` list, never add claims.
- **Not built yet.** Student models and personalisation, the GSAP animations (the storyboard frames hold the data), and the 200-position benchmark.
