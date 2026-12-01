# CircleChess tutor engine

The tutor as a service that every CircleChess app calls: the website, a mobile app, a classroom tool, and the test pages in this project (`/tutor` for students, Chess Lab at `/` for teachers). The interfaces are thin clients. Every decision is made in the engine.

```
apps ──HTTP──>  tutor_engine (API v1, /v1/...)          sessions · courses · students
                    │
                    └──> teacher_engine                   frameworks · labels · explanations · walkthroughs
                              ├──> Stockfish 19 + Syzygy  what is good or bad
                              └──> CircleChess human model (own_model, port 8767)   what players play, how long they think
```

## Rules the engine keeps

- **The server holds the answers.** A client gets the best move or the explanation only after the student finds it, or asks for the answer.
- **No engine terms or numbers in student-facing text.** Moves are "about as good", "a little worse" and so on, never +0.65 or percentages of expected score.
- **Ratings are FIDE ratings** (`RATING_POOL=fide`; set it to `lichess` for online ratings).

## Package layout

| Module | What it does |
|---|---|
| `tutor_engine/sessions.py` | Practising a position: the first question (fitted to the position), timed nudges (questions first, then hints), judging moves with instructive labels (move-order mistake, ignores the threat, allows a fork…), "show me what happens", the solution with the explanation, the heat-map hint, walking through a position (one framework at a time) or a game (stopping at key moments) |
| `tutor_engine/courses.py` | The course library: course folders (name contains "Course" or "puzzles") with "Module …" subfolders or PGN files. `PuzzleFEN`/`PuzzleMove`/`Lesson`/`Theme` tags are used; the coach's PGN comments become the "Coach's note" in the explanation |
| `tutor_engine/students.py` | Progress per student: results per position, per module, per theme, and the next unsolved position |
| `tutor_engine/api.py` | The HTTP API, version 1 |

## API v1

All requests and responses are JSON. `student` is any stable id from the calling app; with it, results are saved.

| Method | Path | Body / query | Returns |
|---|---|---|---|
| GET | `/v1/tutor/info` | | engine version, human model, evaluator |
| POST | `/v1/tutor/sessions` | `fen`, `rating`, `prev_fen?`, `last_move?`, `student?` | `session`, opening `messages`, `nudge_times` (seconds). No answer |
| POST | `/v1/tutor/nudge` | `session` | the next nudge: `kind` (question/hint), `text`, `framework`, optional `action` (e.g. a position with the opponent to move) |
| POST | `/v1/tutor/move` | `session`, `move` (UCI or SAN), `seconds?` | correct: `message`, `explanation`, `next`; wrong: `label` (e.g. "Move-order mistake"), `message` (a question, no answer), `can_show_why` |
| POST | `/v1/tutor/why-not` | `session`, `move` | the opponent's answer to a wrong move, as a `line` to play on the board (never the best move) |
| POST | `/v1/tutor/solution` | `session` | the best move and the explanation (the student gave up) |
| POST | `/v1/tutor/heat` | `session` | a 64-square `heat` map over the area where the action is (a region, not a move) |
| POST | `/v1/tutor/tour` | `session`, `step`, `reveal` | one framework step: the question; with `reveal=true` the answer, a follow-up, and `show` (arrows and squares to draw) |
| POST | `/v1/tutor/walks` | `pgn`, `rating`, `side` (white/black/both) | the game's moves and its key moments (`stops`), what was played there stays hidden |
| POST | `/v1/tutor/walks/reveal` | `walk`, `index` | after the student tried a key moment: what was played in the game, and how good it was |
| GET | `/v1/courses` | | every course and module, with the number of positions |
| POST | `/v1/courses/sessions` | `course`, `module`, `index?`, `rating`, `student?` | a session on a course position (the student's next unsolved one when `index` is omitted), with `course` info and the lesson |
| GET | `/v1/students/{student}/progress` | `course?` | totals, per module, per theme (weakest first), and what was done |
| POST | `/v1/board/lines` | `fen`, `lines` (lists of SAN) | the moves written in a message, as playable lines (ours or the opponent's) |

Interactive documentation, with every field: `http://localhost:8765/docs`.

## A session, from an app's point of view

1. `POST /v1/courses/sessions {course, module, student}` returns the session, the opening question and the nudge times.
2. Show the position and the question. When a nudge time passes, or the student asks for help, call `POST /v1/tutor/nudge`.
3. The student moves: call `POST /v1/tutor/move`.
   - **Wrong:** show the label and the question. Offer `why-not`, which plays the line on the board.
   - **Correct:** show the explanation, starting with the coach's note. Then go to the next position.
4. `GET /v1/students/{student}/progress` gives what to practise next, and the weakest themes.

## Running it

```
.venv\Scripts\python -m uvicorn app:app --port 8765
$HOME\.maia3-venv\Scripts\python -m own_model.serve --port 8767 --checkpoint data\own_model_v3\checkpoints\best.pt
```

Set the environment for the first command: `HUMAN_BASE=own`, `MAIA3_AUTODETECT=0`. The `teacher-chess-lab` and `teacher-own-model` entries in `.claude\launch.json` do the same.
