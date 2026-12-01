"""CircleChess tutor engine.

The tutor as a service that every CircleChess app can use, separate from any one interface:

    sessions   practise a position: questions, timed nudges, judging moves (with instructive labels such as
               "move-order mistake"), explanations, walking through a position or a game
    courses    the course library (PGN courses and puzzle sets) as practice material
    students   progress per student: results, per module and per theme, what to practise next
    api        the HTTP API (version 1, mounted at /v1)

Analysis comes from teacher_engine (Stockfish, the CircleChess human-move model, thinking frameworks).
See TUTOR_ENGINE.md for the API.
"""
API_VERSION = "1.0"
