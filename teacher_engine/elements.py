"""The five strategic elements: king safety, material, pawn structure, space, piece activity.

Every strategic statement the engine makes belongs to one of these. Each element is scored for
both sides from measured board features (higher = better for that side), so two positions can be
compared element by element: "the only thing that changed is the pawn structure".
Scores are heuristic measurements, not evaluations; Stockfish remains the judge of who is better.
"""
from __future__ import annotations

import chess

from . import features as F
from .evaluator import PIECE_VALUE

ELEMENTS = ["king_safety", "material", "pawn_structure", "space", "activity"]
TITLE = {"king_safety": "King safety", "material": "Material", "pawn_structure": "Pawn structure",
         "space": "Space", "activity": "Piece activity"}
# how big a change counts as "one unit" for each element (used to pick the element that changed most)
SCALE = {"king_safety": 1.5, "material": 1.0, "pawn_structure": 1.0, "space": 3.0, "activity": 4.0}
NAME = {chess.WHITE: "White", chess.BLACK: "Black"}


def _king_safety(board: chess.Board, color: bool, f: dict) -> tuple[float, dict]:
    ks = f["sides"]["white" if color else "black"]["king_safety"]
    k = board.king(color)
    queens_on = bool(board.pieces(chess.QUEEN, not color))
    attack_weight = 1.0 if queens_on else 0.4
    # shield: a pawn right in front of the king counts 1, one step further 0.5 (it has loosened)
    step = 8 if color == chess.WHITE else -8
    shield = 0.0
    for df in (-1, 0, 1):
        fl = chess.square_file(k) + df
        if not 0 <= fl <= 7:
            continue
        for dist, val in ((1, 1.0), (2, 0.5)):
            s = k + step * dist + df
            if 0 <= s < 64 and board.piece_at(s) == chess.Piece(chess.PAWN, color):
                shield += val
                break
    missing_shield = 3 - shield
    open_near = len(ks.get("open_files_near_king", []))
    zone = ks.get("zone_squares_attacked", 0)
    holes_near = sum(1 for s in chess.SQUARES
                     if chess.square_distance(s, k) <= 2 and F._rel_rank(s, color) in (1, 2)
                     and not board.piece_at(s) and not F._can_ever_be_attacked_by_pawn(board, s, color))
    central = chess.square_file(k) in (3, 4) and F._rel_rank(k, color) == 0 and not board.has_castling_rights(color)
    score = 10 - attack_weight * (1.0 * missing_shield + 1.2 * open_near + 0.6 * zone + 0.6 * holes_near + 1.5 * central)
    return round(score, 2), {"pawn shield": f"{3 - missing_shield}/3", "open files near king": open_near,
                             "king-zone squares attacked": zone, "holes next to king": holes_near,
                             "uncastled king in centre": central, "enemy queen on board": queens_on}


def _material(board: chess.Board, color: bool) -> tuple[float, dict]:
    pts = sum(PIECE_VALUE[p.piece_type] for p in board.piece_map().values()
              if p.color == color and p.piece_type != chess.KING) / 100
    pair = len(board.pieces(chess.BISHOP, color)) >= 2
    counts = {PIECE_NAME: len(board.pieces(pt, color)) for pt, PIECE_NAME in
              ((chess.QUEEN, "Q"), (chess.ROOK, "R"), (chess.BISHOP, "B"), (chess.KNIGHT, "N"), (chess.PAWN, "P"))}
    return round(pts + (0.5 if pair else 0), 2), {"points": pts, "bishop pair": pair,
                                                   "pieces": " ".join(f"{v}{k}" for k, v in counts.items() if v)}


def _pawn_structure(f: dict, side: str) -> tuple[float, dict]:
    ps = f["sides"][side]["pawn_structure"]
    passed_bonus = 0.0
    for sq in ps["passed"]:
        rr = F._rel_rank(chess.parse_square(sq), side == "white")
        passed_bonus += 1.0 + 0.3 * max(0, rr - 3)
    holes = len(f["sides"][side]["weaknesses"]["holes"])
    score = (10 - 1.0 * len(ps["isolated"]) - 0.7 * len(ps["doubled"]) - 0.8 * len(ps["backward"])
             - 0.5 * max(0, ps["islands"] - 1) - 0.25 * holes + passed_bonus)
    return round(score, 2), {"islands": ps["islands"], "isolated": ps["isolated"], "doubled": ps["doubled"],
                             "backward": ps["backward"], "passed": ps["passed"], "holes": holes}


def _space(board: chess.Board, color: bool, f: dict) -> tuple[float, dict]:
    side = "white" if color else "black"
    controlled = f["control"][f"{side}_squares_in_enemy_half"]
    advanced = 0
    for s in board.pieces(chess.PAWN, color):
        rr = F._rel_rank(s, color)
        if 2 <= chess.square_file(s) <= 5 and rr >= 3:
            advanced += rr - 2
    # room behind the pawns: own-half squares not attacked by enemy pawns
    room = sum(1 for s in chess.SQUARES if F._rel_rank(s, color) in (2, 3, 4) and not board.piece_at(s)
               and not any(board.piece_at(a) == chess.Piece(chess.PAWN, not color) for a in board.attackers(not color, s)))
    score = controlled + 1.5 * advanced + 0.2 * room
    return round(score, 2), {"squares controlled in enemy half": controlled, "central pawn advance": advanced,
                             "safe room behind pawns": room}


def _activity(f: dict, side: str, board: chess.Board, color: bool) -> tuple[float, dict]:
    s = f["sides"][side]
    mob = s["mobility"]["total_useful"]
    restricted = len(s["mobility"]["restricted"])
    bad = len(s["mobility"]["bad_bishops"])
    undeveloped = s["development"]["count"]
    on_outpost = sum(1 for sq in s["weaknesses"]["outposts"]
                     if board.piece_at(chess.parse_square(sq)) and board.piece_at(chess.parse_square(sq)).color == color
                     and board.piece_type_at(chess.parse_square(sq)) in (chess.KNIGHT, chess.BISHOP))
    score = mob - 1.5 * restricted - 1.0 * bad - 1.5 * undeveloped + 2.0 * on_outpost
    comp = {"useful mobility": mob, "restricted pieces": s["mobility"]["restricted"],
            "bad bishops": s["mobility"]["bad_bishops"], "undeveloped minors": undeveloped,
            "pieces on outposts": on_outpost}
    from .strategic_mutations import is_endgame
    k = board.king(color)
    if is_endgame(board) and k is not None:
        # in the endgame the king is a fighting piece: centralised, close to the pawns
        centre = max(abs(chess.square_file(k) - 3.5), abs(chess.square_rank(k) - 3.5)) - 0.5   # 0 (centre) .. 3 (edge)
        pawns = list(board.pieces(chess.PAWN, chess.WHITE) | board.pieces(chess.PAWN, chess.BLACK))
        near = min((chess.square_distance(k, p) for p in pawns), default=4)
        ahead = 0   # king in front of its own pawn(s)
        step = 1 if color == chess.WHITE else -1
        for p in board.pieces(chess.PAWN, color):
            if chess.square_file(p) - 1 <= chess.square_file(k) <= chess.square_file(p) + 1 and                     (chess.square_rank(k) - chess.square_rank(p)) * step > 0:
                ahead = 1
        king_act = 2.0 * (3 - centre) + 1.5 * (4 - min(near, 4)) + 2.0 * ahead
        score += king_act
        comp.update({"king centralisation (0 edge–3 centre)": round(3 - centre, 1),
                     "king distance to nearest pawn": near, "king in front of own pawn": bool(ahead)})
    return round(score, 2), comp


# plain words for each measured component: (phrase when the number goes up, phrase when it goes down)
_WORDS = {
    "squares controlled in enemy half": ("{s} controls more squares in the opponent's half",
                                         "{s} controls fewer squares in the opponent's half"),
    "central pawn advance": ("{s}'s central pawns are further advanced", "{s}'s central pawns are less advanced"),
    "safe room behind pawns": ("{s} has more room behind its pawns", "{s} has less room behind its pawns"),
    "useful mobility": ("{s}'s pieces have more useful squares", "{s}'s pieces have fewer useful squares"),
    "holes next to king": ("there are more weak squares next to {s}'s king", "there are fewer weak squares next to {s}'s king"),
    "open files near king": ("more files are open near {s}'s king", "fewer files are open near {s}'s king"),
    "king-zone squares attacked": ("more squares next to {s}'s king are attacked", "fewer squares next to {s}'s king are attacked"),
    "king centralisation (0 edge–3 centre)": ("{s}'s king is more central", "{s}'s king is less central"),
    "king distance to nearest pawn": ("{s}'s king is further from the pawns", "{s}'s king is closer to the pawns"),
    "undeveloped minors": ("{s} has more undeveloped pieces", "{s} has fewer undeveloped pieces"),
    "pieces on outposts": ("{s} has more pieces on outposts", "{s} has fewer pieces on outposts"),
    "points": ("{s} has more material", "{s} has less material"),
    "islands": ("{s} has more pawn islands", "{s} has fewer pawn islands"),
    "holes": ("{s} has more holes in its camp", "{s} has fewer holes in its camp"),
}


def component_sentence(side: str, key: str, before, after) -> str:
    """'White', 'useful mobility', 18, 22 -> "White's pieces have more useful squares (18 → 22)"."""
    if isinstance(before, list):
        gone, new = sorted(set(before) - set(after)), sorted(set(after) - set(before))
        name = key.rstrip("s") if key.endswith("s") else key
        parts = ([f"{', '.join(new)} becomes {name}" if len(new) == 1 else f"{', '.join(new)} become {key}"] if new else []) + \
                ([f"{', '.join(gone)} is no longer {name}" if len(gone) == 1 else f"{', '.join(gone)} are no longer {key}"] if gone else [])
        return f"for {side}, " + " and ".join(parts) if parts else f"{side}'s {key} change"
    up, down = _WORDS.get(key, ("{s}'s " + key + " goes up", "{s}'s " + key + " goes down"))
    return (up if after > before else down).format(s=side) + f" ({before:g} → {after:g})"


def profile(board: chess.Board, f: dict | None = None) -> dict:
    """{element: {"white": score, "black": score, "edge": white-black, "components": {...}, "verdict": str}}"""
    f = f or F.extract(board)
    out = {}
    for color in (chess.WHITE, chess.BLACK):
        side = "white" if color else "black"
        vals = {"king_safety": _king_safety(board, color, f), "material": _material(board, color),
                "pawn_structure": _pawn_structure(f, side), "space": _space(board, color, f),
                "activity": _activity(f, side, board, color)}
        for el, (score, comp) in vals.items():
            out.setdefault(el, {"title": TITLE[el], "components": {}})
            out[el][side] = score
            out[el]["components"][side] = comp
    for el, d in out.items():
        d["edge"] = round(d["white"] - d["black"], 2)
        u = abs(d["edge"]) / SCALE[el]
        who = "White" if d["edge"] > 0 else "Black"
        d["verdict"] = "level" if u < 0.5 else (f"{who} slightly better" if u < 1.5 else f"{who} clearly better")
    return out


def diff(seed: chess.Board, comp: chess.Board, statements: list[tuple[str, str]] | None = None) -> dict:
    """Element-by-element comparison of two positions, with the element that changed most."""
    p1, p2 = profile(seed), profile(comp)
    rows = []
    for el in ELEMENTS:
        a, b = p1[el], p2[el]
        if el == "material":   # an even trade is not a material change: compare the balance (bishop pair included)
            change = abs(b["edge"] - a["edge"]) / SCALE[el]
        else:
            change = max(abs(b["white"] - a["white"]), abs(b["black"] - a["black"])) / SCALE[el]
        rows.append({"element": el, "title": TITLE[el],
                     "white": [a["white"], b["white"]], "black": [a["black"], b["black"]],
                     "edge": [a["edge"], b["edge"]], "verdict": [a["verdict"], b["verdict"]],
                     "change": round(change, 2), "changed": change >= 0.35,
                     "statements": [t for e, t in (statements or []) if e == el]})
        if rows[-1]["changed"] and not rows[-1]["statements"]:   # fall back to the measured components
            for side in ("white", "black"):
                c1, c2 = a["components"][side], b["components"][side]
                for k in c1:
                    if c1[k] != c2[k] and not isinstance(c1[k], (list, bool)) and isinstance(c1[k], (int, float)):
                        rows[-1]["statements"].append(component_sentence(side.capitalize(), k, c1[k], c2[k]))
                    elif isinstance(c1[k], list) and set(c1[k]) != set(c2[k]):
                        rows[-1]["statements"].append(component_sentence(side.capitalize(), k, c1[k], c2[k]))
    primary = max(rows, key=lambda r: r["change"])
    return {"rows": rows, "primary": primary["element"] if primary["change"] >= 0.35 else None,
            "primary_title": TITLE[primary["element"]] if primary["change"] >= 0.35 else None,
            "changed": [r["element"] for r in rows if r["changed"]]}
