"""Strategic Goal Engine.

A move is an action, a plan is a sequence of actions, a strategic goal is a desirable
future state of the position. This module provides:

* a fixed ontology of measurable strategic goals (no free-form LLM goals),
* goal detection and ranking for BOTH players:  G = wR·R + wF·F + wB·B + wU·U + wD·D − wC·C − wK·K,
* the six-level hierarchy  goal → plan → conditions → actions → desired position → exploitation,
* goal composition: current / desired / failed / idealised positions,
* goal-conflict detection, goal tracking through a PGN, and goal-prediction exercises.

Every goal is *inferred* from measurable features and verified lines. Player intentions are
only asserted when a human annotation says so.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import chess
import chess.pgn

from . import legality as L
from . import features as F
from .core import move_evals, rt
from .evaluator import PIECE_VALUE, expected_score

NAMES = {chess.WHITE: "white", chess.BLACK: "black"}


@lru_cache(maxsize=8192)
def feats(fen: str) -> dict:
    return F.extract(chess.Board(fen))


def _rel_sq(color, file, rel_rank):
    return chess.square(file, rel_rank if color == chess.WHITE else 7 - rel_rank)


def _central_files_squares(color):
    return [_rel_sq(color, f, r) for f in (3, 4) for r in (3, 4)]  # d4 e4 d5 e5 from either side


def _advanced_central_pawns(b: chess.Board, color: bool) -> list[int]:
    """Pawns of `color` on files c–f that stand on their 4th rank or beyond."""
    return [p for p in b.pieces(chess.PAWN, color) if 2 <= chess.square_file(p) <= 5 and F._rel_rank(p, color) >= 3]


def _pawn_attacked_by_pawn(b, sq, by):
    return any(b.piece_at(a) == chess.Piece(chess.PAWN, by) for a in b.attackers(by, sq))


def _non_pawn_material(b, color):
    return sum(PIECE_VALUE[b.piece_at(s).piece_type] for s in chess.SquareSet(b.occupied_co[color])
               if b.piece_at(s).piece_type not in (chess.PAWN, chess.KING))


def _castled_like(b, color):
    k = b.king(color)
    return k is not None and F._rel_rank(k, color) == 0 and chess.square_file(k) in (0, 1, 2, 6, 7)


# ============================================================================ ontology
@dataclass
class Goal:
    id: str
    category: str
    name: str
    metric: str
    plan: str
    conditions: list[str]
    exploitation: str
    durability: float
    measure: Callable[[chess.Board, bool], float]
    relevance: Callable[[chess.Board, bool], tuple[float, str]]
    need: float = 1.0
    defensive: bool = False

    def info(self):
        return {"id": self.id, "category": self.category, "name": self.name, "metric": self.metric,
                "plan": self.plan, "conditions": self.conditions, "exploitation": self.exploitation,
                "durability": self.durability, "defensive": self.defensive}


def _S(b, c):
    return feats(b.fen())["sides"][NAMES[c]]


def _O(b, c):
    return feats(b.fen())["sides"][NAMES[not c]]


# --- measures (higher = closer to the goal) -------------------------------------------
def m_restricted(b, c):
    s = _S(b, c)["mobility"]
    return -(len(s["restricted"]) + len(s["bad_bishops"]))


def r_restricted(b, c):
    s = _S(b, c)["mobility"]
    n = len(s["restricted"]) + len(s["bad_bishops"])
    names = s["restricted"] + [f"bad bishop {x}" for x in s["bad_bishops"]]
    return min(1.0, 0.3 * n), (f"restricted: {', '.join(names)}" if names else "no restricted pieces")


def m_develop(b, c):
    return -_S(b, c)["development"]["count"] - (0 if _castled_like(b, c) else 1)


def r_develop(b, c):
    n = _S(b, c)["development"]["count"] + (0 if _castled_like(b, c) else 1)
    return min(0.8, 0.15 * n) if b.fullmove_number < 20 else 0.08 * n, f"{_S(b, c)['development']['count']} undeveloped minor(s); king {'safe' if _castled_like(b, c) else 'not castled'}"


def m_outpost(b, c):
    posts = set(_S(b, c)["weaknesses"]["outposts"])
    return sum(1 for s in b.pieces(chess.KNIGHT, c) | b.pieces(chess.BISHOP, c) if chess.square_name(s) in posts)


def r_outpost(b, c):
    posts = _S(b, c)["weaknesses"]["outposts"]
    if not posts:
        return 0.05, "no outpost squares available"
    return (0.15 if m_outpost(b, c) else 0.55), f"outposts available: {', '.join(posts[:4])}"


def m_opp_mobility(b, c):
    return -_O(b, c)["mobility"]["total_useful"]


def r_opp_mobility(b, c):
    mine, theirs = _S(b, c)["mobility"]["total_useful"], _O(b, c)["mobility"]["total_useful"]
    return (0.45 if mine > theirs else 0.25), f"useful mobility {mine} vs {theirs}"


def m_counterplay(b, c):
    f = feats(b.fen())
    return -(len(f["tension"]["available_breaks"][NAMES[not c]]) + len(_O(b, c)["dependencies"]["shared_targets"])
             + len(_S(b, c)["weaknesses"]["en_prise"]))


def r_counterplay(b, c):
    f = feats(b.fen())
    br = f["tension"]["available_breaks"][NAMES[not c]]
    hits = _O(b, c)["dependencies"]["shared_targets"]
    n = len(br) + len(hits)
    return min(0.9, 0.15 + 0.2 * n), (f"opponent breaks: {', '.join(x['san_hint'] for x in br)}" if br else "") + \
        (f"; double attacks on {', '.join(hits)}" if hits else "") or "little opposing counterplay"


def _weak_count(side):
    """Isolated, backward and doubled pawns; a passed pawn is a strength first, so it is not counted as isolated."""
    ps = side["pawn_structure"]
    passed = set(ps.get("passed", []))
    return (len([s for s in ps["isolated"] if s not in passed]) + len([s for s in ps["backward"] if s not in passed])
            + len(set(ps["doubled"])) / 2)


def m_create_weak(b, c):
    return _weak_count(_O(b, c))


def r_create_weak(b, c):
    f = feats(b.fen())
    contacts = f["tension"]["available_breaks"][NAMES[c]]
    base = 0.3 + 0.15 * min(2, len(contacts))
    ps = _O(b, c)["pawn_structure"]
    return min(0.8, base), f"opponent pawn islands {ps['islands']}; our breaks {', '.join(x['san_hint'] for x in contacts) or 'none'}"


def m_fix_weak(b, c):
    return -_weak_count(_S(b, c))


def r_fix_weak(b, c):
    n = _weak_count(_S(b, c))
    ps = _S(b, c)["pawn_structure"]
    w = [x for x in ps["isolated"] + ps["backward"] if x not in set(ps.get("passed", []))]
    return min(0.8, 0.3 * n), (f"own weaknesses: {', '.join(w)}" if w else "no pawn weaknesses")


def m_passed(b, c):
    return len(_S(b, c)["pawn_structure"]["passed"])


def r_passed(b, c):
    endgame = _non_pawn_material(b, chess.WHITE) + _non_pawn_material(b, chess.BLACK) <= 2600
    majority = False
    for files in ((0, 1, 2), (5, 6, 7), (3, 4)):
        mine = sum(1 for p in b.pieces(chess.PAWN, c) if chess.square_file(p) in files)
        theirs = sum(1 for p in b.pieces(chess.PAWN, not c) if chess.square_file(p) in files)
        majority |= mine > theirs
    r = (0.35 if majority else 0.1) + (0.35 if endgame else 0)
    return r, f"{'pawn majority' if majority else 'no majority'}; {'endgame' if endgame else 'middlegame'}"


def m_occupy_centre(b, c):
    sq = _central_files_squares(c)
    return sum(1 for s in sq if b.piece_at(s) and b.piece_at(s).color == c and b.piece_at(s).piece_type == chess.PAWN) \
        + 0.5 * sum(1 for s in sq if b.piece_at(s) and b.piece_at(s).color == c and b.piece_at(s).piece_type != chess.PAWN)


def r_occupy_centre(b, c):
    m = m_occupy_centre(b, c)
    opening = b.fullmove_number < 15
    return (0.55 if m < 2 and opening else 0.3 if m < 2 else 0.15), f"central occupation {m}"


def m_undermine(b, c):
    adv = _advanced_central_pawns(b, not c)
    return sum(1 for p in adv if _pawn_attacked_by_pawn(b, p, c)) - len(adv)


def r_undermine(b, c):
    adv = _advanced_central_pawns(b, not c)
    if not adv:
        return 0.05, "no advanced enemy centre"
    return min(0.9, 0.35 + 0.2 * len(adv)), f"advanced enemy centre pawns: {', '.join(chess.square_name(p) for p in adv)}"


def m_open_centre(b, c):
    f = feats(b.fen())["lines"]
    files = set(f["open_files"]) | set(f["half_open_files"][NAMES[c]])
    return sum(1 for x in "cdef" if x in files)


def r_open_centre(b, c):
    ok = b.king(not c)
    opp_uncastled = ok is not None and chess.square_file(ok) in (3, 4) and F._rel_rank(ok, not c) == 0
    ahead = _S(b, c)["development"]["count"] < _O(b, c)["development"]["count"]
    return 0.15 + (0.3 if opp_uncastled else 0) + (0.25 if ahead else 0), \
        f"enemy king {'in the centre' if opp_uncastled else 'sheltered'}; development {'ahead' if ahead else 'not ahead'}"


def m_space(b, c):
    ctl = feats(b.fen())["control"]
    return ctl["white_squares_in_enemy_half"] if c else ctl["black_squares_in_enemy_half"]


def r_space(b, c):
    ctl = feats(b.fen())["control"]
    mine, theirs = (ctl["white_squares_in_enemy_half"], ctl["black_squares_in_enemy_half"])[:: 1 if c else -1]
    return (0.4 if mine >= theirs else 0.25), f"space {mine} vs {theirs}"


def m_trade_bad_bishop(b, c):
    return -len(_S(b, c)["mobility"]["bad_bishops"])


def r_trade_bad_bishop(b, c):
    bb = _S(b, c)["mobility"]["bad_bishops"]
    return (0.6 if bb else 0.02), (f"bad bishop on {', '.join(bb)}" if bb else "no bad bishop")


def _opp_strong_minors(b, c):
    posts = set(_O(b, c)["weaknesses"]["outposts"])
    return [s for s in b.pieces(chess.KNIGHT, not c) | b.pieces(chess.BISHOP, not c) if chess.square_name(s) in posts]


def m_kill_strong(b, c):
    return -len(_opp_strong_minors(b, c))


def r_kill_strong(b, c):
    s = _opp_strong_minors(b, c)
    return (0.6 if s else 0.03), (f"enemy piece anchored on {', '.join(chess.square_name(x) for x in s)}" if s else "no dominant enemy minor piece")


def m_secure_king(b, c):
    ks = _S(b, c)["king_safety"]
    return ks.get("pawn_shield", 0) - 0.5 * ks.get("zone_squares_attacked", 0) + (2 if _castled_like(b, c) else 0)


def r_secure_king(b, c):
    ks = _S(b, c)["king_safety"]
    r = 0.1 + (0.4 if not _castled_like(b, c) and _non_pawn_material(b, not c) > 1500 else 0) \
        + 0.08 * ks.get("zone_squares_attacked", 0)
    return min(0.95, r), f"shield {ks.get('pawn_shield')}, attacked king-zone squares {ks.get('zone_squares_attacked')}"


def m_expose_king(b, c):
    ks = _O(b, c)["king_safety"]
    return ks.get("zone_squares_attacked", 0) - ks.get("pawn_shield", 0) + 0.5 * len(ks.get("open_files_near_king", []))


def r_expose_king(b, c):
    ks = _O(b, c)["king_safety"]
    r = 0.15 + 0.07 * ks.get("zone_squares_attacked", 0) + 0.12 * len(ks.get("open_files_near_king", []))
    return min(0.85, r), f"enemy king zone attacked {ks.get('zone_squares_attacked')}, open files near king {ks.get('open_files_near_king')}"


def m_open_file(b, c):
    return len(feats(b.fen())["lines"]["heavy_pieces_on_open_lines"][NAMES[c]])


def r_open_file(b, c):
    f = feats(b.fen())["lines"]
    files = f["open_files"] + f["half_open_files"][NAMES[c]]
    if not files:
        return 0.05, "no open or half-open files"
    return (0.25 if m_open_file(b, c) else 0.55), f"open/half-open files: {', '.join(files)}"


def m_seventh(b, c):
    return sum(1 for s in b.pieces(chess.ROOK, c) | b.pieces(chess.QUEEN, c) if F._rel_rank(s, c) >= 5)


def r_seventh(b, c):
    f = feats(b.fen())["lines"]
    on = f["heavy_pieces_on_open_lines"][NAMES[c]]
    return (0.45 if on else 0.08), (f"heavy pieces already on open lines: {', '.join(on)}" if on else "no file control yet")


def m_concentrate(b, c):
    return len(_S(b, c)["dependencies"]["shared_targets"])


def r_concentrate(b, c):
    weak = _weak_count(_O(b, c))
    return 0.2 + min(0.4, 0.2 * weak), f"enemy pawn weaknesses {weak}"


def m_threats(b, c):
    return len(_O(b, c)["weaknesses"]["en_prise"]) + 0.25 * _O(b, c)["king_safety"].get("zone_squares_attacked", 0)


def r_threats(b, c):
    ahead = _S(b, c)["development"]["count"] < _O(b, c)["development"]["count"]
    return (0.45 if ahead else 0.2), f"development {'lead' if ahead else 'no lead'}"


def m_simplify(b, c):
    return -(_non_pawn_material(b, chess.WHITE) + _non_pawn_material(b, chess.BLACK)) / 300


def r_simplify(b, c):
    bal = feats(b.fen())["material"]["balance"] * (1 if c else -1)
    return (0.75 if bal >= 200 else 0.03), f"material balance {bal / 100:+.1f}"


# --- passed pawns and the king (pawn structure includes passed pawns; the king is a piece in the endgame) ---
def _endgame(b):
    from .strategic_mutations import is_endgame
    return is_endgame(b)


def _passers(b, c) -> list[int]:
    return [chess.parse_square(s) for s in F.pawn_structure(b, c)["passed"]]


def m_push_passer(b, c):
    ps = _passers(b, c)
    return max((F._rel_rank(s, c) for s in ps), default=0) + 0.2 * len(ps)


def r_push_passer(b, c):
    ps = _passers(b, c)
    if not ps:
        return 0.0, "no passed pawn"
    far = max(F._rel_rank(s, c) for s in ps)
    r = 0.45 + (0.3 if _endgame(b) else 0) + 0.05 * max(0, far - 3)
    return min(0.95, r), f"passed pawn{'s' if len(ps) > 1 else ''} on {', '.join(chess.square_name(s) for s in ps)}"


def m_stop_passer(b, c):
    ps = _passers(b, not c)
    if not ps:
        return 0.0
    front = max(ps, key=lambda s: F._rel_rank(s, not c))
    step = 8 if not c == chess.WHITE else -8
    stop = front + step
    blockaded = 0 <= stop < 64 and b.color_at(stop) == c
    return -F._rel_rank(front, not c) + (2 if blockaded else 0)


def r_stop_passer(b, c):
    ps = _passers(b, not c)
    if not ps:
        return 0.0, "the opponent has no passed pawn"
    far = max(F._rel_rank(s, not c) for s in ps)
    r = 0.4 + (0.25 if _endgame(b) else 0) + 0.06 * max(0, far - 3)
    return min(0.95, r), f"opponent's passed pawn{'s' if len(ps) > 1 else ''} on {', '.join(chess.square_name(s) for s in ps)}"


def _king_target(b, c) -> int:
    """Where the king belongs in the endgame: the most advanced passed pawn (either side's), else the centre."""
    ps = _passers(b, c) + _passers(b, not c)
    if ps:
        return max(ps, key=lambda s: F._rel_rank(s, c if s in _passers(b, c) else not c))
    return chess.E4 if c == chess.WHITE else chess.E5


def m_king_activity(b, c):
    k = b.king(c)
    return -chess.square_distance(k, _king_target(b, c)) if k is not None else 0


def r_king_activity(b, c):
    if not _endgame(b):
        return 0.0, "not an endgame"
    d = -m_king_activity(b, c)
    return (0.6 if d >= 3 else 0.4 if d == 2 else 0.2), f"king {d} squares from {chess.square_name(_king_target(b, c))}"


# goals that make no sense in this phase or with this material are not considered at all
_MIDDLEGAME_ONLY = {"expose_king", "secure_king", "complete_development", "open_centre", "occupy_centre", "gain_space"}


def applicable(goal, b: chess.Board, c: bool) -> bool:
    has = lambda col, *types: any(b.pieces(t, col) for t in types)  # noqa: E731
    minors_rooks = (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
    eg = _endgame(b)
    gid = goal.id
    if eg and gid in _MIDDLEGAME_ONLY:
        return False
    if gid == "activate_king":
        return eg
    if gid in ("control_open_file", "penetrate"):
        return has(c, chess.ROOK, chess.QUEEN)
    if gid == "establish_outpost":
        return has(c, chess.KNIGHT, chess.BISHOP)
    if gid == "trade_bad_bishop":
        return has(c, chess.BISHOP)
    if gid == "eliminate_strong_piece":
        return has(c, *minors_rooks) and has(not c, chess.KNIGHT, chess.BISHOP)
    if gid in ("simplify", "activate_piece", "reduce_mobility", "concentrate", "create_threats"):
        return has(c, *minors_rooks)
    if gid == "create_passed_pawn":
        return not _passers(b, c) and bool(b.pieces(chess.PAWN, c))
    if gid == "push_passed_pawn":
        return bool(_passers(b, c))
    if gid == "stop_passed_pawn":
        return bool(_passers(b, not c))
    return True


ONTOLOGY: list[Goal] = [
    Goal("activate_piece", "Piece improvement", "Activate a restricted piece", "restricted pieces (−)",
         "Reroute or free the passive piece", ["a route to a better square exists", "the opponent cannot exploit the time spent"],
         "the activated piece joins the fight for the key squares", 0.5, m_restricted, r_restricted),
    Goal("complete_development", "Piece improvement", "Complete development and secure the king", "undeveloped pieces (−)",
         "Develop the remaining minor pieces and castle", ["no tactical punishment for slow development"],
         "connected rooks and freedom to start operations", 0.6, m_develop, r_develop, need=2),
    Goal("establish_outpost", "Piece improvement", "Establish a piece on an outpost", "minor pieces on outposts",
         "Manoeuvre a knight or bishop to a square enemy pawns can never attack", ["the outpost is supported by a pawn", "the piece has a route"],
         "the anchored piece restricts the opponent and eyes targets", 0.75, m_outpost, r_outpost),
    Goal("reduce_mobility", "Restriction", "Reduce the opponent's mobility", "opponent useful mobility (−)",
         "Take away squares with pawns and pieces", ["our own pieces remain flexible"],
         "the opponent runs out of useful moves", 0.5, m_opp_mobility, r_opp_mobility),
    Goal("prevent_counterplay", "Restriction", "Prevent counterplay", "opponent breaks and threats (−)",
         "Neutralise the opponent's pawn breaks and double attacks", ["we keep our own plan alive"],
         "we can pursue our plan without distraction", 0.5, m_counterplay, r_counterplay, defensive=True),
    Goal("create_weakness", "Pawn structure", "Create a weakness in the opponent's camp", "opponent pawn weaknesses",
         "Use a pawn lever (e.g. a minority attack) to force structural concessions", ["sufficient coordination on that wing", "manageable counterplay elsewhere"],
         "pile up on the weak pawn or the square in front of it", 0.9, m_create_weak, r_create_weak),
    Goal("remove_weakness", "Pawn structure", "Remove our own pawn weakness", "own pawn weaknesses (−)",
         "Exchange or advance the weak pawn, or trade its attackers", ["the liquidation does not cost material"],
         "a healthy structure for the rest of the game", 0.9, m_fix_weak, r_fix_weak, defensive=True),
    Goal("create_passed_pawn", "Pawn structure", "Create a passed pawn", "own passed pawns",
         "Advance the pawn majority", ["the majority is mobile", "our king or pieces can support it"],
         "push the passed pawn and tie the opponent down", 0.9, m_passed, r_passed),
    Goal("push_passed_pawn", "Pawn structure", "Push our passed pawn towards promotion", "how far our passed pawn has got",
         "Advance the passed pawn, escorted by the king or pieces", ["the path in front of the pawn can be cleared or supported"],
         "the pawn promotes or ties the opponent down", 0.9, m_push_passer, r_push_passer),
    Goal("stop_passed_pawn", "Pawn structure", "Stop the opponent's passed pawn", "the opponent's passed pawn held back (−)",
         "Blockade the square in front of it, or bring the king into its square", ["the blockader cannot be driven away"],
         "the passed pawn becomes a weakness instead of a threat", 0.9, m_stop_passer, r_stop_passer, defensive=True),
    Goal("activate_king", "Piece improvement", "Activate our king", "king distance to the passed pawns or the centre (−)",
         "Bring the king towards the passed pawns, or to the centre when there are none", ["the king is not exposed to checks that cost material"],
         "the king supports its pawns and attacks the opponent's", 0.8, m_king_activity, r_king_activity),
    Goal("occupy_centre", "Central control", "Occupy the centre", "central occupation",
         "Place pawns (or pieces) on the central squares", ["the central pawns can be supported"],
         "space and free development behind the centre", 0.7, m_occupy_centre, r_occupy_centre),
    Goal("undermine_centre", "Central control", "Undermine the opponent's centre", "pressure on the enemy pawn centre",
         "Attack the base of the pawn chain with pawn breaks", ["our pieces are ready to use the opened lines"],
         "the centre collapses or becomes a target; restricted pieces are freed", 0.7, m_undermine, r_undermine),
    Goal("open_centre", "Central control", "Open the centre", "open/half-open central files",
         "Exchange central pawns", ["we are better developed or the enemy king is in the centre"],
         "use the open lines against the enemy king or weaknesses", 0.6, m_open_centre, r_open_centre),
    Goal("gain_space", "Space", "Gain space", "squares controlled in the enemy half",
         "Advance pawns supported by pieces", ["the advanced pawns cannot be undermined cheaply"],
         "the opponent's pieces get cramped", 0.6, m_space, r_space),
    Goal("trade_bad_bishop", "Exchanges", "Trade the bad bishop", "own bad bishops (−)",
         "Offer the bad bishop for an active enemy piece", ["the trade is available without concessions"],
         "the remaining pieces outperform the opponent's", 0.8, m_trade_bad_bishop, r_trade_bad_bishop),
    Goal("eliminate_strong_piece", "Exchanges", "Eliminate the opponent's strongest piece", "enemy pieces on outposts (−)",
         "Exchange or dislodge the anchored enemy piece", ["we have a piece that can be traded for it"],
         "the opponent loses their best piece", 0.8, m_kill_strong, r_kill_strong),
    Goal("secure_king", "King safety", "Secure our own king", "king shelter",
         "Castle and keep the pawn shield intact", ["no immediate tactics against the king"],
         "freedom to play on the rest of the board", 0.7, m_secure_king, r_secure_king, defensive=True),
    Goal("expose_king", "King safety", "Expose the opponent's king", "pressure on the enemy king",
         "Bring pieces towards the king and open lines in front of it", ["more attackers than defenders"],
         "a direct attack or decisive material gain", 0.6, m_expose_king, r_expose_king),
    Goal("control_open_file", "Penetration", "Control an open file", "heavy pieces on open lines",
         "Double rooks on the open or half-open file", ["there is an entry square on the file"],
         "penetrate along the file to the 7th rank or an entry square", 0.5, m_open_file, r_open_file),
    Goal("penetrate", "Penetration", "Penetrate into the opponent's camp", "heavy pieces on ranks 6–8",
         "Use the controlled file to reach the 7th rank or an entry square", ["the entry square is not covered"],
         "attack pawns from behind and confine the enemy king", 0.5, m_seventh, r_seventh),
    Goal("concentrate", "Coordination", "Concentrate pieces against a target", "enemy pieces attacked twice",
         "Bring more attackers to the target than it has defenders", ["the target cannot simply be moved"],
         "win the target or force a passive defence", 0.4, m_concentrate, r_concentrate),
    Goal("create_threats", "Initiative", "Seize the initiative with successive threats", "threats created",
         "Make forcing moves that keep the opponent reacting", ["our development lead or activity justifies it"],
         "convert the initiative into a lasting advantage", 0.2, m_threats, r_threats),
    Goal("simplify", "Transformation", "Simplify into a favourable endgame", "remaining pieces (−)",
         "Offer exchanges while ahead", ["the resulting endgame is winning or clearly better"],
         "convert the material or structural advantage", 0.9, m_simplify, r_simplify),
]
BY_ID = {g.id: g for g in ONTOLOGY}
CATEGORIES = sorted({g.category for g in ONTOLOGY} | {"Prophylaxis"})

CONFLICTS = {
    ("occupy_centre", "undermine_centre"): "One side wants to hold the centre; the other wants to dismantle it.",
    ("gain_space", "undermine_centre"): "Space advantage versus the attempt to undermine it.",
    ("gain_space", "reduce_mobility"): "Both sides fight over the same squares.",
    ("secure_king", "expose_king"): "One side races to shelter the king; the other tries to open it up.",
    ("establish_outpost", "eliminate_strong_piece"): "An outpost piece versus the attempt to trade it off.",
    ("create_weakness", "remove_weakness"): "One side creates a target; the other liquidates it.",
    ("create_weakness", "prevent_counterplay"): "A pawn lever versus prophylaxis against it.",
    ("activate_piece", "reduce_mobility"): "Freeing a passive piece versus keeping it restricted.",
    ("create_threats", "prevent_counterplay"): "Initiative versus consolidation.",
    ("create_threats", "complete_development"): "Initiative versus finishing development.",
    ("open_centre", "secure_king"): "Opening lines while the king is still unsafe.",
    ("create_passed_pawn", "prevent_counterplay"): "A passed-pawn majority versus blockade.",
    ("control_open_file", "control_open_file"): "Both sides contest the same file.",
}


# ============================================================================ evaluation helpers
def es_for(board: chess.Board, color: bool) -> float:
    if board.is_checkmate():
        return 0.0 if board.turn == color else 1.0
    if board.is_game_over():
        return 0.5
    evs = move_evals(board, fast=True)
    cp = evs[0]["cp"] if board.turn == color else -evs[0]["cp"]
    return expected_score(cp)


def _opp_reply(b: chess.Board) -> chess.Move | None:
    if b.is_game_over():
        return None
    return chess.Move.from_uci(move_evals(b, fast=True)[0]["uci"])


def pursue(board: chess.Board, color: bool, goal: Goal, max_own: int = 3, beam: int = 2, careless: bool = False) -> dict:
    """Search for a route (our moves + the evaluator's best replies) that achieves the goal.
    careless=True greedily maximises the goal measure, ignoring the engine — used for the 'failed' position."""
    start_m = goal.measure(board, color)
    start_es = es_for(board, color)
    b0, prefix = board.copy(), []
    if b0.turn != color:
        r = _opp_reply(b0)
        if r is None:
            return {"achieved": False, "line": [], "end_fen": board.fen(), "progress": 0, "own_moves": 0,
                    "es_start": start_es, "es_end": start_es, "worst_es": start_es}
        prefix.append(b0.san(r))
        b0.push(r)
    states = [(b0, list(prefix), start_es, 0)]
    best = None
    for step in range(max_own):
        nxt = []
        for b, line, worst, own in states:
            if b.is_game_over():
                continue
            evs = move_evals(b, fast=True)
            pool = evs if careless else evs[:12]
            cur_m = goal.measure(b, color)
            scored = []
            for e in pool:
                m = chess.Move.from_uci(e["uci"])
                b2 = b.copy(stack=False)
                b2.push(m)
                gain = goal.measure(b2, color) - cur_m
                loss = expected_score(evs[0]["cp"]) - expected_score(e["cp"])
                score = gain - (0.05 * loss if careless else 8 * loss)
                scored.append((score, gain, e, m))
            scored.sort(key=lambda t: -t[0])
            for score, gain, e, m in scored[:1 if careless else beam]:
                b2 = b.copy()
                b2.push(m)
                l2 = line + [e["san"]]
                es_after = expected_score(e["cp"])
                w2 = min(worst, es_after)
                prog = goal.measure(b2, color) - start_m
                rec = {"board": b2, "line": l2, "worst": w2, "own": own + 1, "progress": prog, "es": es_after}
                if best is None or (prog, -own) > (best["progress"], -best["own"]) or \
                        (prog >= goal.need and best["progress"] >= goal.need and es_after > best["es"] + 0.02):
                    best = rec
                if prog >= goal.need and not careless:
                    continue  # achieved on this branch
                r = _opp_reply(b2)
                if r is None:
                    continue
                b3 = b2.copy()
                l3 = l2 + [b3.san(r)]
                b3.push(r)
                nxt.append((b3, l3, w2, own + 1))
        if best and best["progress"] >= goal.need and not careless:
            break
        states = nxt[: beam * 2]
        if not states:
            break
    if best is None:
        return {"achieved": False, "line": prefix, "end_fen": b0.fen(), "progress": 0, "own_moves": 0,
                "es_start": start_es, "es_end": start_es, "worst_es": start_es}
    end_es = es_for(best["board"], color)
    return {"achieved": best["progress"] >= goal.need, "line": best["line"], "end_fen": best["board"].fen(),
            "progress": round(best["progress"], 2), "own_moves": best["own"],
            "es_start": round(start_es, 4), "es_end": round(end_es, 4), "worst_es": round(min(best["worst"], end_es), 4),
            "measure_before": round(start_m, 2), "measure_after": round(goal.measure(best["board"], color), 2)}


def urgency(board: chess.Board, color: bool, goal: Goal, rel: float) -> tuple[float, str]:
    """Could the opponent spoil this goal right now (null-move test)?"""
    if goal.defensive:
        return min(1.0, 0.25 + rel * 0.7), "defensive need"
    b = board.copy(stack=False)
    if b.turn == color:
        if b.is_check():
            return 0.9, "in check"
        b.push(chess.Move.null())
    r = _opp_reply(b)
    if r is None:
        return 0.2, ""
    before = goal.measure(b, color)
    b.push(r)
    drop = before - goal.measure(b, color)
    if drop > 0:
        return 0.75, f"the opponent can hinder it at once (e.g. {board.copy(stack=False).san(r) if r in board.legal_moves else r.uci()})"
    return 0.25, "no immediate pressure"


DEFAULT_GOAL_WEIGHTS = {"R": 1.0, "F": 1.0, "B": 0.8, "U": 0.5, "D": 0.4, "C": 0.4, "K": 0.7}


def score_goal(goal: Goal, board: chess.Board, color: bool, rel: float, rel_ev: str, search: bool = True,
               weights: dict | None = None) -> dict:
    w = {**DEFAULT_GOAL_WEIGHTS, **(weights or {})}
    out = {**goal.info(), "side": NAMES[color], "R": round(rel, 3), "relevance_evidence": rel_ev,
           "measure_now": round(goal.measure(board, color), 2), "D": goal.durability}
    U, u_ev = urgency(board, color, goal, rel)
    out["U"], out["urgency_evidence"] = round(U, 3), u_ev
    if search:
        route = pursue(board, color, goal)
        de = route["es_end"] - route["es_start"]
        Fz = (1.0 if route["achieved"] else min(0.6, max(0.0, route["progress"]) / max(goal.need, 1e-9) * 0.6))
        if de < -0.08:
            Fz *= max(0.0, 1 + de * 4)
        B = max(0.0, min(1.0, 0.45 + de * 3 + 0.15 * min(1.0, max(0, route["progress"]))))
        C = min(1.0, route["own_moves"] / 3)
        K = max(0.0, min(1.0, (route["es_start"] - route["worst_es"]) * 4))
        out.update({"F": round(Fz, 3), "B": round(B, 3), "C": round(C, 3), "K": round(K, 3), "route": route})
    else:
        out.update({"F": None, "B": None, "C": None, "K": None})
        Fz, B, C, K = 0.5, 0.5, 0.3, 0.3
    out["G"] = round(w["R"] * rel + w["F"] * Fz + w["B"] * B + w["U"] * U + w["D"] * goal.durability
                     - w["C"] * C - w["K"] * K, 3)
    return out


def hierarchy(g: dict) -> dict:
    """The six levels: goal → plan → conditions → actions → desired position → exploitation."""
    route = g.get("route") or {}
    side_moves = []
    line = route.get("line", [])
    # our moves are every other entry, starting where it is our turn
    start = 0 if not line or route.get("own_moves", 0) * 2 - 1 >= len(line) or True else 1
    actions = line
    conds = [{"text": c, "status": "assumed"} for c in g["conditions"]]
    if route:
        conds.append({"text": "the evaluation holds while the plan is executed",
                      "status": "verified" if route["es_end"] - route["es_start"] > -0.08 else "violated",
                      "evidence": f"expected score {route['es_start']:.2f} → {route['es_end']:.2f}"})
        conds.append({"text": "opposing counterplay is manageable",
                      "status": "verified" if g["K"] < 0.3 else "at risk",
                      "evidence": f"worst expected score along the line {route['worst_es']:.2f}"})
    return {
        "goal": g["name"], "plan": g["plan"], "conditions": conds, "actions": actions,
        "desired_position": {"fen": route.get("end_fen"), "metric": g["metric"],
                             "before": route.get("measure_before"), "after": route.get("measure_after"),
                             "reached": route.get("achieved")},
        "exploitation": g["exploitation"],
    }


def _prophylaxis_goal(opp_goal: dict) -> Goal:
    base = BY_ID[opp_goal["id"]]
    return Goal(f"prevent:{base.id}", "Prophylaxis", f"Prevent the opponent from: {base.name.lower()}",
                f"opponent's progress towards '{base.name}' (−)",
                "Anticipate and stop the opponent's strategic goal", ["stopping it costs less than it gains them"],
                "the opponent is left without a constructive plan", 0.5,
                lambda b, c, _m=base.measure: -_m(b, not c), lambda b, c: (0.0, ""), need=0.5, defensive=True)


def detect_goals(fen: str, sides: list[str] | None = None, top_n: int = 4, search: bool = True,
                 weights: dict | None = None) -> dict:
    board = chess.Board(fen)
    sides = sides or ["white", "black"]
    result = {}
    quick = {}
    for side in ("white", "black"):
        color = side == "white"
        rows = []
        for g in ONTOLOGY:
            if not applicable(g, board, color):
                continue
            rel, ev = g.relevance(board, color)
            rows.append((rel, ev, g))
        rows.sort(key=lambda t: -t[0])
        quick[side] = rows
    for side in sides:
        color = side == "white"
        rows = quick[side]
        # every goal that can appear in the ranking is verified by search (no unverified defaults)
        scored = [score_goal(g, board, color, rel, ev, search=search, weights=weights)
                  for rel, ev, g in rows[: top_n + 2]]
        result[side] = scored
    # prophylaxis: stop the opponent's top goal (P1 'goal conflict' + prophylaxis category)
    for side in sides:
        opp = "black" if side == "white" else "white"
        opp_list = result.get(opp) or [score_goal(g, board, opp == "white", r, e, search=False)
                                       for r, e, g in quick[opp][:2]]
        # the opponent's leading *own* goal (the list may already hold their prophylaxis goal, added for them
        # in an earlier pass of this loop; preventing a prevention is not a goal)
        # (preventing a defensive goal - "stop them stopping our pawn" - is our own goal again, not prophylaxis)
        own = [x for x in opp_list if not str(x["id"]).startswith("prevent:") and not x.get("defensive")]
        if not own:
            continue
        top_opp = max(own, key=lambda x: x["G"])
        pg = _prophylaxis_goal(top_opp)
        u_rel = min(0.7, top_opp["R"] * 0.55 + (0.15 if (top_opp.get("F") or 0) > 0.7 else 0))
        sg = score_goal(pg, board, side == "white", u_rel, f"opponent's leading goal: {top_opp['name']}",
                        search=search, weights=weights)
        result[side].append(sg)
    for side in sides:
        result[side].sort(key=lambda x: -x["G"])
        result[side] = result[side][:top_n + 1]
        for g in result[side]:
            if g.get("route"):
                g["hierarchy"] = hierarchy(g)
    conflicts = []
    if len(sides) == 2:
        for gw in result["white"][:3]:
            for gb in result["black"][:3]:
                a, b = gw["id"].split(":")[-1], gb["id"].split(":")[-1]
                why = CONFLICTS.get((a, b)) or CONFLICTS.get((b, a))
                if gb["id"] == f"prevent:{a}" or gw["id"] == f"prevent:{b}":
                    why = why or "One side's goal is the other's prophylactic target."
                if why:
                    conflicts.append({"white": gw["name"], "black": gb["name"], "explanation": why})
    to_move = "white" if board.turn else "black"
    return {"fen": fen, "to_move": to_move, "goals": result, "conflicts": conflicts,
            "summary": {s: [g["name"] for g in result[s][:3]] for s in sides},
            "weights": {**DEFAULT_GOAL_WEIGHTS, **(weights or {})},
            "evaluator": rt().evaluator.name,
            "note": "Goals are inferred from measurable features and verified lines, not asserted player intentions."}


# ============================================================================ goal composition
def _idealise(fen: str, color: bool, goal: Goal, protect: set[int] | None = None) -> dict:
    """Strip pieces that do not affect the goal metric → simplified demonstration (labelled idealised).
    Pawns (the structural context), kings and pieces used in the route are always kept, and at most
    half of the other pieces are removed so the picture stays recognisable."""
    b = chess.Board(fen)
    target = goal.measure(b, color)
    protect = protect or set()
    budget = max(1, sum(1 for p in b.piece_map().values() if p.piece_type not in (chess.PAWN, chess.KING)) // 2)
    removed = []
    base_issues = set(L.check(b, True)[1])
    changed = True
    while changed and len(removed) < budget:
        changed = False
        for s, p in sorted(b.piece_map().items(), key=lambda t: PIECE_VALUE[t[1].piece_type]):
            if p.piece_type in (chess.KING, chess.PAWN) or s in protect:
                continue
            t = b.copy(stack=False)
            t.remove_piece_at(s)
            t.castling_rights = t.clean_castling_rights()
            if not t.is_valid() or t.is_game_over() or (set(L.check(t, True)[1]) - base_issues):
                continue
            feats.cache_clear() if len(removed) > 60 else None
            if abs(goal.measure(t, color) - target) > 1e-6:
                continue
            b = t
            removed.append(f"{p.symbol()}{chess.square_name(s)}")
            changed = True
            break
    return {"fen": b.fen(), "removed": removed, "classification": "idealised_composition",
            "note": "Idealised model of the goal; not evaluated for soundness and not claimed to be reachable."}


def compose_goal(fen: str, goal_id: str, side: str | None = None) -> dict:
    board = chess.Board(fen)
    color = (side or ("white" if board.turn else "black")) == "white"
    if goal_id.startswith("prevent:"):
        goal = _prophylaxis_goal({"id": goal_id.split(":", 1)[1]})
    else:
        goal = BY_ID[goal_id]
    rel, ev = goal.relevance(board, color)
    g = score_goal(goal, board, color, rel, ev)
    route = g["route"]
    careless = pursue(board, color, goal, max_own=2, careless=True)
    failed = None
    if careless["line"] and careless["es_end"] < route["es_end"] - 0.08:
        failed = {"fen": careless["end_fen"], "line": careless["line"], "classification": "legal_continuation",
                  "expected_score": careless["es_end"],
                  "text": f"Chasing the goal directly ({' '.join(careless['line'])}) drops the expected score "
                          f"to {careless['es_end']:.2f}: the plan fails against accurate replies."}
    desired = None
    if route["line"]:
        desired = {"fen": route["end_fen"], "line": route["line"], "reached": route["achieved"],
                   "classification": "legal_continuation",
                   "text": (f"Reached after {' '.join(route['line'])}: {goal.metric} {route['measure_before']} → {route['measure_after']}."
                            if route["achieved"] else
                            f"Partial progress only ({goal.metric} {route['measure_before']} → {route['measure_after']}); "
                            "no verified route fully achieves the goal within 3 moves.")}
    protect = set()
    if desired:
        rb = board.copy()
        for san in desired["line"]:
            try:
                mv = rb.parse_san(san)
            except ValueError:
                break
            protect.add(mv.to_square)
            rb.push(mv)
    ideal = _idealise(desired["fen"] if desired else fen, color, goal, protect)
    from .compose import validate_position
    ideal["validation"] = validate_position(chess.Board(ideal["fen"]), "artificial_composition", deep=False)
    return {"goal": goal.info(), "side": NAMES[color], "metrics": {k: g[k] for k in ("R", "F", "B", "U", "D", "C", "K", "G")},
            "hierarchy": hierarchy(g),
            "positions": {"current": {"fen": fen, "classification": "given", "text": g["relevance_evidence"]},
                          "desired": desired, "failed": failed, "idealised": ideal},
            "route_viable": bool(route["achieved"] and route["es_end"] - route["es_start"] > -0.08),
            "evaluator": rt().evaluator.name}


# ============================================================================ exercises
def goal_exercise(fen: str, side: str | None = None, rating: int = 1600) -> dict:
    """Goal prediction → plan prediction → move prediction → consequence prediction."""
    board = chess.Board(fen)
    side = side or ("white" if board.turn else "black")
    color = side == "white"
    det = detect_goals(fen, [side, "black" if side == "white" else "white"], top_n=4)
    ranked = det["goals"][side]
    correct = ranked[0]
    used = {correct["category"]}
    distractors = []
    # a 'tempting' goal: relevant but not feasible, then irrelevant goals from other categories
    for g in ranked[1:]:
        if g.get("F") is not None and g["F"] < 0.5 and g["category"] not in used:
            distractors.append({**g, "why_wrong": "relevant, but not achievable against accurate play right now"})
            used.add(g["category"])
            break
    pool = sorted(ONTOLOGY, key=lambda gg: gg.relevance(board, color)[0])
    for gg in pool:
        if len(distractors) >= 3:
            break
        if gg.category in used:
            continue
        used.add(gg.category)
        r, e = gg.relevance(board, color)
        distractors.append({**gg.info(), "R": round(r, 3), "relevance_evidence": e, "why_wrong": f"not what the position asks for ({e})"})
    options = [{"text": correct["name"], "id": correct["id"], "correct": True,
                "feedback": f"Yes. {correct['relevance_evidence']}. Feasibility {correct.get('F')}, G={correct['G']}."}]
    options += [{"text": d["name"], "id": d["id"], "correct": False, "feedback": d["why_wrong"]} for d in distractors]
    import random
    random.Random(hash(fen) & 0xffff).shuffle(options)
    h = correct.get("hierarchy") or {}
    first_move = None
    route_line = (correct.get("route") or {}).get("line", [])
    if route_line:
        first_move = route_line[0] if board.turn == color else (route_line[1] if len(route_line) > 1 else None)
    move_opts = []
    if board.turn == color:
        evs = move_evals(board)
        cands = [e["san"] for e in evs[:4]]
        if first_move and first_move not in cands:
            cands = [first_move] + cands[:3]
        move_opts = [{"san": s, "correct": s == (first_move or evs[0]["san"])} for s in cands]
        random.Random(len(fen)).shuffle(move_opts)
    context = []
    s, o = _S(board, color), _O(board, color)
    if s["mobility"]["bad_bishops"] or s["mobility"]["restricted"]:
        context.append(f"{side.capitalize()} has restricted pieces ({', '.join((s['mobility']['restricted'] + s['mobility']['bad_bishops'])[:3])})")
    adv = _advanced_central_pawns(board, not color)
    if adv:
        context.append(f"faces an advanced pawn centre ({', '.join(chess.square_name(p) for p in adv)})")
    return {"fen": fen, "side": side,
            "stages": [
                {"stage": "goal", "question": f"What should {side.capitalize()} try to achieve?",
                 "context": "; ".join(context) or None, "options": options},
                {"stage": "plan", "question": "How?", "answer": h.get("plan"), "conditions": h.get("conditions")},
                {"stage": "move", "question": "Which move starts the plan?", "options": move_opts},
                {"stage": "consequence", "question": "What will the position look like?",
                 "answer": h.get("desired_position"), "exploitation": h.get("exploitation")},
            ],
            "goals": ranked, "conflicts": det["conflicts"]}


# ============================================================================ tracking through a game
def track_game(pgn_text: str, step: int = 2, max_plies: int = 160) -> dict:
    game = chess.pgn.read_game(io.StringIO(pgn_text))
    if game is None:
        raise ValueError("Could not parse PGN")
    board = game.board()
    samples = []
    ply = 0
    node = game
    comments = []
    while True:
        if ply % step == 0:
            row = {"ply": ply, "move_number": board.fullmove_number, "fen": board.fen()}
            for side in ("white", "black"):
                c = side == "white"
                ranked = sorted(((g.relevance(board, c)[0] + 0.3 * g.durability, g) for g in ONTOLOGY if applicable(g, board, c)),
                                key=lambda t: -t[0])
                top = ranked[0][1]
                row[side] = {"goal": top.id, "name": top.name, "relevance": round(ranked[0][0], 3),
                             "measure": round(top.measure(board, c), 2)}
            samples.append(row)
        if not node.variations or ply >= max_plies:
            break
        node = node.variation(0)
        if node.comment:
            comments.append({"ply": ply, "move_number": board.fullmove_number, "side": "white" if board.turn else "black",
                             "move": board.san(node.move), "comment": node.comment})
        board.push(node.move)
        ply += 1
    timeline = {}
    for side in ("white", "black"):
        c = side == "white"
        segs = []
        for row in samples:
            g = row[side]
            if segs and segs[-1]["goal"] == g["goal"]:
                segs[-1]["to_ply"] = row["ply"]
                segs[-1]["to_move"] = row["move_number"]
                segs[-1]["end_fen"] = row["fen"]
                continue
            if segs:
                prev = segs[-1]
                goal = BY_ID[prev["goal"]]
                end_b = chess.Board(row["fen"])
                start_b = chess.Board(prev["start_fen"])
                delta = goal.measure(end_b, c) - goal.measure(start_b, c)
                rel_now = goal.relevance(end_b, c)[0]
                if delta >= goal.need:
                    prev["status"] = "achieved"
                elif delta < 0:
                    prev["status"] = "prevented"
                elif rel_now < 0.15:
                    prev["status"] = "no longer relevant"
                else:
                    prev["status"] = "replaced"
            segs.append({"goal": g["goal"], "name": g["name"], "from_ply": row["ply"], "to_ply": row["ply"],
                         "from_move": row["move_number"], "to_move": row["move_number"],
                         "start_fen": row["fen"], "end_fen": row["fen"], "status": "established"})
        if segs:
            segs[-1]["status"] = segs[-1]["status"] if segs[-1]["status"] != "established" else "pursued (game ended)"
        for s in segs:
            s["annotations"] = [cm for cm in comments if s["from_ply"] <= cm["ply"] <= s["to_ply"] + step and cm["side"] == side]
            s["basis"] = "annotated" if s["annotations"] else "inferred"
        timeline[side] = segs
    return {"headers": dict(game.headers), "plies": ply, "timeline": timeline, "samples": samples,
            "note": "Objectives are inferred from position features unless an original annotation supports them."}
