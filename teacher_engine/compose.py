"""Engine C — Chess Composition Engine (constrained beam search over position mutations)."""
from __future__ import annotations

import hashlib
import random

import chess

from . import features as F
from . import legality as L
from . import strategic_mutations as SM
from . import elements as E
from .differences import tagged_difference
from .core import (analyse, concept_from_objective, move_evals, move_matches_concept,
                   position_has_concept, rt, win_prob_gap)
from .evaluator import expected_score

# Seed library used when an objective arrives without a FEN (objective-based input mode).
SEEDS = {
    "central_pawn_advance": [
        "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 w - - 5 8",   # Colle: when to play e4?
        "r2q1rk1/pp1nbppp/2p1pn2/3p4/2PP4/2N1PN2/PP2BPPP/R2Q1RK1 w - - 0 9",
    ],
    "pawn_break": [
        "r1bqkbnr/pp3ppp/2n1p3/2ppP3/3P4/2P2N2/PP3PPP/RNBQKB1R b KQkq - 2 5",   # French Advance: ...Qb6 / ...f6 / ...cxd4
        "r1bqkb1r/pp1n1ppp/2n1p3/3pP3/3P4/3B4/PP1NNPPP/R1BQK2R b KQkq - 0 8",   # French Tarrasch: ...f6 timing
    ],
    "development": ["rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2",
                    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"],
    "centralisation": ["r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 w - - 0 11"],
    "open_file": ["r4rk1/pp2qppp/2n1pn2/8/3P4/P1N2N2/1P2QPPP/R4RK1 w - - 0 15"],
    "outpost": ["r1bq1rk1/pp2bppp/3p1n2/2p1p3/2P1P3/2NP1N2/PP3PPP/R1BQ1RK1 w - - 0 10"],
    "king_safety": ["r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7"],
    "passed_pawn": ["8/5k2/8/3K4/3P4/8/8/8 w - - 0 1", "8/8/4k3/8/2KP4/8/8/8 w - - 0 1",
                    "8/8/8/4k3/8/4K3/4P3/8 w - - 0 1"],
    "prophylaxis": ["r2q1rk1/1b2bppp/p2p1n2/1pn1p3/4P3/1BN1BN1P/PPP1QPP1/R4RK1 w - - 0 13"],
    "restriction": ["r1bq1rk1/pp1nbppp/2p1p3/3pP3/3P1P2/2NB4/PPP3PP/R1BQ1RNK w - - 0 11"],
}

DEFAULT_WEIGHTS = {"clarity": 1.0, "human": 0.8, "strategic": 1.0, "realism": 0.6, "noise": 1.0, "deviation": 0.4}
STYLE_WEIGHTS = {
    "sketch": {"clarity": 1.6, "human": 0.4, "strategic": 1.0, "realism": 0.2, "noise": 1.4, "deviation": 0.1},
    "practical": {"clarity": 0.8, "human": 1.4, "strategic": 1.0, "realism": 1.4, "noise": 0.8, "deviation": 0.8},
}


# ----------------------------------------------------------------------------- validation
def material_consistent(board: chess.Board) -> tuple[bool, list[str]]:
    """Legality and reachability (see legality.py): promotions, bishop colours, pawn captures, caged bishops."""
    return L.check(board)


def validate_position(board: chess.Board, source_type: str = "artificial_composition", deep: bool = True) -> dict:
    status = board.status()
    checks = {
        "board_valid": board.is_valid(),
        "status_flags": [name for name in ("STATUS_NO_WHITE_KING", "STATUS_NO_BLACK_KING", "STATUS_TOO_MANY_KINGS",
                                           "STATUS_PAWNS_ON_BACKRANK", "STATUS_OPPOSITE_CHECK", "STATUS_TOO_MANY_CHECKERS",
                                           "STATUS_IMPOSSIBLE_CHECK", "STATUS_TOO_MANY_WHITE_PAWNS", "STATUS_TOO_MANY_BLACK_PAWNS")
                         if status & getattr(chess, name)],
        "legal_moves": board.legal_moves.count(),
    }
    ok_mat, mat_issues = material_consistent(board)
    checks["material_consistent"] = ok_mat
    checks["material_issues"] = mat_issues
    checks["game_over"] = board.is_game_over()
    if deep and checks["board_valid"] and not checks["game_over"]:
        evs = move_evals(board)
        checks["evaluation_source"] = rt().evaluator.name
        checks["evaluation_is_strong"] = rt().evaluator.is_strong
        checks["best_move"] = evs[0]["san"]
        checks["eval_stm"] = evs[0]["display"]
        checks["unique_solution_gap"] = round(win_prob_gap(evs), 4)
        checks["forced_mate_or_decisive_tactic"] = abs(evs[0]["cp"]) > 600
        tb = rt().tablebase.probe(board)
        if tb:
            checks["tablebase"] = tb
    passed = checks["board_valid"] and ok_mat and not checks["game_over"]
    if source_type == "historical_game":  # a played game is reachable by definition
        passed = checks["board_valid"] and not checks["game_over"]
    return {"valid": passed, "classification": source_type,
            "reachability_note": None if source_type == "historical_game" else
            "Board validity does not prove this position is reachable from the initial position.",
            "checks": checks}


def epd_hash(board: chess.Board) -> str:
    return hashlib.sha1(board.epd().encode()).hexdigest()[:16]


# ----------------------------------------------------------------------------- mutations
def _empty_squares(board):
    return [s for s in chess.SQUARES if not board.piece_at(s)]


def generate_mutations(board: chess.Board, constraints: dict, rng: random.Random, limit: int = 160):
    """Yield (new_board, description, n_changes). Operations from §6.2."""
    preserve_material = constraints.get("preserve_material", True)
    out = []
    pieces = [(s, p) for s, p in board.piece_map().items()]
    empties = _empty_squares(board)
    # piece / pawn relocation (local moves are more 'minimal')
    for s, p in pieces:
        if p.piece_type == chess.KING and not constraints.get("allow_king_moves", False):
            continue
        near = [e for e in empties if chess.square_distance(s, e) <= (1 if p.piece_type == chess.PAWN else 3)]
        if p.piece_type == chess.BISHOP:  # a bishop never changes square colour
            near = [e for e in near if L._light(e) == L._light(s)]
        for e in rng.sample(near, min(len(near), 4)):
            if p.piece_type == chess.PAWN and chess.square_rank(e) in (0, 7):
                continue
            b = board.copy(stack=False)
            b.remove_piece_at(s)
            b.set_piece_at(e, p)
            b.castling_rights = b.clean_castling_rights()
            b.ep_square = None
            kind = "pawn relocation" if p.piece_type == chess.PAWN else "piece relocation"
            out.append((b, f"{kind}: {p.symbol()}{chess.square_name(s)}→{chess.square_name(e)}", 1))
    # piece removal
    if not preserve_material:
        for s, p in pieces:
            if p.piece_type == chess.KING:
                continue
            b = board.copy(stack=False)
            b.remove_piece_at(s)
            b.castling_rights = b.clean_castling_rights()
            out.append((b, f"piece removal: {p.symbol()}{chess.square_name(s)}", 1))
        # piece addition (pawns only — the most 'meaningful relationship' change)
        for e in rng.sample(empties, min(12, len(empties))):
            if chess.square_rank(e) in (0, 7):
                continue
            for color in (chess.WHITE, chess.BLACK):
                b = board.copy(stack=False)
                b.set_piece_at(e, chess.Piece(chess.PAWN, color))
                out.append((b, f"piece addition: {'P' if color else 'p'}{chess.square_name(e)}", 1))
    # tempo reversal
    b = board.copy(stack=False)
    b.turn = not b.turn
    b.ep_square = None
    out.append((b, "tempo reversal: side to move changed", 1))
    rng.shuffle(out)
    seen, res = set(), []
    allow_promo = constraints.get("allow_promotions", False) or any(L.promoted_count(board, c) for c in chess.COLORS)
    seed_issues = set(L.check(board, allow_promo)[1])  # never reject a mutation for the seed's own problems
    for b, d, n in out:
        if set(L.check(b, allow_promo)[1]) - seed_issues:
            continue
        k = b.epd()
        if k in seen:
            continue
        seen.add(k)
        res.append((b, d, n))
        if len(res) >= limit:
            break
    return res


# ----------------------------------------------------------------------------- scoring
def realism(board: chess.Board) -> float:
    """Heuristic 0..1: penalise implausible structures in a composed position."""
    score = 1.0
    for color in (chess.WHITE, chess.BLACK):
        ps = F.pawn_structure(board, color)
        score -= 0.08 * len(ps["doubled"]) + 0.05 * max(0, ps["islands"] - 3)
        k = board.king(color)
        if k is not None and F._rel_rank(k, color) >= 4 and len(board.piece_map()) > 12:
            score -= 0.3
    ok, _ = material_consistent(board)
    if not ok:
        score -= 0.5
    return max(0.0, score)


def noise(evs: list[dict], concept_move_ok: bool) -> float:
    """Unrelated tactical noise: decisive scores and capture-driven best moves that are not the concept."""
    if not evs:
        return 1.0
    n = 0.0
    if abs(evs[0]["cp"]) > 500:
        n += 0.6
    if "x" in evs[0]["san"] and not concept_move_ok:
        n += 0.3
    if "+" in evs[0]["san"] and not concept_move_ok:
        n += 0.2
    return min(1.0, n)


def _hanging_count(board: chess.Board) -> int:
    return sum(len(F.weaknesses(board, c)["en_prise"]) for c in (chess.WHITE, chess.BLACK))


def score_candidate(cand: dict, weights: dict) -> float:
    return round(weights["clarity"] * cand["C"] + weights["human"] * cand["H"] + weights["strategic"] * cand["S"]
                 + weights["realism"] * cand["R"] - weights["noise"] * cand["N"] - weights["deviation"] * cand["D"], 4)


def _concept_move_quality(board, evs, concept):
    """Best concept-matching move and its loss vs the best move."""
    best_cp = evs[0]["cp"]
    for e in evs:
        m = chess.Move.from_uci(e["uci"])
        if move_matches_concept(board, m, concept):
            return e, expected_score(best_cp) - expected_score(e["cp"])
    return None, None


def compose(objective: str | None = None, seed_fen: str | None = None, rating: int = 1600,
            mode: str = "minimal_contrast", constraints: dict | None = None, count: int = 5,
            style: str | None = None, weights: dict | None = None, seed: int = 7, concept: str | None = None) -> dict:
    constraints = constraints or {}
    target = constraints.get("target_element") or None   # king_safety | material | pawn_structure | space | activity
    if target and target not in E.ELEMENTS:
        raise ValueError(f"target_element must be one of {E.ELEMENTS}")
    concept = concept or concept_from_objective(objective)
    rng = random.Random(seed)
    w = {**DEFAULT_WEIGHTS, **STYLE_WEIGHTS.get(style or "", {}), **(weights or {})}
    seeds = [seed_fen] if seed_fen else SEEDS.get(concept, SEEDS["pawn_break"])
    log = []
    results = []
    for sf in seeds:
        base = chess.Board(sf)
        if not base.is_valid():
            log.append(f"seed rejected (invalid): {sf}")
            continue
        seed_issues = L.check(base, any(L.promoted_count(base, c) for c in chess.COLORS))[1]
        if seed_issues:
            log.append("seed is not reachable as given (" + "; ".join(seed_issues) +
                       "); mutations are only rejected for new problems")
        base_evs = move_evals(base)
        seed_has_concept = position_has_concept(base, concept) if concept else False
        if concept and not seed_has_concept:
            log.append(f"  seed does not contain the concept '{concept}': not requiring it in mutations")
        tb = rt().tablebase
        base_tb = tb.probe(base)
        if base_tb:
            log.append(f"  endgame within tablebase range: seed is a {base_tb['outcome']} for the side to move "
                       "(contrasts are judged by perfect play)")
        base_cm, base_cm_loss = _concept_move_quality(base, base_evs, concept)
        log.append(f"seed {sf}: best {base_evs[0]['san']} {base_evs[0]['display']}; concept move "
                   f"{base_cm['san'] if base_cm else '—'} (loss {base_cm_loss if base_cm_loss is not None else '—'})")
        if mode == "concept_isolation":
            simp = simplify(sf, concept=concept, max_removals=constraints.get("max_removals", 8))
            if simp["final_fen"] != sf:
                results.append({"fen": simp["final_fen"], "pair_fen": sf, "mutation": "simplification of seed",
                                "mode": mode, "classification": "artificial_composition",
                                "C": 0.8, "H": 0.5, "S": 0.6, "R": realism(chess.Board(simp["final_fen"])), "N": 0.1, "D": 0.2,
                                "removed": simp["removed"]})
            continue
        if constraints.get("mutation_style", "strategic") == "strategic":
            cats = SM.ELEMENT_CATEGORIES.get(target, ("tension", "pawn", "placement", "exchange"))
            muts = SM.generate(base, rng, limit=constraints.get("search_width", 60),
                               allow_promotions=constraints.get("allow_promotions", False), categories=cats)
        else:   # legacy: local relocations
            muts = [(b, d, n, d.split(":")[0]) for b, d, n in
                    generate_mutations(base, constraints, rng, limit=constraints.get("search_width", 60))]
        max_reloc = constraints.get("max_piece_relocations", 2)
        # stage 1: cheap screen (fast evals)
        screened = []
        avoid_tactics = constraints.get("avoid_unrelated_tactical_solutions", True)
        base_hanging = _hanging_count(base)
        rejected_tactics = 0
        off_target = 0
        for b, desc, nchg, cat in muts:
            if nchg > max_reloc or b.is_game_over():
                continue
            target_gain = 0.0
            if target:   # the requested element must be the one that changes (cheap: features only)
                ed = E.diff(base, b)
                row = next(r for r in ed["rows"] if r["element"] == target)
                top = max(r["change"] for r in ed["rows"])
                if not row["changed"] or row["change"] < 0.6 * top:   # the target must be the dominant change
                    off_target += 1
                    continue
                target_gain = row["change"] + (0.5 if ed["primary"] == target else 0)
            if avoid_tactics and cat != "tension" and _hanging_count(b) > base_hanging:
                rejected_tactics += 1   # the mutation simply put something en prise: unrelated tactic
                continue
            evs = move_evals(b, fast=True)
            if not evs:
                continue
            b_tb = tb.probe(b) if base_tb else None
            if avoid_tactics and abs(evs[0]["cp"]) > 700 and not b_tb:   # a tablebase win is not "unrelated tactics"
                rejected_tactics += 1
                continue
            if concept and seed_has_concept and not position_has_concept(b, concept) and mode != "temptation":
                continue
            _, fast_loss = _concept_move_quality(b, evs, concept)
            priority = abs((fast_loss or 0) - (base_cm_loss or 0)) if mode in ("minimal_contrast", "exception") else rng.random()
            if b_tb and _tb_white(b_tb, b) != _tb_white(base_tb, base):
                priority += 1.0   # the result itself changes: the clearest endgame contrast
            screened.append((priority + 0.05 * target_gain, b, desc, nchg, evs, cat))
        screened.sort(key=lambda t: -t[0])
        # the beam takes the best of each kind of strategic change first, then the rest by priority
        beam_n = constraints.get("beam", 12)
        picked, per_cat = [], {}
        for t in screened:
            if per_cat.get(t[5], 0) < 2:
                per_cat[t[5]] = per_cat.get(t[5], 0) + 1
                picked.append(t)
        picked += [t for t in screened if t not in picked]
        screened = [t[1:] for t in picked[:beam_n]]
        log.append(f"  {len(muts)} mutations → {len(screened)} after validity/concept/tactic screen "
                   f"({rejected_tactics} rejected as unrelated tactics"
                   + (f", {off_target} did not change {E.TITLE[target].lower()}" if target else "") + ")")
        # stage 2: full evaluation + mode-specific contrast scoring
        for b, desc, nchg, _, cat in screened:
            evs = move_evals(b)
            cm, cm_loss = _concept_move_quality(b, evs, concept)
            cm_ok = cm is not None and cm["uci"] == evs[0]["uci"]
            cand = {"fen": b.fen(), "pair_fen": sf, "mutation": desc, "mode": mode, "category": cat,
                    "strategic_difference": [t for _, t in tagged_difference(base, b)][:8],
                    "elements": E.diff(base, b, tagged_difference(base, b)),
                    "classification": "artificial_composition",
                    "best_move": evs[0]["san"], "eval": evs[0]["display"],
                    "concept_move": cm["san"] if cm else None,
                    "concept_move_loss": round(cm_loss, 4) if cm_loss is not None else None,
                    "seed_best_move": base_evs[0]["san"], "seed_concept_move_loss":
                        round(base_cm_loss, 4) if base_cm_loss is not None else None}
            C = min(1.0, win_prob_gap(evs) * 4)
            R = realism(b)
            N = noise(evs, cm_ok)
            D = nchg / max(1, max_reloc)
            S = 0.0
            c_tb = tb.probe(b) if base_tb else None
            tb_flip = bool(c_tb) and _tb_white(c_tb, b) != _tb_white(base_tb, base)
            if c_tb:
                cand["tablebase"] = {"seed": _tb_white(base_tb, base), "composed": _tb_white(c_tb, b)}
            if tb_flip and mode in ("minimal_contrast", "exception", "difficulty_progression", "plan_preparation"):
                S = 1.0
                cand["contrast"] = (f"perfect play: seed is {_tb_white(base_tb, base)}, "
                                    f"this position is {_tb_white(c_tb, b)}")
            elif mode == "minimal_contrast":
                # the decision must flip: concept good in one, bad in the other
                if cm_loss is None or base_cm_loss is None:
                    continue
                S = min(1.0, abs(cm_loss - base_cm_loss) * 4)
                if S < 0.12:
                    continue
                cand["contrast"] = ("concept move works in the seed but fails here"
                                    if cm_loss > base_cm_loss else "concept move fails in the seed but works here")
            elif mode == "exception":
                if cm_loss is None or cm_loss < 0.08:
                    continue
                S = min(1.0, cm_loss * 3)
                cand["contrast"] = "the natural application of the principle fails here"
            elif mode == "temptation":
                a = analyse(b, rating, fast=False)
                S = min(1.0, a["human"]["metrics"].get("temptation_score", 0) * 1.5)
                if S < 0.2:
                    continue
                cand["human_top"] = a["candidates"][0]["san"]
                cand["contrast"] = f"most humans play {a['candidates'][0]['san']}, best is {evs[0]['san']}"
            else:  # plan_preparation / difficulty / transfer default to concept-is-best
                S = 1.0 if cm_ok else 0.2
            H = 0.5
            if constraints.get("include_human", True) and mode != "temptation":
                a = analyse(b, rating, fast=True, top=5)
                H = min(1.0, 0.3 + a["human"]["metrics"].get("expected_regret", 0) * 4)
                cand["human_regret"] = a["human"]["metrics"].get("expected_regret")
                cand["discovery_difficulty"] = a["human"]["metrics"].get("discovery_difficulty")
            cand.update({"C": round(C, 3), "H": round(H, 3), "S": round(S, 3), "R": round(R, 3), "N": round(N, 3), "D": round(D, 3)})
            results.append(cand)
    for c in results:
        c["fitness"] = score_candidate(c, w)
        # a contrast is only teachable if a strategic fact changed; reward naming one
        if "strategic_difference" in c:
            c["fitness"] = round(c["fitness"] + 0.1 * min(3, len(c["strategic_difference"]))
                                 - (0.3 if not c["strategic_difference"] else 0)
                                 + (0.3 if target and c.get("elements", {}).get("primary") == target else 0), 4)
        c["hash"] = epd_hash(chess.Board(c["fen"]))
    results.sort(key=lambda c: -c["fitness"])
    chosen = _diverse(results, count)
    if mode == "difficulty_progression":
        chosen.sort(key=lambda c: c.get("discovery_difficulty") or 0)
    for c in chosen:
        c["validation"] = validate_position(chess.Board(c["fen"]), "artificial_composition", deep=False)
    return {"objective": objective, "concept": concept, "mode": mode, "weights": w,
            "evaluator": rt().evaluator.name, "human_model": rt().predictor.name,
            "positions": chosen, "search_log": log, "target_element": target,
            "abstained": not chosen,
            "abstain_reason": None if chosen else _abstain_reason(log) + "No mutation produced a verified contrast for this objective. "
                                                  "Try another seed, relax constraints, or a different mode."}


def _abstain_reason(log: list[str]) -> str:
    """Say what actually blocked the search, from the last screen line of the log."""
    screens = [l for l in log if "mutations →" in l]
    if not screens:
        return ""
    last = screens[-1].strip()
    if last.startswith("0 mutations"):
        return "No legal strategic change could be made to this seed. "
    return f"Search: {last}. "


def _tb_white(tb: dict, board: chess.Board) -> str:
    """Tablebase outcome stated from White's side: 'a win for White', 'a draw', 'a win for Black'."""
    w = tb["wdl"] if board.turn == chess.WHITE else -tb["wdl"]
    # cursed wins / blessed losses (±1) are draws under the 50-move rule
    return "a win for White" if w == 2 else ("a win for Black" if w == -2 else "a draw")


def _diverse(cands, k):
    out, used = [], set()
    for c in cands:
        key = (c.get("category") or c.get("mutation", "").split(":")[0], c.get("best_move"))
        if key in used and len(cands) > k:
            continue
        used.add(key)
        out.append(c)
        if len(out) >= k:
            break
    return out


def simplify(fen: str, concept: str | None = None, max_removals: int = 8) -> dict:
    """Concept isolation: greedily remove pieces while the best move and its evaluation band survive."""
    board = chess.Board(fen)
    base = move_evals(board)
    target_best = base[0]["uci"]
    base_es = expected_score(base[0]["cp"])
    removed, steps = [], []
    for _ in range(max_removals):
        best_try = None
        # try pieces farthest from the action first
        mv = chess.Move.from_uci(target_best)
        cands = sorted([s for s, p in board.piece_map().items() if p.piece_type != chess.KING
                        and s not in (mv.from_square, mv.to_square)],
                       key=lambda s: -chess.square_distance(s, mv.to_square))
        for s in cands[:10]:
            b = board.copy(stack=False)
            p = b.remove_piece_at(s)
            b.castling_rights = b.clean_castling_rights()
            if not L.check(b, allow_promotions=True)[0] or b.is_game_over():
                continue
            evs = move_evals(b, fast=True)
            if not evs or evs[0]["uci"] != target_best:
                continue
            if abs(expected_score(evs[0]["cp"]) - base_es) > 0.12:
                continue
            if concept and not move_matches_concept(b, mv, concept) and move_matches_concept(board, mv, concept):
                continue
            best_try = (b, p, s)
            break
        if not best_try:
            break
        board, p, s = best_try
        removed.append(f"{p.symbol()}{chess.square_name(s)}")
        steps.append({"fen": board.fen(), "removed": removed[-1]})
    final_evs = move_evals(board)
    preserved = final_evs[0]["uci"] == target_best
    return {"original_fen": fen, "final_fen": board.fen(), "removed": removed, "steps": steps,
            "best_move_preserved": preserved, "original_best": base[0]["san"], "final_best": final_evs[0]["san"],
            "original_eval": base[0]["display"], "final_eval": final_evs[0]["display"],
            "classification": "artificial_composition", "evaluator": rt().evaluator.name}
