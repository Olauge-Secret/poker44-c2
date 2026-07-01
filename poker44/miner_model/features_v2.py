"""Feature pack v2 — courage + consistency bot signatures.

Designed from the domain logic of how bots betray themselves AND from our live
failure (v1 overfit benchmark artifacts whose direction rotates across releases).

Two ideas drive every feature here:
  1. COURAGE / honesty of aggression — bots "play only strong cards": tight, few
     abandoned bluffs, aggression that escalates honestly. Humans float, bluff,
     give up, and vary their lines.
  2. CONSISTENCY / rigidity — a bot is a statistical copy of itself across hands
     (low cross-hand variance, low self-divergence, quantized sizing, deterministic
     lines). Humans wobble. This is the signal that SURVIVES the validator's
     action-subsampling + bet-size coarsening, and its *direction is stable*
     (bot=more consistent) unlike v1's rotating first-order features.

The subject is the HERO (metadata.hero_seat); we isolate the hero's own actions
within each hand and characterise the distribution of the hero's behaviour across
the 30-40 hands of the group. Uses only miner-visible fields.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Dict, List, Sequence

_ACTIONS = ("fold", "check", "call", "bet", "raise")
_AGGR = {"bet", "raise"}
_PASV = {"check", "call"}
_STREETS = ("preflop", "flop", "turn", "river")
_STREET_IDX = {s: i for i, s in enumerate(_STREETS)}
_POT_TIERS = (0.0, 2.0, 6.0, 15.0, 40.0, 1e9)   # pot_before in bb, coarse tiers
_BET_FRAC_BINS = (0.0, 0.33, 0.5, 0.66, 0.8, 1.0, 1.3, 2.0, 1e9)


def _f(v: Any, d: float = 0.0) -> float:
    try:
        return d if v is None else float(v)
    except (TypeError, ValueError):
        return d


def _safe(a: float, b: float) -> float:
    return a / b if b else 0.0


def _entropy(counts: Sequence[float]) -> float:
    t = float(sum(counts))
    if t <= 0:
        return 0.0
    h = 0.0
    for c in counts:
        if c > 0:
            p = c / t
            h -= p * math.log(p + 1e-12)
    return h / math.log(len(counts)) if len(counts) > 1 else 0.0


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _std(xs: Sequence[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def _bucket(v: float, edges: Sequence[float]) -> int:
    for i in range(len(edges) - 1):
        if v < edges[i + 1]:
            return i
    return len(edges) - 2


def _js_divergence(p: List[float], q: List[float]) -> float:
    """Jensen-Shannon divergence between two action distributions (0..1)."""
    sp, sq = sum(p), sum(q)
    if sp <= 0 or sq <= 0:
        return 0.0
    p = [x / sp for x in p]
    q = [x / sq for x in q]
    m = [(a + b) / 2 for a, b in zip(p, q)]

    def _kl(a, b):
        s = 0.0
        for x, y in zip(a, b):
            if x > 0 and y > 0:
                s += x * math.log(x / y)
        return s

    return max(0.0, min(1.0, 0.5 * _kl(p, m) + 0.5 * _kl(q, m)) / math.log(2))


def _hero_hand(hand: dict) -> Dict[str, Any]:
    """Per-hand summary of the HERO's behaviour."""
    md = hand.get("metadata") or {}
    actions = hand.get("actions") or []
    hero_seat = md.get("hero_seat")

    hero = [a for a in actions if isinstance(a, dict) and a.get("actor_seat") == hero_seat]
    counts = Counter()
    seq: List[str] = []
    bet_fracs: List[float] = []
    bet_bb: List[float] = []
    call_po: List[float] = []     # pot odds when hero CALLS  (amount / pot_after)
    fold_po: List[float] = []     # pot odds when hero FOLDS facing a bet (call_to / (pot+call_to))
    streets_seen = set()
    # track aggression then abandonment (bluff give-up)
    aggressed_on: set = set()
    gave_up = 0
    last_aggr_street = -1

    for a in hero:
        at = str(a.get("action_type", "") or "")
        if at in _ACTIONS:
            counts[at] += 1
            seq.append(at)
        street = str(a.get("street", "") or "").lower()
        si = _STREET_IDX.get(street, 0)
        streets_seen.add(si)
        amt = _f(a.get("normalized_amount_bb"))
        pot = _f(a.get("pot_before"))
        pot_after = _f(a.get("pot_after"))
        call_to = _f(a.get("call_to"))
        if at in _AGGR and amt > 0:
            bet_bb.append(amt)
            if pot > 0:
                bet_fracs.append(amt / pot)
            last_aggr_street = max(last_aggr_street, si)
            aggressed_on.add(si)
        # pot-odds rationality (dickreuter-style bots decide by equity-vs-pot-odds threshold)
        if at == "call" and amt > 0 and pot_after > 0:
            call_po.append(amt / pot_after)
        elif at == "fold" and call_to > 0 and (pot + call_to) > 0:
            fold_po.append(call_to / (pot + call_to))
        # gave up: a check/fold on a street strictly after an aggression street
        if at in ("check", "fold") and last_aggr_street >= 0 and si > last_aggr_street:
            gave_up = 1

    n = max(1, sum(counts.values()))
    dist = [counts[a] for a in _ACTIONS]          # action distribution vector
    aggr = counts["bet"] + counts["raise"]
    pasv = counts["check"] + counts["call"]

    # preflop intent
    pf = [a for a in hero if str(a.get("action_type", "")).lower() in _ACTIONS
          and str(a.get("street", "") or "").lower() == "preflop"]
    pf_types = {str(a.get("action_type", "")).lower() for a in pf}
    vpip = 1.0 if (pf_types & {"call", "bet", "raise"}) else 0.0
    pfr = 1.0 if (pf_types & {"bet", "raise"}) else 0.0
    pf_fold = 1.0 if "fold" in pf_types and not (pf_types & {"call", "bet", "raise"}) else 0.0

    return {
        "dist": dist,
        "n": n,
        "aggr_rate": _safe(aggr, n),
        "passive_rate": _safe(pasv, n),
        "aggr_factor": _safe(aggr, max(1, counts["call"])),
        "fold_rate": _safe(counts["fold"], n),
        "vpip": vpip, "pfr": pfr, "pf_fold": pf_fold,
        "gave_up": float(gave_up),
        "n_streets": float(len(streets_seen)),
        "reached_river": 1.0 if _STREET_IDX["river"] in streets_seen else 0.0,
        "bet_fracs": bet_fracs,
        "bet_bb": bet_bb,
        "call_po": call_po,
        "fold_po": fold_po,
        "seq_str": ">".join(seq[:8]),
        "act_entropy": _entropy(dist),
    }


def group_feature_vector_v2(hands: List[dict]) -> List[float]:
    if not hands:
        return [0.0] * len(feature_names_v2())
    H = [_hero_hand(h if isinstance(h, dict) else {}) for h in hands]
    n_hands = len(H)

    def col(k):
        return [h[k] for h in H]

    feats: Dict[str, float] = {}

    # ---- COURAGE (level): tightness + honesty of aggression ----
    feats["vpip_rate"] = _mean(col("vpip"))
    feats["pfr_rate"] = _mean(col("pfr"))
    feats["pf_fold_rate"] = _mean(col("pf_fold"))
    feats["aggr_rate_mean"] = _mean(col("aggr_rate"))
    feats["passive_rate_mean"] = _mean(col("passive_rate"))
    feats["aggr_factor_mean"] = _mean(col("aggr_factor"))
    feats["fold_rate_mean"] = _mean(col("fold_rate"))
    feats["give_up_rate"] = _mean(col("gave_up"))          # bluff abandonment (human-ish)
    feats["reached_river_rate"] = _mean(col("reached_river"))
    feats["n_streets_mean"] = _mean(col("n_streets"))
    feats["hero_actions_mean"] = _mean(col("n"))
    # pfr/vpip gap — bots often raise-or-fold (high pfr/vpip); loose-passive humans differ
    feats["pfr_to_vpip"] = _safe(feats["pfr_rate"], feats["vpip_rate"])

    # ---- CONSISTENCY (cross-hand dispersion; direction-stable: bot=low) ----
    feats["vpip_std"] = _std(col("vpip"))
    feats["pfr_std"] = _std(col("pfr"))
    feats["aggr_rate_std"] = _std(col("aggr_rate"))
    feats["fold_rate_std"] = _std(col("fold_rate"))
    feats["act_entropy_std"] = _std(col("act_entropy"))
    feats["n_streets_std"] = _std(col("n_streets"))

    # mean pairwise JS divergence of per-hand action distributions (self-similarity)
    dists = col("dist")
    if n_hands >= 2:
        import random as _r  # not used for sampling; deterministic full or capped
        pairs = []
        # cap pair count for big groups
        idx = list(range(n_hands))
        step = max(1, n_hands * (n_hands - 1) // 2 // 400)
        c = 0
        for i in range(n_hands):
            for j in range(i + 1, n_hands):
                c += 1
                if c % step != 0:
                    continue
                pairs.append(_js_divergence(dists[i], dists[j]))
        feats["selfsim_js_mean"] = _mean(pairs)       # LOW for bots
        feats["selfsim_js_std"] = _std(pairs)
    else:
        feats["selfsim_js_mean"] = 0.0
        feats["selfsim_js_std"] = 0.0

    # distinct betting lines (bot = few distinct lines)
    lines = Counter(col("seq_str"))
    feats["distinct_line_frac"] = _safe(len(lines), n_hands)
    feats["modal_line_frac"] = _safe(max(lines.values()) if lines else 0, n_hands)
    feats["line_entropy"] = _entropy(list(lines.values()))

    # ---- BET-SIZE rigidity (survives coarsening as a relative signal) ----
    all_fracs = [x for h in H for x in h["bet_fracs"]]
    all_bb = [x for h in H for x in h["bet_bb"]]
    if all_fracs:
        fb = Counter(_bucket(x, _BET_FRAC_BINS) for x in all_fracs)
        feats["betfrac_entropy"] = _entropy(list(fb.values()))
        feats["betfrac_modal"] = _safe(max(fb.values()), len(all_fracs))
        feats["betfrac_mean"] = _mean(all_fracs)
        feats["betfrac_std"] = _std(all_fracs)
        feats["betfrac_cv"] = _safe(_std(all_fracs), _mean(all_fracs))
    else:
        for k in ("betfrac_entropy", "betfrac_modal", "betfrac_mean", "betfrac_std", "betfrac_cv"):
            feats[k] = 0.0
    if all_bb:
        bb = Counter(round(x, 0) for x in all_bb)
        feats["betbb_distinct_frac"] = _safe(len(bb), len(all_bb))
        feats["betbb_modal_frac"] = _safe(max(bb.values()), len(all_bb))
        feats["n_bets"] = float(len(all_bb))
    else:
        feats["betbb_distinct_frac"] = 0.0
        feats["betbb_modal_frac"] = 0.0
        feats["n_bets"] = 0.0

    # ---- POT-ODDS RATIONALITY: bots decide by a sharp equity-vs-pot-odds threshold ----
    call_po = [x for h in H for x in h["call_po"]]
    fold_po = [x for h in H for x in h["fold_po"]]
    feats["call_po_mean"] = _mean(call_po)
    feats["call_po_std"] = _std(call_po)            # bot = low (disciplined, consistent pricing)
    feats["call_po_cv"] = _safe(_std(call_po), _mean(call_po))
    feats["fold_to_bet_rate"] = _safe(len(fold_po), len(fold_po) + len(call_po))
    # rational/bot folds at WORSE (higher) pot odds than it calls -> positive, consistent gap
    feats["po_decision_gap"] = (_mean(fold_po) - _mean(call_po)) if (fold_po and call_po) else 0.0
    feats["n_priced_decisions"] = float(len(call_po) + len(fold_po))

    # ---- SPOT CONSISTENCY: same (street,pot-tier) -> same action? ----
    spot: Dict[tuple, Counter] = {}
    for h, hand in zip(H, hands):
        md = (hand.get("metadata") or {})
        hs = md.get("hero_seat")
        for a in (hand.get("actions") or []):
            if not isinstance(a, dict) or a.get("actor_seat") != hs:
                continue
            at = str(a.get("action_type", "") or "").lower()
            if at not in _ACTIONS:
                continue
            key = (_STREET_IDX.get(str(a.get("street", "") or "").lower(), 0),
                   _bucket(_f(a.get("pot_before")), _POT_TIERS))
            spot.setdefault(key, Counter())[at] += 1
    # average purity = fraction of the modal action within each repeated spot (bot=high)
    purities = [max(c.values()) / sum(c.values()) for c in spot.values() if sum(c.values()) >= 2]
    feats["spot_purity_mean"] = _mean(purities) if purities else 0.0       # HIGH for bots
    feats["spot_count"] = float(len(spot))

    feats["group_n_hands"] = float(n_hands)
    return [feats[k] for k in _FEATURE_KEYS]


# stable feature ordering
_FEATURE_KEYS: List[str] = [
    "vpip_rate", "pfr_rate", "pf_fold_rate", "aggr_rate_mean", "passive_rate_mean",
    "aggr_factor_mean", "fold_rate_mean", "give_up_rate", "reached_river_rate",
    "n_streets_mean", "hero_actions_mean", "pfr_to_vpip",
    "vpip_std", "pfr_std", "aggr_rate_std", "fold_rate_std", "act_entropy_std", "n_streets_std",
    "selfsim_js_mean", "selfsim_js_std",
    "distinct_line_frac", "modal_line_frac", "line_entropy",
    "betfrac_entropy", "betfrac_modal", "betfrac_mean", "betfrac_std", "betfrac_cv",
    "betbb_distinct_frac", "betbb_modal_frac", "n_bets",
    "call_po_mean", "call_po_std", "call_po_cv", "fold_to_bet_rate",
    "po_decision_gap", "n_priced_decisions",
    "spot_purity_mean", "spot_count", "group_n_hands",
]


def feature_names_v2() -> List[str]:
    return list(_FEATURE_KEYS)


def feature_dim_v2() -> int:
    return len(_FEATURE_KEYS)
