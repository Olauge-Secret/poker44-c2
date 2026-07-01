"""Chunk-group feature extraction for the Poker44 bot detector.

CRITICAL: this exact module is used at BOTH training time (on benchmark groups)
and inference time (on validator chunks). Features are built only from
miner-visible fields (see poker44/validator/payload_view.py): metadata,
players, streets, actions, outcome. No hole cards, no board, no IDs, no dates.

A "group" is a list of hands (30-40 in the benchmark; variable live). We compute
per-hand behavioral signals, then summarise their distribution across the group
with mean/std/p10/p50/p90.

This feature set was selected by a leave-one-date-out bake-off (see
poker44/miner_model/README.md): full-table behavioral aggregates + a bet-size
lattice histogram (sizing fingerprints) + two lightweight hero-only scalars.
A full hero/villain split was tested and *hurt* (hero actions are too sparse,
~25%, to be stable), so we keep only the two most robust hero signals.

Sign-agnostic by design: the benchmark rotates feature direction across release
dates, so we expose rich joint structure and let the model learn it.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Dict, List, Sequence

_ACTION_TYPES = ("fold", "check", "call", "bet", "raise")
_AGGRESSIVE = {"bet", "raise"}
_STREETS = ("preflop", "flop", "turn", "river")
# coarse log-spaced bb buckets for the bet-size lattice histogram
_BB_BUCKETS = (0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 1e9)


def _f(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def _entropy(counts: Sequence[float]) -> float:
    total = float(sum(counts))
    if total <= 0:
        return 0.0
    h = 0.0
    for c in counts:
        if c > 0:
            p = c / total
            h -= p * math.log(p + 1e-12)
    return h / math.log(len(counts)) if len(counts) > 1 else 0.0


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _std(xs: Sequence[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def _quantile(xs: Sequence[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    idx = q * (len(s) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def _bucket(value: float, edges: Sequence[float]) -> int:
    for i in range(len(edges) - 1):
        if value < edges[i + 1]:
            return i
    return len(edges) - 2


def _hand_features(hand: dict) -> Dict[str, float]:
    metadata = hand.get("metadata") or {}
    players = hand.get("players") or []
    streets = hand.get("streets") or []
    actions = hand.get("actions") or []
    outcome = hand.get("outcome") or {}
    hero_seat = metadata.get("hero_seat")

    counts = Counter()
    amounts: List[float] = []
    bet_to_pot: List[float] = []
    pot_growth: List[float] = []
    raise_to_vals: List[float] = []
    per_street_actions = Counter()
    per_street_aggr = Counter()
    transitions = Counter()
    bb_hist = [0] * (len(_BB_BUCKETS) - 1)
    hero_actions = 0
    hero_aggr = 0
    prev_type = None

    for a in actions:
        if not isinstance(a, dict):
            continue
        at = str(a.get("action_type", "") or "")
        if at in _ACTION_TYPES:
            counts[at] += 1
        amt = _f(a.get("normalized_amount_bb"))
        pot_before = _f(a.get("pot_before"))
        pot_after = _f(a.get("pot_after"))
        if amt > 0:
            amounts.append(amt)
            bb_hist[_bucket(amt, _BB_BUCKETS)] += 1
            if pot_before > 0:
                bet_to_pot.append(amt / pot_before)
        if pot_before > 0:
            pot_growth.append(_safe_div(pot_after, pot_before))
        rt = _f(a.get("raise_to"))
        if rt > 0:
            raise_to_vals.append(rt)
        street = str(a.get("street", "") or "").lower()
        per_street_actions[street] += 1
        if at in _AGGRESSIVE:
            per_street_aggr[street] += 1
        if prev_type is not None:
            transitions[(prev_type, at)] += 1
        prev_type = at
        if a.get("actor_seat") == hero_seat:
            hero_actions += 1
            if at in _AGGRESSIVE:
                hero_aggr += 1

    n = max(1, sum(counts.values()))
    aggr = counts["bet"] + counts["raise"]
    passive = counts["check"] + counts["call"]

    f: Dict[str, float] = {}
    for at in _ACTION_TYPES:
        f[f"rate_{at}"] = counts[at] / n
    f["aggr_rate"] = aggr / n
    f["passive_rate"] = passive / n
    f["aggr_factor"] = _safe_div(aggr, passive)
    f["action_entropy"] = _entropy([counts[at] for at in _ACTION_TYPES])
    f["n_actions"] = float(sum(counts.values()))
    f["n_players"] = float(len(players))
    f["n_streets"] = float(len(streets))
    f["hero_seat"] = _f(hero_seat)
    f["max_seats"] = _f(metadata.get("max_seats"))
    f["showdown"] = 1.0 if outcome.get("showdown") else 0.0

    f["amt_mean"] = _mean(amounts)
    f["amt_std"] = _std(amounts)
    f["amt_max"] = max(amounts) if amounts else 0.0
    f["amt_min"] = min(amounts) if amounts else 0.0
    f["amt_cv"] = _safe_div(_std(amounts), _mean(amounts))
    f["bet_to_pot_mean"] = _mean(bet_to_pot)
    f["bet_to_pot_std"] = _std(bet_to_pot)
    f["pot_growth_mean"] = _mean(pot_growth)
    f["raise_to_mean"] = _mean(raise_to_vals)
    f["n_money_actions"] = float(len(amounts))
    if amounts:
        c = Counter(round(x, 1) for x in amounts)
        f["amt_mode_frac"] = c.most_common(1)[0][1] / len(amounts)
        f["amt_distinct_frac"] = len(c) / len(amounts)
    else:
        f["amt_mode_frac"] = 0.0
        f["amt_distinct_frac"] = 0.0

    for s in _STREETS:
        sa = per_street_actions.get(s, 0)
        f[f"aggr_{s}"] = _safe_div(per_street_aggr.get(s, 0), sa)
        f[f"share_{s}"] = sa / n

    if transitions:
        tv = list(transitions.values())
        f["trans_entropy"] = _entropy(tv)
        f["trans_distinct"] = float(len(transitions))
        f["trans_top_frac"] = max(tv) / sum(tv)
    else:
        f["trans_entropy"] = 0.0
        f["trans_distinct"] = 0.0
        f["trans_top_frac"] = 0.0

    stacks = [_f(p.get("starting_stack")) for p in players if _f(p.get("starting_stack")) > 0]
    f["stack_mean"] = _mean(stacks)
    f["stack_std"] = _std(stacks)
    f["stack_cv"] = _safe_div(_std(stacks), _mean(stacks))

    # bet-size lattice histogram (fingerprints canonical bot sizings)
    tot = max(1, sum(bb_hist))
    for i, v in enumerate(bb_hist):
        f[f"bbbucket_{i}"] = v / tot

    # two robust hero-only scalars (the labeled subject); a full hero split was
    # tested and hurt because hero actions are too sparse to be stable.
    f["hero_aggr_rate"] = _safe_div(hero_aggr, hero_actions)
    f["hero_action_share"] = _safe_div(hero_actions, n)
    return f


_HAND_KEYS: List[str] = list(_hand_features({"players": [], "actions": [], "streets": [], "metadata": {}}).keys())
_SUMMARIES = ("mean", "std", "p10", "p50", "p90")


def feature_names() -> List[str]:
    names: List[str] = []
    for k in _HAND_KEYS:
        for s in _SUMMARIES:
            names.append(f"{k}__{s}")
    names += ["group_n_hands", "group_actions_total", "group_showdown_rate"]
    return names


def group_feature_vector(hands: List[dict]) -> List[float]:
    """Map one chunk group (list of hands) to a fixed-length feature vector."""
    if not hands:
        return [0.0] * len(feature_names())
    per_hand = [_hand_features(h if isinstance(h, dict) else {}) for h in hands]
    vec: List[float] = []
    for k in _HAND_KEYS:
        col = [hf.get(k, 0.0) for hf in per_hand]
        vec.append(_mean(col))
        vec.append(_std(col))
        vec.append(_quantile(col, 0.10))
        vec.append(_quantile(col, 0.50))
        vec.append(_quantile(col, 0.90))
    vec.append(float(len(hands)))
    vec.append(float(sum(hf.get("n_actions", 0.0) for hf in per_hand)))
    vec.append(_mean([hf.get("showdown", 0.0) for hf in per_hand]))
    return vec


def feature_dim() -> int:
    return len(feature_names())
