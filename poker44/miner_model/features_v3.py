"""Feature pack v3 — table-size & group-size INVARIANT.

Root cause of our benchmark->live gap (confirmed by capturing a live request):
we train on 6-max / ~40-hand groups but are evaluated on 9-max / ~60-hand groups.
Any feature that scales with table size (player counts, raw action counts,
hero_seat range) or group size (totals) does NOT transfer.

v3 keeps ONLY quantities that are invariant to #seats and #hands:
  - per-action TYPE rates (fractions; sum to 1 regardless of table/group size)
  - per-hand normalized aggression / passivity / fold rates, averaged over hands
  - cross-hand CONSISTENCY (self-similarity, entropy) — dimensionless
  - bet-size-as-fraction-of-pot stats (ratio, not absolute)
  - pot-odds discipline (ratio)
  - players normalized as a FRACTION of max_seats (so 6-max and 9-max compare)
No raw counts, no max_seats, no hero_seat integer, no group totals.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Any, Dict, List, Sequence

_ACTIONS = ("fold", "check", "call", "bet", "raise")
_AGGR = {"bet", "raise"}


def _f(v: Any, d: float = 0.0) -> float:
    try:
        return d if v is None else float(v)
    except (TypeError, ValueError):
        return d


def _safe(a: float, b: float) -> float:
    return a / b if b else 0.0


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _std(xs: Sequence[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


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


def _js(p: List[float], q: List[float]) -> float:
    sp, sq = sum(p), sum(q)
    if sp <= 0 or sq <= 0:
        return 0.0
    p = [x / sp for x in p]
    q = [x / sq for x in q]
    m = [(a + b) / 2 for a, b in zip(p, q)]

    def kl(a, b):
        return sum(x * math.log(x / y) for x, y in zip(a, b) if x > 0 and y > 0)

    return max(0.0, min(1.0, (0.5 * kl(p, m) + 0.5 * kl(q, m)) / math.log(2)))


def _hero_hand(hand: dict) -> Dict[str, Any]:
    md = hand.get("metadata") or {}
    players = hand.get("players") or []
    actions = hand.get("actions") or []
    hs = md.get("hero_seat")
    max_seats = max(1.0, _f(md.get("max_seats"), 6.0))

    hero = [a for a in actions if isinstance(a, dict) and a.get("actor_seat") == hs]
    c = Counter()
    bet_fracs: List[float] = []
    call_po: List[float] = []
    fold_po: List[float] = []
    gave_up = 0
    last_aggr = -1
    seq: List[str] = []
    for a in hero:
        at = str(a.get("action_type", "") or "")
        if at in _ACTIONS:
            c[at] += 1
            seq.append(at)
        amt, pot, pa, ct = _f(a.get("normalized_amount_bb")), _f(a.get("pot_before")), _f(a.get("pot_after")), _f(a.get("call_to"))
        si = {"preflop": 0, "flop": 1, "turn": 2, "river": 3}.get(str(a.get("street", "") or "").lower(), 0)
        if at in _AGGR and amt > 0:
            if pot > 0:
                bet_fracs.append(amt / pot)
            last_aggr = max(last_aggr, si)
        if at == "call" and amt > 0 and pa > 0:
            call_po.append(amt / pa)
        elif at == "fold" and ct > 0 and (pot + ct) > 0:
            fold_po.append(ct / (pot + ct))
        if at in ("check", "fold") and last_aggr >= 0 and si > last_aggr:
            gave_up = 1
    n = max(1, sum(c.values()))
    aggr = c["bet"] + c["raise"]
    return {
        "dist": [c[a] for a in _ACTIONS],
        "fold_rate": c["fold"] / n,
        "aggr_rate": aggr / n,
        "passive_rate": (c["check"] + c["call"]) / n,
        "aggr_factor": _safe(aggr, max(1, c["call"])),
        "act_entropy": _entropy([c[a] for a in _ACTIONS]),
        "players_frac": min(1.0, len(players) / max_seats),  # table-size invariant
        "gave_up": float(gave_up),
        "bet_fracs": bet_fracs,
        "call_po": call_po,
        "fold_po": fold_po,
        "seq": ">".join(seq[:8]),
    }


_KEYS = [
    "fold_rate_mean", "fold_rate_std", "aggr_rate_mean", "aggr_rate_std",
    "passive_rate_mean", "aggr_factor_mean", "act_entropy_mean", "act_entropy_std",
    "players_frac_mean", "give_up_rate",
    "selfsim_js_mean", "selfsim_js_std", "distinct_line_frac", "modal_line_frac", "line_entropy",
    "betfrac_mean", "betfrac_std", "betfrac_cv",
    "call_po_mean", "call_po_std", "fold_to_bet_rate", "po_gap",
]


def group_feature_vector_v3(hands: List[dict]) -> List[float]:
    if not hands:
        return [0.0] * len(_KEYS)
    H = [_hero_hand(h if isinstance(h, dict) else {}) for h in hands]

    def col(k):
        return [h[k] for h in H]

    f: Dict[str, float] = {}
    f["fold_rate_mean"] = _mean(col("fold_rate")); f["fold_rate_std"] = _std(col("fold_rate"))
    f["aggr_rate_mean"] = _mean(col("aggr_rate")); f["aggr_rate_std"] = _std(col("aggr_rate"))
    f["passive_rate_mean"] = _mean(col("passive_rate"))
    f["aggr_factor_mean"] = _mean(col("aggr_factor"))
    f["act_entropy_mean"] = _mean(col("act_entropy")); f["act_entropy_std"] = _std(col("act_entropy"))
    f["players_frac_mean"] = _mean(col("players_frac"))
    f["give_up_rate"] = _mean(col("gave_up"))
    # cross-hand self-similarity (consistency) — dimensionless
    dists = col("dist")
    pairs = []
    step = max(1, len(dists) * (len(dists) - 1) // 2 // 300)
    cnt = 0
    for i in range(len(dists)):
        for j in range(i + 1, len(dists)):
            cnt += 1
            if cnt % step == 0:
                pairs.append(_js(dists[i], dists[j]))
    f["selfsim_js_mean"] = _mean(pairs); f["selfsim_js_std"] = _std(pairs)
    lines = Counter(col("seq"))
    f["distinct_line_frac"] = _safe(len(lines), len(H))
    f["modal_line_frac"] = _safe(max(lines.values()) if lines else 0, len(H))
    f["line_entropy"] = _entropy(list(lines.values()))
    allf = [x for h in H for x in h["bet_fracs"]]
    f["betfrac_mean"] = _mean(allf); f["betfrac_std"] = _std(allf); f["betfrac_cv"] = _safe(_std(allf), _mean(allf))
    cpo = [x for h in H for x in h["call_po"]]; fpo = [x for h in H for x in h["fold_po"]]
    f["call_po_mean"] = _mean(cpo); f["call_po_std"] = _std(cpo)
    f["fold_to_bet_rate"] = _safe(len(fpo), len(fpo) + len(cpo))
    f["po_gap"] = (_mean(fpo) - _mean(cpo)) if (fpo and cpo) else 0.0
    return [f[k] for k in _KEYS]


def feature_names_v3() -> List[str]:
    return list(_KEYS)


def feature_dim_v3() -> int:
    return len(_KEYS)
