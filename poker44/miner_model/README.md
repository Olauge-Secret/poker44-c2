# Poker44 trained miner model

A chunk-level bot detector that replaces the reference heuristic in
`neurons/miner.py`. Goal: win the winner-take-all SN126 competition.

## How it works

The competition reward (see `poker44/score/scoring.py`) over a rolling 20-chunk
window is:

```
base    = 0.65 * average_precision + 0.35 * bot_recall@0.5
penalty = max(0, 1 - fpr)^2     # hard 0 if fpr >= 0.10
reward  = base * penalty
```

So ranking quality (AP) dominates and **human false positives are catastrophic**.

Pipeline:

1. `dataset.py` — downloads the public labeled benchmark
   (`api.poker44.net/api/v1/benchmark`), one chunk group = one example, cached on
   disk by source date.
2. `features.py` — **shared by training and inference**. Builds 258 behavioral
   features per group (action-rate profile, bet-size distribution + quantization,
   a bet-size lattice histogram, pot dynamics, per-street aggression,
   action-transition regularity, stack profile, plus two hero-only scalars),
   summarised over the group with mean/std/p10/p50/p90. Uses only miner-visible
   fields. Designed sign-agnostic because the benchmark rotates feature direction
   across release dates. The exact feature set was chosen by a leave-one-date-out
   bake-off: a full hero/villain *split* was tested and hurt (hero actions are too
   sparse to be stable), so only the two most robust hero signals are kept on top
   of the full-table aggregates + lattice.
3. `train.py` — a **soft-voting ensemble** of RandomForest + ExtraTrees +
   HistGradientBoosting, with **leave-one-release-date-out** CV (honest cross-date
   generalization). The classifier was chosen by a bake-off (see below). Picks a
   decision threshold that maximizes the *per-date deploy reward* while driving the
   false-positive rate to zero, then rescales scores so that threshold maps to 0.5.
   Saves `artifacts/model.joblib` + `artifacts/metrics.json`.

   Model bake-off (leave-one-date-out, 258 features):

   | model | OOF AP | zsafe reward (mean) | min |
   |---|---|---|---|
   | LogisticRegression | 0.80 | 0.00 (trips fpr cliff) | 0.00 |
   | MLP (64-32) | 0.82 | 0.60 | 0.31 |
   | HistGBDT | 0.886 | 0.684 | 0.524 |
   | RandomForest | 0.901 | 0.724 | 0.476 |
   | ExtraTrees | 0.900 | 0.730 | 0.473 |
   | **RF+ET+GBDT ensemble** | **0.905** | **0.734** | 0.502 |

   Linear/neural models lose decisively: the benchmark rotates feature direction
   across dates, so only nonlinear tree ensembles capture the joint structure.
4. `predict.py` — loads the artifact and scores live validator chunks; never
   raises into the miner forward path (neutral fallback on error).

## Usage

```bash
# train (downloads + caches benchmark, writes artifact + metrics)
python -m poker44.miner_model.train

# inspect offline performance
cat poker44/miner_model/artifacts/metrics.json

# the miner auto-loads the artifact; if missing it falls back to the heuristic
python neurons/miner.py --netuid 126 ...
```

Retrain daily (benchmark auto-releases ~00:05 UTC) and restart the miner:

```bash
RESTART_MINER=1 scripts/miner/retrain.sh
```

## Monitoring

```bash
POKER44_MY_UID=<your_uid> python -m dashboard.app   # http://0.0.0.0:8800
```

Shows the epoch, active eval window, the winner's score (the bar to beat), the
live leaderboard, our standing + gap, and our offline model metrics.

## Caveats

- The benchmark is **not** the live eval set. Cross-date CV is the best offline
  proxy; the honest test is the live composite score on the dashboard. Retrain on
  fresh releases and watch live performance.
- Keep the published manifest (repo_url, repo_commit, implementation_sha256)
  consistent with the served code — high scorers get audited.
