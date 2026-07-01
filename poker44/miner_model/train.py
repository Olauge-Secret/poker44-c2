"""Train the Poker44 bot detector and save a deployable artifact.

Honest evaluation: leave-one-release-date-out CV (the benchmark rotates feature
directions across dates, so pooled random CV would be optimistic). We report the
competition reward the model would earn (see poker44.score.scoring) on held-out
dates, then refit on all data and calibrate a decision threshold that keeps the
human false-positive rate near zero — the reward penalty squares (1-fpr) and
hard-zeros at fpr>=0.10, so protecting humans dominates.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from poker44.miner_model.dataset import BenchmarkClient, Dataset
from poker44.miner_model.features import feature_names, group_feature_vector
from poker44.score.scoring import reward

ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
ARTIFACT_PATH = ARTIFACT_DIR / "model.joblib"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"

# Model families for the fleet. "ensemble" is the default (Family A) and writes
# the canonical model.joblib; the others write family-specific artifacts.
VARIANTS = ("ensemble", "gbdt", "rf")


def _artifact_paths(variant: str):
    if variant == "ensemble":
        return ARTIFACT_PATH, METRICS_PATH
    return ARTIFACT_DIR / f"model_{variant}.joblib", ARTIFACT_DIR / f"metrics_{variant}.json"


def _build_xy(ds: Dataset, feature_set: str = "v1") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    from poker44.miner_model.feature_sets import vectorize
    X = np.asarray([vectorize(e.hands, feature_set) for e in ds.examples], dtype=np.float64)
    y = np.asarray([int(e.label) for e in ds.examples], dtype=np.int64)
    dates = np.asarray([e.source_date for e in ds.examples])
    return X, y, dates


def rescale_scores(p: np.ndarray, threshold: float) -> np.ndarray:
    """Piecewise-linear map so `threshold`->0.5, preserving order (and thus AP).

    [0, threshold] -> [0, 0.5];  [threshold, 1] -> [0.5, 1]. Bots (p>=threshold)
    land above 0.5 so np.round flags them; humans land below.
    """
    p = np.asarray(p, dtype=float)
    t = min(max(float(threshold), 1e-4), 1.0 - 1e-4)
    lower = 0.5 * (p / t)
    upper = 0.5 + 0.5 * (p - t) / (1.0 - t)
    return np.clip(np.where(p < t, lower, upper), 0.0, 1.0)


def _make_model(variant: str = "ensemble"):
    """Build a model for the given fleet family.

    Chosen by a leave-one-date-out bake-off (logistic regression and an MLP lost
    decisively; see poker44/miner_model/README.md).

      * ensemble (Family A): RF+ET+GBDT soft-vote. Best ranking AP (~0.905) and a
        robust floor. The strongest single model.
      * gbdt (Family B): single HistGBDT. Fewest trees → fastest inference, built
        to win the under-contested latency component.
      * rf (Family C): RF+ET soft-vote (no boosting). A genuinely different
        algorithm family — diversity hedge against benchmark->live drift.

    n_jobs honours POKER44_N_JOBS (set to 1 when several miners share a box).
    """
    import os

    from sklearn.ensemble import (
        ExtraTreesClassifier,
        HistGradientBoostingClassifier,
        RandomForestClassifier,
        VotingClassifier,
    )

    njobs_env = os.getenv("POKER44_N_JOBS", "-1").strip()
    try:
        njobs = int(njobs_env)
    except ValueError:
        njobs = -1

    def rf():
        return RandomForestClassifier(n_estimators=400, min_samples_leaf=4, n_jobs=njobs, random_state=42)

    def et():
        return ExtraTreesClassifier(n_estimators=400, min_samples_leaf=4, n_jobs=njobs, random_state=43)

    def gb(max_iter=400):
        return HistGradientBoostingClassifier(
            loss="log_loss", learning_rate=0.05, max_iter=max_iter, max_leaf_nodes=15,
            min_samples_leaf=12, l2_regularization=1.0, early_stopping=True,
            validation_fraction=0.15, random_state=42,
        )

    if variant == "gbdt":
        return gb(max_iter=300)
    if variant == "rf":
        return VotingClassifier(estimators=[("rf", rf()), ("et", et())], voting="soft")
    return VotingClassifier(estimators=[("rf", rf()), ("et", et()), ("gb", gb())], voting="soft")


def leave_one_date_out(X, y, dates, variant: str = "ensemble") -> Dict:
    """Train on all-but-one date, predict the held-out date. Aggregate OOF preds."""
    uniq = sorted(set(dates.tolist()))
    oof = np.zeros(len(y), dtype=float)
    per_date: List[dict] = []
    for d in uniq:
        test_mask = dates == d
        train_mask = ~test_mask
        if test_mask.sum() == 0 or train_mask.sum() == 0:
            continue
        if len(set(y[train_mask].tolist())) < 2:
            continue
        model = _make_model(variant)
        model.fit(X[train_mask], y[train_mask])
        p = model.predict_proba(X[test_mask])[:, 1]
        oof[test_mask] = p
        yt = y[test_mask]
        if len(set(yt.tolist())) == 2:
            r, res = reward(p, yt)
            per_date.append({"date": d, "n": int(test_mask.sum()), **{k: float(v) for k, v in res.items()}})
    # global OOF metrics
    from sklearn.metrics import average_precision_score, roc_auc_score

    oof_ap = float(average_precision_score(y, oof)) if len(set(y.tolist())) == 2 else 0.0
    oof_auc = float(roc_auc_score(y, oof)) if len(set(y.tolist())) == 2 else 0.0
    return {
        "oof_ap": oof_ap,
        "oof_auc": oof_auc,
        "mean_date_reward": float(np.mean([d["reward"] for d in per_date])) if per_date else 0.0,
        "median_date_reward": float(np.median([d["reward"] for d in per_date])) if per_date else 0.0,
        "per_date": per_date,
        "oof_pred": oof,
    }


def choose_threshold(y: np.ndarray, p: np.ndarray, max_fpr: float = 0.07) -> Tuple[float, dict]:
    """Pick the raw-probability threshold that maximizes the *true* competition
    reward, with a safety margin on fpr (live windows are noisier than OOF, so we
    stay below the 0.10 hard-zero cliff).

    At deploy time scores are rescaled so this threshold maps to 0.5 (the reward's
    np.round cutoff) — a monotonic transform that preserves AP/AUC. So here the
    AP term is the *global* ranking AP and only recall/fpr move with t.
    """
    from sklearn.metrics import average_precision_score

    ap = float(average_precision_score(y, p)) if len(set(y.tolist())) == 2 else 0.0
    best_t, best_obj, best_res = 0.5, -1.0, {}
    grid = np.unique(np.concatenate([np.linspace(0.02, 0.98, 481), p]))
    for t in grid:
        preds = (p >= t).astype(int)
        tp = int(((preds == 1) & (y == 1)).sum())
        fn = int(((preds == 0) & (y == 1)).sum())
        fp = int(((preds == 1) & (y == 0)).sum())
        tn = int(((preds == 0) & (y == 0)).sum())
        recall = tp / max(tp + fn, 1)
        fpr = fp / max(fp + tn, 1)
        penalty = 0.0 if fpr >= 0.10 else max(0.0, 1.0 - fpr) ** 2
        true_reward = (0.65 * ap + 0.35 * recall) * penalty
        obj = true_reward if fpr <= max_fpr else true_reward - 1.0
        if obj > best_obj:
            best_obj = obj
            best_t = float(t)
            best_res = {"fpr": fpr, "bot_recall": recall, "ap_score": ap,
                        "reward": true_reward, "threshold": float(t)}
    return best_t, best_res


def per_date_deploy_reward(y, p, dates, threshold) -> dict:
    """Honest estimate of per-window reward at the deployed (rescaled) threshold.

    Rescales OOF probs so `threshold`->0.5, then computes reward per held-out date
    exactly as the validator would over its window."""
    scaled = rescale_scores(p, threshold)
    rewards = []
    rows = []
    for d in sorted(set(dates.tolist())):
        m = dates == d
        yt = y[m]
        if len(set(yt.tolist())) < 2:
            continue
        r, res = reward(scaled[m], yt)
        rewards.append(r)
        rows.append({"date": d, "reward": float(r), "fpr": float(res["fpr"]),
                     "recall": float(res["bot_recall"]), "ap": float(res["ap_score"])})
    arr = np.asarray(rewards) if rewards else np.asarray([0.0])
    return {"mean": float(arr.mean()), "median": float(np.median(arr)),
            "min": float(arr.min()), "p25": float(np.quantile(arr, 0.25)),
            "frac_zero": float((arr == 0).mean()), "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-dates", type=int, default=None)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--max-fpr", type=float, default=0.04)
    ap.add_argument("--variant", choices=VARIANTS, default="ensemble",
                    help="model family: ensemble (A) | gbdt (B) | rf (C)")
    ap.add_argument("--features", choices=("v1", "v2", "v3", "combo"), default="v1",
                    help="feature set: v1 (aggregates) | v2 (courage/consistency) | combo")
    args = ap.parse_args()

    variant = args.variant
    feature_set = args.features
    artifact_path, metrics_path = _artifact_paths(variant)
    if feature_set != "v1":
        artifact_path = ARTIFACT_DIR / f"model_{variant}_{feature_set}.joblib"
        metrics_path = ARTIFACT_DIR / f"metrics_{variant}_{feature_set}.json"
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"=== Training variant '{variant}' features '{feature_set}' -> {artifact_path.name} ===")
    client = BenchmarkClient()
    dates = client.list_release_dates()
    if args.limit_dates:
        dates = dates[: args.limit_dates]
    ds = client.build_dataset(dates, refresh=args.refresh)
    print(f"Loaded {len(ds)} examples over {len(ds.dates)} dates; balance {ds.label_balance()}")

    X, y, ex_dates = _build_xy(ds, feature_set)
    print(f"Feature matrix: {X.shape}")

    print("Running leave-one-date-out CV ...")
    cv = leave_one_date_out(X, y, ex_dates, variant)
    print(f"  OOF AP={cv['oof_ap']:.4f}  AUC={cv['oof_auc']:.4f}  "
          f"mean date reward={cv['mean_date_reward']:.4f}  median={cv['median_date_reward']:.4f}")

    # threshold chosen on out-of-fold predictions to maximize the *per-date* deploy
    # reward (mean minus a zero-window penalty) — the actual thing we earn live.
    best = None
    for t in np.linspace(0.30, 0.99, 346):
        dpl = per_date_deploy_reward(y, cv["oof_pred"], ex_dates, t)
        # Hard-prioritise zero catastrophic windows (a 0 window loses the round
        # under winner-take-all), then maximise mean reward.
        obj = dpl["mean"] - 5.0 * dpl["frac_zero"]
        if best is None or obj > best[0]:
            best = (obj, float(t), dpl)
    thr = best[1]
    deploy = best[2]
    _, thr_res = choose_threshold(y, cv["oof_pred"], max_fpr=args.max_fpr)
    print(f"  Chosen deploy threshold={thr:.4f}  (objective={best[0]:.4f})")
    print(f"  Per-date deploy reward: mean={deploy['mean']:.4f} median={deploy['median']:.4f} "
          f"min={deploy['min']:.4f} p25={deploy['p25']:.4f} frac_zero={deploy['frac_zero']:.3f}")

    # final fit on everything
    print("Fitting final model on all dates ...")
    model = _make_model(variant)
    model.fit(X, y)

    import joblib

    from poker44.miner_model.feature_sets import names as fs_names
    artifact = {
        "model": model,
        "variant": variant,
        "feature_set": feature_set,
        "feature_names": fs_names(feature_set),
        "threshold": thr,
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SUTC", time.gmtime()),
        "n_examples": int(len(ds)),
        "dates": ds.dates,
        "cv_oof_ap": cv["oof_ap"],
        "cv_oof_auc": cv["oof_auc"],
        "cv_mean_date_reward": cv["mean_date_reward"],
    }
    joblib.dump(artifact, artifact_path)
    metrics = {k: v for k, v in cv.items() if k != "oof_pred"}
    metrics.update({
        "variant": variant,
        "feature_set": feature_set,
        "threshold": thr,
        "threshold_fpr": thr_res["fpr"],
        "threshold_recall": thr_res["bot_recall"],
        "deploy_reward": {k: v for k, v in deploy.items() if k != "rows"},
        "deploy_reward_by_date": deploy["rows"],
        "trained_at": artifact["trained_at"],
        "n_examples": int(len(ds)),
        "n_dates": len(ds.dates),
        "feature_dim": X.shape[1],
    })
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(f"Saved artifact -> {artifact_path}")
    print(f"Saved metrics  -> {metrics_path}")


if __name__ == "__main__":
    main()
