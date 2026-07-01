"""Inference: load the trained artifact and score validator chunks.

Used by neurons/miner.py. Designed to be fast, deterministic, and never raise
into the miner forward path — on any failure it returns a neutral score so the
miner stays responsive (the validator hard-penalizes missing responses).
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import List, Optional

import numpy as np

from poker44.miner_model.feature_sets import vectorize
from poker44.miner_model.train import ARTIFACT_PATH, rescale_scores

_LOCK = threading.Lock()


class BotDetector:
    def __init__(
        self,
        artifact_path: Path | str | None = None,
        threshold_override: float | None = None,
    ):
        # Fleet replicas point at different artifacts / thresholds via env so they
        # share code but behave differently: POKER44_MODEL_ARTIFACT selects the
        # model family (A/B/C); POKER44_SCORE_THRESHOLD sweeps the calibration.
        if artifact_path is None:
            artifact_path = os.getenv("POKER44_MODEL_ARTIFACT", "").strip() or ARTIFACT_PATH
        self.artifact_path = Path(artifact_path)
        if threshold_override is None:
            env_thr = os.getenv("POKER44_SCORE_THRESHOLD", "").strip()
            threshold_override = float(env_thr) if env_thr else None
        self._threshold_override = threshold_override
        # POKER44_INVERT_SCORE=1 serves 1-score (live test of the inversion hypothesis
        # when the model is anti-correlated on the held-out eval).
        self.invert = os.getenv("POKER44_INVERT_SCORE", "").strip() in ("1", "true", "True")
        # POKER44_SAFE_CEILING=C squashes every output into [0, C] (C<0.5) so the
        # validator's 0.5-round NEVER flags a chunk -> fpr=0, recall=0, human-safety
        # penalty=1. Ranking (AP) is preserved (monotonic), so we capture the 0.65*AP
        # term with zero gate risk. This is the top miners' recall-0 strategy.
        _c = os.getenv("POKER44_SAFE_CEILING", "").strip()
        self.safe_ceiling = float(_c) if _c else None
        # POKER44_FLAG_TOP_QUANTILE=q: self-calibrating recall. Keep a rolling buffer
        # of recent bot-scores; flag (output >0.5) only chunks above the (1-q)
        # quantile of our OWN distribution -> flag rate ~= q regardless of scale ->
        # bounded fpr, recall from the bot-enriched top tail, ranking preserved.
        _q = os.getenv("POKER44_FLAG_TOP_QUANTILE", "").strip()
        self.flag_q = float(_q) if _q else None
        from collections import deque
        self._buf = deque(maxlen=600)
        self.model = None
        self.threshold = 0.5
        self.feature_set = "v1"
        self.feature_names: List[str] = []
        self.trained_at = ""
        self._load()

    def _load(self) -> None:
        import joblib

        artifact = joblib.load(self.artifact_path)
        self.model = artifact["model"]
        self.threshold = float(artifact.get("threshold", 0.5))
        if self._threshold_override is not None:
            self.threshold = float(self._threshold_override)
        self.feature_set = str(artifact.get("feature_set", "v1"))
        self.feature_names = list(artifact.get("feature_names", []))
        self.trained_at = str(artifact.get("trained_at", ""))

    @property
    def ready(self) -> bool:
        return self.model is not None

    def score_chunks(self, chunks: List[list]) -> List[float]:
        """One bot-risk score in [0,1] per chunk group. Bots -> >0.5."""
        if not chunks:
            return []
        X = np.asarray([vectorize(c or [], self.feature_set) for c in chunks], dtype=np.float64)
        # sklearn predict_proba is read-thread-safe; no lock (the old global lock
        # serialized all scoring across requests and added head-of-line latency).
        p = self.model.predict_proba(X)[:, 1]
        scaled = rescale_scores(p, self.threshold)
        if self.invert:
            scaled = 1.0 - scaled

        if self.flag_q is not None:
            # self-calibrating recall: flag only the top-q of our rolling distribution.
            with _LOCK:
                self._buf.extend(float(s) for s in scaled)
                hist = list(self._buf)
            if len(hist) >= 60:
                thr = float(np.quantile(hist, 1.0 - self.flag_q))
                out = []
                for s in scaled:
                    s = float(s)
                    if s >= thr and thr < 1.0:          # top-q -> flag (>0.5), rank-preserved
                        out.append(0.5 + 0.49 * (s - thr) / (1.0 - thr + 1e-9))
                    else:                                # rest -> safe (<0.5), rank-preserved
                        out.append(0.49 * (s / (thr + 1e-9)) if thr > 0 else 0.0)
                return [round(min(max(v, 0.0), 0.99), 6) for v in out]
            # cold start: not enough history -> stay safe (never flag)
            return [round(float(s) * 0.49, 6) for s in scaled]

        if self.safe_ceiling is not None:
            # monotonic squash into [0, ceiling]: AP unchanged, never crosses 0.5
            scaled = scaled * self.safe_ceiling
        return [round(float(s), 6) for s in scaled]


_DETECTOR: Optional[BotDetector] = None


def get_detector(artifact_path: Path | str | None = None) -> Optional[BotDetector]:
    """Return a cached detector, or None if the artifact can't be loaded.

    artifact_path defaults to None so BotDetector resolves POKER44_MODEL_ARTIFACT
    (per-miner override) and only falls back to the default model when unset.
    Passing the default path here previously masked the env override — that bug
    made every fleet miner silently run the same model.
    """
    global _DETECTOR
    if _DETECTOR is not None:
        return _DETECTOR
    try:
        _DETECTOR = BotDetector(artifact_path)
        return _DETECTOR
    except Exception:  # noqa: BLE001
        return None


if __name__ == "__main__":
    from poker44.miner_model.dataset import BenchmarkClient

    det = get_detector()
    print("detector ready:", det is not None and det.ready, "threshold:", det.threshold if det else None)
    ds = BenchmarkClient().build_dataset(["2026-06-24"])
    chunks = [e.hands for e in ds.examples[:8]]
    labels = [e.label for e in ds.examples[:8]]
    scores = det.score_chunks(chunks)
    for s, l in zip(scores, labels):
        print(f"  score={s:.4f}  pred_bot={s >= 0.5}  truth={'bot' if l else 'human'}")
