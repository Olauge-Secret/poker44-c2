"""Download + cache the Poker44 public training benchmark (labeled chunk groups).

The benchmark API returns, per release date, a set of chunk *records*. Each record
holds a list of chunk *groups* (`chunks`), one ground-truth label per group
(`groundTruth`, 1=bot 0=human). Each group is a list of miner-visible hands.

We treat each group as one training example, exactly like live evaluation.
Responses are cached on disk keyed by `chunkHash` so experiments are reproducible
and we are gentle on the API.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import requests

BENCHMARK_BASE = "https://api.poker44.net/api/v1/benchmark"
DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / "data_cache"


@dataclass
class Example:
    """One chunk group = one training example."""

    hands: List[dict]
    label: int                     # 1=bot, 0=human
    source_date: str
    chunk_id: str
    chunk_hash: str
    split: str = ""                # "train" / "validation" / ""
    group_index: int = 0


@dataclass
class Dataset:
    examples: List[Example] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.examples)

    @property
    def dates(self) -> List[str]:
        return sorted({e.source_date for e in self.examples})

    def by_date(self) -> Dict[str, List[Example]]:
        out: Dict[str, List[Example]] = {}
        for e in self.examples:
            out.setdefault(e.source_date, []).append(e)
        return out

    def label_balance(self) -> Dict[int, int]:
        bal = {0: 0, 1: 0}
        for e in self.examples:
            bal[int(e.label)] = bal.get(int(e.label), 0) + 1
        return bal


class BenchmarkClient:
    def __init__(
        self,
        base_url: str = BENCHMARK_BASE,
        cache_dir: Path | str = DEFAULT_CACHE_DIR,
        timeout: float = 30.0,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.session = session or requests.Session()

    # ---- low level -------------------------------------------------------
    def _get(self, path: str, params: Optional[dict] = None) -> dict:
        url = f"{self.base_url}{path}"
        for attempt in range(1, 4):
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout)
                resp.raise_for_status()
                return resp.json()
            except Exception as exc:  # noqa: BLE001
                if attempt == 3:
                    raise
                time.sleep(1.0 * attempt)
        return {}

    def status(self) -> dict:
        return self._get("").get("data", {})

    def list_release_dates(self, limit: int = 365) -> List[str]:
        """Return all available release source dates, newest first."""
        dates: List[str] = []
        before: Optional[str] = None
        page = min(limit, 100)
        while len(dates) < limit:
            params = {"limit": page}
            if before:
                params["before"] = before
            data = self._get("/releases", params).get("data", {})
            releases = data.get("releases", []) or []
            if not releases:
                break
            for r in releases:
                sd = r.get("sourceDate")
                if sd and sd not in dates:
                    dates.append(sd)
            before = releases[-1].get("sourceDate")
            if len(releases) < page:
                break
        return dates[:limit]

    # ---- chunk fetch with cache -----------------------------------------
    def _date_cache_path(self, source_date: str) -> Path:
        return self.cache_dir / f"chunks_{source_date}.json"

    def fetch_date(self, source_date: str, *, refresh: bool = False) -> List[dict]:
        """Fetch all chunk records for a date (paginated), cached on disk."""
        cache_path = self._date_cache_path(source_date)
        if cache_path.exists() and not refresh:
            try:
                return json.loads(cache_path.read_text())
            except Exception:  # noqa: BLE001
                pass

        records: List[dict] = []
        cursor: Optional[str] = None
        while True:
            params = {"sourceDate": source_date, "limit": 24}
            if cursor:
                params["cursor"] = cursor
            data = self._get("/chunks", params).get("data", {})
            batch = data.get("chunks", []) or []
            records.extend(batch)
            cursor = data.get("nextCursor")
            if not cursor or not batch:
                break
        cache_path.write_text(json.dumps(records))
        return records

    # ---- assembly --------------------------------------------------------
    def build_dataset(
        self,
        dates: Optional[Iterable[str]] = None,
        *,
        limit_dates: Optional[int] = None,
        refresh: bool = False,
    ) -> Dataset:
        if dates is None:
            all_dates = self.list_release_dates()
            if limit_dates:
                all_dates = all_dates[:limit_dates]
            dates = all_dates
        # CRITICAL: the validator projects every hand through payload_view before
        # sending it (sub-samples actions to 5-8, coarsens bet sizes onto a noisy
        # lattice, re-aliases seats). Training on the RAW benchmark hands is a
        # train/serve distribution skew that destroys live ranking. Project here
        # so offline == served. Disable only for A/B with POKER44_TRAIN_MINER_VISIBLE=0.
        project = os.getenv("POKER44_TRAIN_MINER_VISIBLE", "1").strip() not in ("0", "false", "False")
        _proj = None
        if project:
            from poker44.validator.payload_view import prepare_hand_for_miner as _proj

        ds = Dataset()
        for source_date in dates:
            records = self.fetch_date(source_date, refresh=refresh)
            for rec in records:
                groups = rec.get("chunks") or []
                labels = rec.get("groundTruth") or []
                chunk_id = str(rec.get("chunkId", ""))
                chunk_hash = str(rec.get("chunkHash", ""))
                split = str(rec.get("split", "") or "")
                for gi, group in enumerate(groups):
                    if gi >= len(labels):
                        break
                    hands = [_proj(h) for h in group] if _proj else group
                    ds.examples.append(
                        Example(
                            hands=hands,
                            label=int(labels[gi]),
                            source_date=source_date,
                            chunk_id=chunk_id,
                            chunk_hash=chunk_hash,
                            split=split,
                            group_index=gi,
                        )
                    )
        return ds


if __name__ == "__main__":
    client = BenchmarkClient()
    st = client.status()
    print("status:", json.dumps(st, indent=2)[:500])
    dates = client.list_release_dates()
    print(f"{len(dates)} release dates: {dates[0]} .. {dates[-1]}")
    ds = client.build_dataset(dates)
    print(f"examples: {len(ds)}  dates: {len(ds.dates)}  balance: {ds.label_balance()}")
