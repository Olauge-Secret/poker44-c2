# poker44-miner

Open-source miner for Bittensor **subnet 126 (Poker44)** — online poker bot detection.

This miner scores groups of poker hands and returns, per group, a probability that the
acting player is a **bot** rather than a human. It builds on the public Poker44 reference
miner with a supervised model trained on the official public benchmark.

## Model

`poker44-green-ensemble` (`v1-projected-2026.06`) — a soft-voting ensemble of
`RandomForest + ExtraTrees + HistGradientBoosting` over per-hand-group behavioral
features (action-type rates, aggression/passivity, bet-size-vs-pot ratios,
pot-odds discipline, cross-hand consistency).

Key design point: the validator projects every served hand through its `payload_view`
(action sub-sampling, bet-size coarsening, seat re-aliasing, hole-card/board nulling)
before scoring. We therefore train on **payload_view-projected** hands so the training
distribution matches what is served at inference. See [MODEL_CARD.md](MODEL_CARD.md).

## Layout

- `neurons/miner.py` — axon/miner entrypoint.
- `poker44/miner_model/` — features (`features*.py`, `feature_sets.py`), dataset
  loader (`dataset.py`), training (`train.py`), inference (`predict.py`).
- `poker44/validator/` — reference validator code, incl. `payload_view.py`.
- `manifest.json` — model manifest.

## Reproduce

```bash
python -m pip install -r requirements.txt
POKER44_TRAIN_MINER_VISIBLE=1 python -m poker44.miner_model.train --variant ensemble --features v1
```

## License

MIT — see [LICENSE](LICENSE).
