# Model Card — poker44-green-ensemble

- **Model name:** poker44-green-ensemble
- **Version:** v1-projected-2026.06
- **Task:** Per-group binary classification — probability the acting player is a bot.
- **Architecture:** Soft-voting ensemble of scikit-learn `RandomForestClassifier`,
  `ExtraTreesClassifier`, and `HistGradientBoostingClassifier`.
- **Features:** Behavioral, per hand-group (see `poker44/miner_model/features.py`):
  action-type frequencies, aggression/passivity rates, bet-size-as-fraction-of-pot
  statistics, pot-odds discipline, and cross-hand consistency/self-similarity.
- **Inference:** local (`poker44/miner_model/predict.py`).

## Training data

Trained **exclusively** on the public Poker44 benchmark, retrieved from
`https://api.poker44.net/api/v1/benchmark`. Hands are projected through the validator's
`payload_view` (`poker44/validator/payload_view.py`) prior to feature extraction so the
training distribution matches the served distribution (action sub-sampling, bet-size
coarsening, seat re-aliasing, hole-card/board nulling).

## Evaluation

Leave-one-date-out cross-validation on the projected benchmark:
**average precision (AP) ≈ 0.875**, AUC ≈ 0.847.

## Data & privacy attestation

We attest that **no private player data, no data outside the official Poker44 benchmark,
and no personally identifying information** were used to train or operate this model.

## License

MIT.
