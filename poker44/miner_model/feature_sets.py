"""Feature-set dispatcher so models can be trained/served on different feature
representations and compared LIVE (the only validation that predicts live score).

  v1     -> features.group_feature_vector            (258-dim, first-order aggregates)
  v2     -> features_v2.group_feature_vector_v2       (34-dim, courage + consistency)
  combo  -> concat(v1, v2)
"""
from __future__ import annotations

from typing import List

from poker44.miner_model.features import group_feature_vector, feature_names
from poker44.miner_model.features_v2 import group_feature_vector_v2, feature_names_v2
from poker44.miner_model.features_v3 import group_feature_vector_v3, feature_names_v3

FEATURE_SETS = ("v1", "v2", "v3", "combo")


def vectorize(hands: List[dict], feature_set: str = "v1") -> List[float]:
    if feature_set == "v2":
        return group_feature_vector_v2(hands)
    if feature_set == "v3":  # table/group-size invariant
        return group_feature_vector_v3(hands)
    if feature_set == "combo":
        return list(group_feature_vector(hands)) + list(group_feature_vector_v2(hands))
    return group_feature_vector(hands)


def names(feature_set: str = "v1") -> List[str]:
    if feature_set == "v2":
        return feature_names_v2()
    if feature_set == "v3":
        return feature_names_v3()
    if feature_set == "combo":
        return list(feature_names()) + list(feature_names_v2())
    return feature_names()
