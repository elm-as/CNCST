"""Engineered mix features: water-cement and water-binder ratios, binder content, and log age."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.core.cncst_config import AGE_COLUMN, MIX_COLUMNS

RATIO_FEATURES: tuple[str, ...] = ("water_cement", "water_binder", "binder", "log_age")


def build_mix_features(specimens: pd.DataFrame) -> pd.DataFrame:
    """Raw quantities, age, and the ratios concrete engineers use."""
    binder = specimens["cement"] + specimens["slag"] + specimens["fly_ash"]
    extra = pd.DataFrame({
        "water_cement": specimens["water"] / specimens["cement"],
        "water_binder": specimens["water"] / binder,
        "binder": binder,
        "log_age": np.log(specimens[AGE_COLUMN]),
    }, index=specimens.index)
    return pd.concat([specimens[[*MIX_COLUMNS, AGE_COLUMN]], extra], axis=1)


def build_abrams_design(specimens: pd.DataFrame) -> pd.DataFrame:
    """Abrams law inputs: log strength is linear in the water-cement ratio and log age."""
    features = build_mix_features(specimens)
    return features[["water_cement", "log_age"]]
