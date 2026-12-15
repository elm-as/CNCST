"""Abrams law, ridge, LightGBM and monotone LightGBM under row and mix-grouped repeated K-fold."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.core.cncst_config import AGE_COLUMN, MODEL_NAMES, PROTOCOLS, TARGET, CncstModelConfig
from src.features.mix_features import build_abrams_design, build_mix_features

ABRAMS, RIDGE, LGBM, MONO = MODEL_NAMES
ROWS, GROUPED = PROTOCOLS
# Strength rises with cement and age and falls with water, at fixed other quantities.
MONOTONE_SIGNS: dict[str, int] = {"cement": 1, "water": -1, AGE_COLUMN: 1, "log_age": 1, "water_cement": -1, "water_binder": -1}


def _lgbm(config: CncstModelConfig, constraints: list[int] | None) -> lgb.LGBMRegressor:
    """LightGBM regressor with optional monotone constraints."""
    return lgb.LGBMRegressor(
        n_estimators=config.lgbm_rounds, learning_rate=config.lgbm_learning_rate, num_leaves=config.lgbm_num_leaves,
        min_child_samples=config.lgbm_min_child_samples, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        monotone_constraints=constraints, random_state=config.seed, verbose=-1, n_jobs=1,
    )


def build_models(columns: list[str], config: CncstModelConfig) -> dict:
    """Fresh, unfitted models keyed by name; Abrams law works on its own two-column design."""
    signs = [MONOTONE_SIGNS.get(c, 0) for c in columns]
    return {
        ABRAMS: TransformedTargetRegressor(LinearRegression(), func=np.log, inverse_func=np.exp),
        RIDGE: make_pipeline(StandardScaler(), Ridge(alpha=config.ridge_alpha)),
        LGBM: _lgbm(config, None),
        MONO: _lgbm(config, signs),
    }


def fit_predict_all(train: pd.DataFrame, test: pd.DataFrame, config: CncstModelConfig) -> dict[str, np.ndarray]:
    """Fit every model on train specimens and predict test specimens."""
    x_train, x_test = build_mix_features(train), build_mix_features(test)
    predictions = {}
    for name, model in build_models(list(x_train.columns), config).items():
        if name == ABRAMS:
            model.fit(build_abrams_design(train), train[TARGET])
            predictions[name] = model.predict(build_abrams_design(test))
            continue
        predictions[name] = model.fit(x_train, train[TARGET]).predict(x_test)
    return predictions


def protocol_splits(specimens: pd.DataFrame, protocol: str, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Shuffled folds over rows, or folds that keep every specimen of a mix together."""
    n_folds = CncstModelConfig().n_folds
    if protocol == ROWS:
        return list(KFold(n_folds, shuffle=True, random_state=seed).split(specimens))
    groups = specimens["mix_id"].to_numpy()
    shuffled = np.random.default_rng(seed).permutation(np.unique(groups))
    relabel = pd.Series(np.arange(len(shuffled)), index=shuffled)
    return list(GroupKFold(n_folds).split(specimens, groups=relabel.loc[groups].to_numpy()))


def run_protocols(specimens: pd.DataFrame, config: CncstModelConfig) -> pd.DataFrame:
    """Out-of-fold predictions of every model for each protocol and repeat, in long format."""
    parts = []
    for protocol in PROTOCOLS:
        for repeat in range(config.n_repeats):
            for train_idx, test_idx in protocol_splits(specimens, protocol, config.seed + repeat):
                test = specimens.iloc[test_idx]
                predictions = fit_predict_all(specimens.iloc[train_idx], test, config)
                parts += [pd.DataFrame({"protocol": protocol, "repeat": repeat, "model": name, "row": test_idx,
                                        "observed": test[TARGET].to_numpy(), "predicted": values})
                          for name, values in predictions.items()]
    return pd.concat(parts, ignore_index=True)


def run_late_age_holdout(specimens: pd.DataFrame, config: CncstModelConfig) -> pd.DataFrame:
    """Train on ages up to 28 days of mixes never tested later, predict every specimen older than 56 days."""
    late_mixes = specimens.loc[specimens[AGE_COLUMN] >= 56, "mix_id"].unique()
    test = specimens[specimens["mix_id"].isin(late_mixes) & (specimens[AGE_COLUMN] >= 56)]
    train = specimens[~specimens["mix_id"].isin(late_mixes) & (specimens[AGE_COLUMN] <= 28)]
    predictions = fit_predict_all(train, test, config)
    return pd.concat([pd.DataFrame({"model": name, "age_days": test[AGE_COLUMN].to_numpy(),
                                    "observed": test[TARGET].to_numpy(), "predicted": values})
                      for name, values in predictions.items()], ignore_index=True)


def trace_age_curves(specimens: pd.DataFrame, config: CncstModelConfig) -> pd.DataFrame:
    """Predicted strength from 1 to 365 days for the median mix, models fitted on all specimens."""
    ages = np.unique(np.geomspace(1, 365, 60).round().astype(int))
    reference = specimens.drop(columns=[AGE_COLUMN]).median(numeric_only=True).to_frame().T
    grid = reference.loc[reference.index.repeat(len(ages))].reset_index(drop=True).assign(**{AGE_COLUMN: ages})
    predictions = fit_predict_all(specimens, grid, config)
    return pd.concat([pd.DataFrame({"model": name, "age_days": ages, "predicted": values})
                      for name, values in predictions.items()], ignore_index=True)
