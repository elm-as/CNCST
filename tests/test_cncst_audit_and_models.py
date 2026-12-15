"""Unit tests for CNCST mix identifiers, ratio features, grouped splits, and monotone age curves."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.core.cncst_config import CncstModelConfig
from src.core.cncst_contracts import CncstDataError
from src.evaluation.strength_evaluation import score_predictions
from src.features.mix_features import build_mix_features
from src.ingestion.concrete_loader import assign_mix_ids, load_concrete_records, read_concrete_csv
from src.modeling.strength_models import GROUPED, MONO, ROWS, protocol_splits, trace_age_curves

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
HAS_DATA = (RAW / "concrete.csv").exists()


def test_missing_file_raises() -> None:
    with pytest.raises(CncstDataError):
        read_concrete_csv(Path("nope.csv"))


def test_mix_ids_ignore_age() -> None:
    row = {"cement": 300, "slag": 0, "fly_ash": 0, "water": 180, "superplasticizer": 0, "coarse_agg": 1000, "fine_agg": 800}
    frame = pd.DataFrame([{**row, "age_days": 7}, {**row, "age_days": 28}, {**row, "cement": 350, "age_days": 28}])
    assert assign_mix_ids(frame)["mix_id"].tolist() == [0, 0, 1]


def test_ratio_features() -> None:
    frame = pd.DataFrame([{"cement": 200.0, "slag": 100.0, "fly_ash": 0.0, "water": 150.0, "superplasticizer": 0.0,
                           "coarse_agg": 1000.0, "fine_agg": 800.0, "age_days": 28}])
    features = build_mix_features(frame).iloc[0]
    assert features["water_cement"] == pytest.approx(0.75)
    assert features["water_binder"] == pytest.approx(0.5)
    assert features["log_age"] == pytest.approx(np.log(28))


def test_score_predictions() -> None:
    scores = score_predictions(pd.DataFrame({"observed": [10.0, 20.0], "predicted": [12.0, 18.0]}))
    assert scores["rmse"] == pytest.approx(2.0) and scores["bias"] == pytest.approx(0.0)


@pytest.mark.skipif(not HAS_DATA, reason="raw file not present")
def test_real_file_counts() -> None:
    specimens = load_concrete_records(RAW).specimens
    assert len(specimens) == 1030 and specimens["mix_id"].nunique() == 428


@pytest.mark.skipif(not HAS_DATA, reason="raw file not present")
def test_grouped_splits_never_share_a_mix() -> None:
    specimens = load_concrete_records(RAW).specimens
    for train, test in protocol_splits(specimens, GROUPED, 0):
        assert not set(specimens["mix_id"].iloc[train]) & set(specimens["mix_id"].iloc[test])
    shared = sum(len(set(specimens["mix_id"].iloc[tr]) & set(specimens["mix_id"].iloc[te]))
                 for tr, te in protocol_splits(specimens, ROWS, 0))
    assert shared > 0


@pytest.mark.skipif(not HAS_DATA, reason="raw file not present")
def test_monotone_model_never_loses_strength_with_age() -> None:
    curves = trace_age_curves(load_concrete_records(RAW).specimens, CncstModelConfig(lgbm_rounds=100))
    values = curves.loc[curves["model"] == MONO, "predicted"].to_numpy()
    assert (np.diff(values) >= -1e-9).all()
