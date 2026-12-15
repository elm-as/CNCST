"""RMSE, MAE and R2 per protocol and model, and late-age extrapolation error."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.core.cncst_contracts import CncstEvaluationReport


def score_predictions(group: pd.DataFrame) -> pd.Series:
    """RMSE, MAE and R2 of one set of predictions."""
    error = group["predicted"] - group["observed"]
    total = float(((group["observed"] - group["observed"].mean()) ** 2).sum())
    return pd.Series({"rmse": float(np.sqrt((error ** 2).mean())), "mae": float(error.abs().mean()),
                      "r2": 1 - float((error ** 2).sum()) / total, "bias": float(error.mean())})


def build_score_table(predictions: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation over repeats of each metric."""
    per_repeat = predictions.groupby(["protocol", "model", "repeat"]).apply(score_predictions, include_groups=False).reset_index()
    table = per_repeat.groupby(["protocol", "model"])[["rmse", "mae", "r2"]].agg(["mean", "std"])
    table.columns = [f"{metric}_{stat}" for metric, stat in table.columns]
    return table.reset_index()


def build_late_age_table(late: pd.DataFrame) -> pd.DataFrame:
    """Error when predicting late strength from early tests of other mixes."""
    return late.groupby("model").apply(score_predictions, include_groups=False).reset_index()


def build_cncst_evaluation_report(predictions: pd.DataFrame, late: pd.DataFrame, curves: pd.DataFrame) -> CncstEvaluationReport:
    """Assemble the evaluation tables."""
    return CncstEvaluationReport(scores_df=build_score_table(predictions), late_age_df=build_late_age_table(late),
                                 age_curve_df=curves)
