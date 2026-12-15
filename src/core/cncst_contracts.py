"""Immutable domain contracts and custom exception for CNCST."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


class CncstDataError(ValueError):
    """Raised when the raw file is missing or fails schema checks."""


@dataclass(frozen=True)
class ConcreteRecords:
    """Specimens with a mix identifier, and the audit table."""

    specimens: pd.DataFrame
    audit_df: pd.DataFrame


@dataclass(frozen=True)
class CncstEvaluationReport:
    """Error per protocol and model, late-age extrapolation, and age curves of a reference mix."""

    scores_df: pd.DataFrame
    late_age_df: pd.DataFrame
    age_curve_df: pd.DataFrame
