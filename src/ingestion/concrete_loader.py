"""Concrete ingestion: schema checks, mix identifiers, and replicate audit."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.core.cncst_config import AGE_COLUMN, MIX_COLUMNS, RAW_FILE, TARGET
from src.core.cncst_contracts import CncstDataError, ConcreteRecords

SOURCE_HINT = "UCI 'Concrete Compressive Strength' (id 165), Concrete_Data.xls saved as concrete.csv."


def read_concrete_csv(path: Path) -> pd.DataFrame:
    """Read the specimen table and check its columns and ranges."""
    if not path.exists():
        raise CncstDataError(f"Missing {path.name}. Source: {SOURCE_HINT}")
    frame = pd.read_csv(path)
    expected = [*MIX_COLUMNS, AGE_COLUMN, TARGET]
    if list(frame.columns) != expected:
        raise CncstDataError(f"Unexpected columns in {path.name}: {list(frame.columns)}")
    if (frame[expected] < 0).any().any() or frame[TARGET].le(0).any():
        raise CncstDataError("Negative quantities or non-positive strength")
    return frame


def assign_mix_ids(frame: pd.DataFrame) -> pd.DataFrame:
    """Specimens with the same seven quantities share one mix, whatever their age."""
    return frame.assign(mix_id=frame.groupby(list(MIX_COLUMNS), sort=False).ngroup())


def audit_specimens(specimens: pd.DataFrame) -> pd.DataFrame:
    """Replicates, mixes tested at several ages, and age coverage."""
    ages_per_mix = specimens.groupby("mix_id")[AGE_COLUMN].nunique()
    rows = [
        {"check": "Specimens", "count": len(specimens), "action": "kept"},
        {"check": "Distinct mixes", "count": int(specimens["mix_id"].nunique()), "action": "used as CV groups"},
        {"check": "Exact duplicate rows (same mix, age and strength)", "count": int(specimens.duplicated().sum()),
         "action": "kept as replicates, same group"},
        {"check": "Specimens sharing their mix with another row", "count": int(specimens["mix_id"].duplicated(keep=False).sum()),
         "action": "grouped so a mix is never in train and test"},
        {"check": "Mixes tested at 2 ages or more", "count": int((ages_per_mix > 1).sum()), "action": "grouped"},
        {"check": "Specimens tested at 28 days", "count": int((specimens[AGE_COLUMN] == 28).sum()), "action": "reference age"},
        {"check": "Specimens older than 90 days", "count": int((specimens[AGE_COLUMN] > 90).sum()), "action": "kept, sparse"},
    ]
    return pd.DataFrame(rows)


def load_concrete_records(raw_dir: Path) -> ConcreteRecords:
    """Read, identify mixes, and audit."""
    specimens = assign_mix_ids(read_concrete_csv(raw_dir / RAW_FILE))
    return ConcreteRecords(specimens=specimens, audit_df=audit_specimens(specimens))
