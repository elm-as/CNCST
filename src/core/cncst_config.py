"""Frozen configuration dataclasses, column registry, and model names for CNCST."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

RAW_FILE: str = "concrete.csv"
MIX_COLUMNS: tuple[str, ...] = ("cement", "slag", "fly_ash", "water", "superplasticizer", "coarse_agg", "fine_agg")
AGE_COLUMN: str = "age_days"
TARGET: str = "strength_mpa"
MODEL_NAMES: tuple[str, ...] = ("Abrams law", "Ridge", "LightGBM", "LightGBM monotone")
PROTOCOLS: tuple[str, ...] = ("K-fold over rows", "Grouped K-fold over mixes")
# Ages held out to test extrapolation beyond the usual 28-day test.
LATE_AGE_DAYS: int = 56


@dataclass(frozen=True)
class CncstPathConfig:
    """Filesystem paths for the raw file, artifacts, and figures."""

    project_root: Path
    raw_dir: Path
    artifacts_dir: Path
    images_dir: Path
    results_json_path: Path


@dataclass(frozen=True)
class CncstModelConfig:
    """Cross-validation and model settings."""

    n_folds: int = 5
    n_repeats: int = 5
    ridge_alpha: float = 1.0
    lgbm_rounds: int = 600
    lgbm_learning_rate: float = 0.03
    lgbm_num_leaves: int = 15
    lgbm_min_child_samples: int = 10
    seed: int = 42


@dataclass(frozen=True)
class PlotThemeConfig:
    """Concrete palette."""

    page_bg: str = "#F7F8FA"
    surface_bg: str = "#FFFFFF"
    navy: str = "#1E293B"
    teal: str = "#0F766E"
    amber: str = "#B45309"
    crimson: str = "#B91C1C"
    slate: str = "#64748B"
    dpi: int = 300


@dataclass(frozen=True)
class CncstPipelineConfig:
    """Master immutable configuration for CNCST."""

    paths: CncstPathConfig
    model: CncstModelConfig
    theme: PlotThemeConfig

    @classmethod
    def create_default(cls, root_dir: Path) -> CncstPipelineConfig:
        """Build default frozen configuration anchored at project root."""
        root = root_dir.resolve()
        artifacts = root / "artifacts"
        paths = CncstPathConfig(project_root=root, raw_dir=root / "data" / "raw", artifacts_dir=artifacts,
                                images_dir=root / "images", results_json_path=artifacts / "results.json")
        return cls(paths=paths, model=CncstModelConfig(), theme=PlotThemeConfig())
