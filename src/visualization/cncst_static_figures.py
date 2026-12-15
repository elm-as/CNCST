"""Static 300 DPI figures: error by protocol, late-age extrapolation, and age curves of the median mix."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.core.cncst_config import MODEL_NAMES, PROTOCOLS, PlotThemeConfig
from src.core.cncst_contracts import CncstEvaluationReport

FIGURE_FILES: tuple[str, ...] = ("cncst_rmse_by_protocol.png", "cncst_late_age_error.png", "cncst_age_curves.png")


def _style_axis(axis, theme: PlotThemeConfig) -> None:
    """Shared axis styling."""
    axis.set_facecolor(theme.surface_bg)
    axis.grid(axis="y", color="#E2E8F0", linewidth=0.8)
    axis.spines[["top", "right"]].set_visible(False)


def plot_rmse_by_protocol(report: CncstEvaluationReport, theme: PlotThemeConfig) -> plt.Figure:
    """RMSE of each model with row folds and with mix-grouped folds."""
    fig, axis = plt.subplots(figsize=(9, 4.8), facecolor=theme.page_bg)
    for offset, (protocol, color) in zip((-0.2, 0.2), zip(PROTOCOLS, (theme.slate, theme.navy))):
        part = report.scores_df[report.scores_df["protocol"] == protocol].set_index("model").loc[list(MODEL_NAMES)]
        bars = axis.bar([i + offset for i in range(len(MODEL_NAMES))], part["rmse_mean"], width=0.38, yerr=part["rmse_std"],
                        color=color, label=protocol, capsize=3)
        axis.bar_label(bars, fmt="%.2f", fontsize=8, padding=3)
    axis.set_xticks(range(len(MODEL_NAMES)), MODEL_NAMES)
    axis.set_ylabel("RMSE (MPa)")
    axis.set_title("Shuffling specimens hides how well a model knows a new mix", loc="left", fontweight="bold", color=theme.navy)
    axis.legend(frameon=False, loc="upper right")
    _style_axis(axis, theme)
    return fig


def plot_late_age_error(report: CncstEvaluationReport, theme: PlotThemeConfig) -> plt.Figure:
    """RMSE and bias when predicting 56-365 day strength from early tests only."""
    table = report.late_age_df.set_index("model").loc[list(MODEL_NAMES)]
    fig, axis = plt.subplots(figsize=(9, 4.8), facecolor=theme.page_bg)
    x = range(len(MODEL_NAMES))
    bars = axis.bar([i - 0.2 for i in x], table["rmse"], width=0.38, color=theme.navy, label="RMSE")
    axis.bar_label(bars, fmt="%.1f", fontsize=8, padding=3)
    bars = axis.bar([i + 0.2 for i in x], table["bias"], width=0.38, color=theme.crimson, label="Mean bias (predicted - observed)")
    axis.bar_label(bars, fmt="%.1f", fontsize=8, padding=3)
    axis.axhline(0, color=theme.slate, linewidth=0.8)
    axis.set_xticks(list(x), MODEL_NAMES)
    axis.set_ylabel("MPa")
    axis.set_title("Trained up to 28 days, tested at 56 to 365 days", loc="left", fontweight="bold", color=theme.navy)
    axis.legend(frameon=False, loc="upper right")
    _style_axis(axis, theme)
    return fig


def plot_age_curves(report: CncstEvaluationReport, theme: PlotThemeConfig) -> plt.Figure:
    """Predicted strength gain with age for the median mix."""
    fig, axis = plt.subplots(figsize=(9, 4.8), facecolor=theme.page_bg)
    colors = dict(zip(MODEL_NAMES, (theme.amber, theme.slate, theme.crimson, theme.teal)))
    for name in MODEL_NAMES:
        part = report.age_curve_df[report.age_curve_df["model"] == name]
        axis.plot(part["age_days"], part["predicted"], linewidth=2.2, color=colors[name], label=name)
    axis.set_xscale("log")
    axis.set_xticks([1, 3, 7, 28, 90, 365], ["1", "3", "7", "28", "90", "365"])
    axis.set_xlabel("Age at test (days, log scale)")
    axis.set_ylabel("Predicted strength (MPa)")
    axis.set_title("Median mix: does the model let concrete get weaker with age?", loc="left", fontweight="bold", color=theme.navy)
    axis.legend(frameon=False, loc="lower right")
    _style_axis(axis, theme)
    return fig


def render_cncst_figures(report: CncstEvaluationReport, images_dir: Path, theme: PlotThemeConfig) -> list[Path]:
    """Write the three figures and return their paths."""
    images_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, builder in zip(FIGURE_FILES, (plot_rmse_by_protocol, plot_late_age_error, plot_age_curves)):
        fig = builder(report, theme)
        fig.tight_layout()
        fig.savefig(images_dir / name, dpi=theme.dpi, facecolor=fig.get_facecolor())
        plt.close(fig)
        paths.append(images_dir / name)
    return paths
