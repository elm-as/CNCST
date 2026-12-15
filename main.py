"""End-to-end CLI orchestrator for CNCST: mix audit, grouped validation, late-age extrapolation, and age curves."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.core.cncst_config import CncstPipelineConfig
from src.core.cncst_contracts import CncstEvaluationReport
from src.evaluation.strength_evaluation import build_cncst_evaluation_report
from src.ingestion.concrete_loader import load_concrete_records
from src.modeling.strength_models import GROUPED, LGBM, MONO, ROWS, run_late_age_holdout, run_protocols, trace_age_curves
from src.visualization.cncst_static_figures import FIGURE_FILES, render_cncst_figures


def _count_age_drops(curves: pd.DataFrame, model: str) -> int:
    """Number of steps where the predicted age curve goes down."""
    values = curves.loc[curves["model"] == model, "predicted"].to_numpy()
    return int((values[1:] < values[:-1] - 1e-6).sum())


def _primary_kpis(report: CncstEvaluationReport) -> dict:
    """Headline numbers quoted in the README and the hub."""
    scores = report.scores_df.set_index(["protocol", "model"])
    kpis = {f"{model}|{protocol}": round(float(scores.loc[(protocol, model), "rmse_mean"]), 3)
            for protocol, model in scores.index}
    late = report.late_age_df.set_index("model")
    kpis.update({f"late|{model}": round(float(late.loc[model, "rmse"]), 2) for model in late.index})
    kpis.update({
        "lgbm_grouped_r2": round(float(scores.loc[(GROUPED, LGBM), "r2_mean"]), 3),
        "lgbm_rows_r2": round(float(scores.loc[(ROWS, LGBM), "r2_mean"]), 3),
        "age_curve_drops_lgbm": _count_age_drops(report.age_curve_df, LGBM),
        "age_curve_drops_monotone": _count_age_drops(report.age_curve_df, MONO),
    })
    return kpis


def _records(table: pd.DataFrame) -> list[dict]:
    """JSON-ready rows with rounded floats."""
    return json.loads(table.round(4).to_json(orient="records"))


def execute_cncst_pipeline(root_dir: Path) -> dict:
    """Run the full pipeline, write results.json and figures, and return the results dictionary."""
    config = CncstPipelineConfig.create_default(root_dir)
    records = load_concrete_records(config.paths.raw_dir)
    specimens = records.specimens
    report = build_cncst_evaluation_report(run_protocols(specimens, config.model), run_late_age_holdout(specimens, config.model),
                                           trace_age_curves(specimens, config.model))
    results = {
        "dataset": {"specimens": len(specimens), "mixes": int(specimens["mix_id"].nunique()),
                    "strength_mpa_median": round(float(specimens["strength_mpa"].median()), 2)},
        "audit": _records(records.audit_df),
        "kpis": _primary_kpis(report),
        "scores": _records(report.scores_df),
        "late_age": _records(report.late_age_df),
    }
    config.paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    config.paths.results_json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    render_cncst_figures(report, config.paths.images_dir, config.theme)
    return results


if __name__ == "__main__":
    output = execute_cncst_pipeline(Path(__file__).parent)
    print(json.dumps({"dataset": output["dataset"], "audit": output["audit"], "kpis": output["kpis"]}, indent=2))
    print("Figures:", ", ".join(FIGURE_FILES))
