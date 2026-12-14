"""Measure the trained model on the validation years (2021-2022).

This is the "practice exam": run on every `dvc repro`, it is where models and settings
are compared (decision 18). The test years are never read here; they are used once, by
`final_test.py`.

Writes:
    reports/metrics.json             headline numbers (a DVC metrics file:
                                     `dvc metrics show`, `dvc metrics diff`)
    reports/validation_groups.json   MAE per group of types (PR-2)
    reports/validation_seasons.json  top-tier recall season by season (PR-3)

It then records the run in the MLflow logbook (anime_score/tracking.py): settings,
metrics, model and where they came from, so every experiment can be compared later.

Usage:
    python -m anime_score.modeling.evaluate --recent-from-year 2018 \
        --min-season-size 30 --min-improvement 0.15
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
from loguru import logger
import pandas as pd
import typer
import yaml

from anime_score.config import MODELS_DIR, PROCESSED_DATA_DIR, PROJ_ROOT, REPORTS_DIR
from anime_score.evaluation import evaluate_predictions
from anime_score.features import NUMERIC_COLUMNS, select_features
from anime_score.tracking import log_run

app = typer.Typer(add_completion=False)


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise typer.BadParameter(f"file not found: {path} (run `dvc repro`)")
    return pd.read_csv(path)


def score_split(
    model_path: Path,
    train_path: Path,
    eval_path: Path,
    recent_from_year: int,
    min_season_size: int,
    min_improvement: float,
) -> dict[str, object]:
    """Load the model and the data, predict, and compute every requirement's numbers."""
    if not model_path.exists():
        raise typer.BadParameter(f"model not found: {model_path} (run `dvc repro`)")
    model = joblib.load(model_path)
    train = load_csv(train_path)
    frame = load_csv(eval_path)
    predictions = model.predict(select_features(frame))
    return evaluate_predictions(
        train, frame, predictions, recent_from_year, min_season_size, min_improvement
    )


def log_summary(name: str, result: dict[str, object]) -> None:
    logger.info(
        f"{name}: MAE {result['mae']} | training mean {result['baseline_train_mean_mae']}"
        f" | recent type mean {result['baseline_recent_type_mae']}"
        f" | improvement {result['improvement_vs_train_mean']:.1%}"
    )
    logger.info(
        f"PR-1 {'pass' if result['pr1_pass'] else 'FAIL'} | "
        f"PR-2 {'pass' if result['pr2_pass'] else 'FAIL'} | "
        f"top-tier recall {result['top_tier_recall']} over {result['seasons_counted']} seasons"
    )


@app.command()
def main(
    model_path: Path = MODELS_DIR / "model.joblib",
    info_path: Path = MODELS_DIR / "model_info.json",
    params_path: Path = PROJ_ROOT / "params.yaml",
    train_path: Path = PROCESSED_DATA_DIR / "train.csv",
    validation_path: Path = PROCESSED_DATA_DIR / "validation.csv",
    metrics_path: Path = REPORTS_DIR / "metrics.json",
    groups_path: Path = REPORTS_DIR / "validation_groups.json",
    seasons_path: Path = REPORTS_DIR / "validation_seasons.json",
    recent_from_year: int = typer.Option(2018, help="First year of the recent baseline."),
    min_season_size: int = typer.Option(30, min=1, help="Smallest season counted in PR-3."),
    min_improvement: float = typer.Option(0.15, help="PR-1: required gain over the mean."),
) -> None:
    """Write the validation metrics."""
    result = score_split(
        model_path,
        train_path,
        validation_path,
        recent_from_year,
        min_season_size,
        min_improvement,
    )
    log_summary("validation", result)
    # Details go in their own files, so `dvc metrics show` stays one readable line.
    seasons = result.pop("seasons")
    groups = result.pop("groups")

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    # LF line endings on every OS: DVC fingerprints files byte by byte (see .gitattributes).
    metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8", newline="\n")
    groups_path.write_text(json.dumps(groups, indent=2), encoding="utf-8", newline="\n")
    seasons_path.write_text(json.dumps(seasons, indent=2), encoding="utf-8", newline="\n")
    logger.success(f"Wrote {metrics_path}, {groups_path} and {seasons_path}")

    log_run(
        model_path=model_path,
        info_path=info_path,
        params=yaml.safe_load(params_path.read_text(encoding="utf-8")),
        result=result,
        groups=groups,
        report_paths=[metrics_path, groups_path, seasons_path],
        # A few real rows: MLflow stores them to describe the model's expected input.
        # Numbers as decimals: a new announcement may have no episode count (a gap).
        input_example=select_features(load_csv(validation_path).head(5)).astype(
            {column: "float64" for column in NUMERIC_COLUMNS}
        ),
    )


if __name__ == "__main__":
    app()
