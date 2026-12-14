"""The real exam: measure the FINAL model on the test years (2023-2025), once.

Deliberately not a DVC stage (decision 23). If the test years were in the pipeline,
every run would show the test result, and picking models by it would reward luck
(theory 3A.9, 3A.11). Run it only after the model has been chosen on the validation
years. It refuses to run a second time unless --force is given, and it records which
model file it measured, so the result can be traced back (2A.17).

Writes reports/final_test.json (commit it to Git).

Usage:
    python -m anime_score.modeling.final_test
"""

from __future__ import annotations

from datetime import UTC, datetime
import json
from pathlib import Path

from loguru import logger
import typer
import yaml

from anime_score.config import MODELS_DIR, PROCESSED_DATA_DIR, PROJ_ROOT, REPORTS_DIR
from anime_score.modeling.evaluate import log_summary, score_split
from anime_score.modeling.train import file_md5

app = typer.Typer(add_completion=False)


def read_evaluate_params(params_path: Path) -> dict[str, object]:
    """Use exactly the settings of the validation run (params.yaml, `evaluate`)."""
    params = yaml.safe_load(params_path.read_text(encoding="utf-8"))
    return params["evaluate"]


@app.command()
def main(
    model_path: Path = MODELS_DIR / "model.joblib",
    train_path: Path = PROCESSED_DATA_DIR / "train.csv",
    test_path: Path = PROCESSED_DATA_DIR / "test.csv",
    output_path: Path = REPORTS_DIR / "final_test.json",
    params_path: Path = PROJ_ROOT / "params.yaml",
    force: bool = typer.Option(False, help="Run again although a final result exists."),
) -> None:
    """Measure the final model on the test years and save the result."""
    if output_path.exists() and not force:
        raise typer.BadParameter(
            f"{output_path} already exists: the test years have been used. "
            "Use --force only if you have a reason, and write it in docs/experiments.md."
        )
    settings = read_evaluate_params(params_path)
    result = score_split(
        model_path,
        train_path,
        test_path,
        int(settings["recent_from_year"]),
        int(settings["min_season_size"]),
        float(settings["min_improvement"]),
    )
    log_summary("TEST", result)

    report = {
        "test": result,
        "model_md5": file_md5(model_path),
        "test_data_md5": file_md5(test_path),
        "measured_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # LF line endings on every OS: DVC fingerprints files byte by byte (see .gitattributes).
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
    logger.success(f"Wrote {output_path}")


if __name__ == "__main__":
    app()
