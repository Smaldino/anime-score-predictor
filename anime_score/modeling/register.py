"""Register the final model in the MLflow Model Registry, with a version number.

Run once per chosen model, AFTER `final_test` (requirements PR-1 and PR-2 are checked on
the test years before registering; docs/requirements.md, Section 4). It:

1. checks reports/final_test.json: it must measure THIS model file (same fingerprint)
   and pass PR-1 and PR-2 on the test years, otherwise nothing is registered;
2. finds the MLflow run that produced this model: same settings (params.yaml) and same
   training data fingerprint (models/model_info.json); the latest one if several;
3. registers that run's model as a new version of "anime-score-predictor", attaches
   the validation and test results, and points the alias "champion" at it.

The API (Milestone 4) will load the version the "champion" alias points to, so
promoting a new model, or rolling back to an older one, means moving the alias, not
changing code (model versioning, theory 2A.17).

Usage:
    python -m anime_score.modeling.register
"""

from __future__ import annotations

import json
from pathlib import Path

from loguru import logger
import typer
import yaml

from anime_score.config import MODELS_DIR, PROJ_ROOT, REPORTS_DIR
from anime_score.modeling.train import file_md5
from anime_score.tracking import EXPERIMENT_NAME, flatten, tracking_uri

app = typer.Typer(add_completion=False)

REGISTERED_NAME = "anime-score-predictor"
CHAMPION_ALIAS = "champion"


def check_final_test(final_test_path: Path, model_path: Path) -> dict[str, object]:
    """The test-year result of THIS model; stop if missing, stale or failing."""
    if not final_test_path.exists():
        raise typer.BadParameter(
            f"{final_test_path} not found: run `python -m anime_score.modeling.final_test` first"
        )
    report = json.loads(final_test_path.read_text(encoding="utf-8"))
    if report.get("model_md5") != file_md5(model_path):
        raise typer.BadParameter(
            "final_test.json measured a different model file: the current model has not "
            "been through the final test"
        )
    test = report["test"]
    if not (test.get("pr1_pass") and test.get("pr2_pass")):
        raise typer.BadParameter(
            f"the model fails the deployment rule on the test years (PR-1 {test.get('pr1_pass')},"
            f" PR-2 {test.get('pr2_pass')}): not registered. Record it in docs/experiments.md."
        )
    return test


def find_run(client: object, params: dict, train_md5: str) -> object:
    """The latest finished MLflow run with these settings and this training data."""
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        raise typer.BadParameter(f"no MLflow experiment {EXPERIMENT_NAME!r}: run `dvc repro`")
    wanted = {key: str(value) for key, value in flatten(params).items()}
    runs = client.search_runs(
        [experiment.experiment_id],
        filter_string=f"tags.`data.train_md5` = '{train_md5}' and attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
    )
    for run in runs:
        if all(run.data.params.get(key) == value for key, value in wanted.items()):
            return run
    raise typer.BadParameter(
        "no MLflow run matches the current params.yaml and training data: "
        "run `uv run dvc repro --force -s evaluate` to log it, then try again"
    )


@app.command()
def main(
    model_path: Path = MODELS_DIR / "model.joblib",
    info_path: Path = MODELS_DIR / "model_info.json",
    params_path: Path = PROJ_ROOT / "params.yaml",
    final_test_path: Path = REPORTS_DIR / "final_test.json",
) -> None:
    """Register the current, final-tested model and make it the champion."""
    # Imported here: MLflow is a development tool and is not needed by the API.
    import mlflow
    from mlflow import MlflowClient

    if not model_path.exists():
        raise typer.BadParameter(f"model not found: {model_path} (run `dvc repro`)")
    test = check_final_test(final_test_path, model_path)
    info = json.loads(info_path.read_text(encoding="utf-8"))
    params = yaml.safe_load(params_path.read_text(encoding="utf-8"))

    mlflow.set_tracking_uri(tracking_uri())
    client = MlflowClient()
    run = find_run(client, params, info["training_data"]["md5"])
    logger.info(f"Model produced by MLflow run {run.info.run_id} ({run.info.run_name})")

    version = mlflow.register_model(f"runs:/{run.info.run_id}/model", REGISTERED_NAME)
    tags = {
        "model": info["model"],
        "git.commit": run.data.tags.get("git.commit", "unknown"),
        "model_md5": file_md5(model_path),
        "validation_mae": str(run.data.metrics.get("mae")),
        "test_mae": str(test["mae"]),
        "test_improvement_vs_train_mean": str(test["improvement_vs_train_mean"]),
        "test_top_tier_recall": str(test["top_tier_recall"]),
    }
    for key, value in tags.items():
        client.set_model_version_tag(REGISTERED_NAME, version.version, key, value)
    client.update_model_version(
        REGISTERED_NAME,
        version.version,
        description=(
            f"{info['model']} chosen on the 2021-2022 validation years (decision 26); "
            f"test MAE {test['mae']} on 2023-2025."
        ),
    )
    client.set_registered_model_alias(REGISTERED_NAME, CHAMPION_ALIAS, version.version)
    logger.success(
        f"Registered {REGISTERED_NAME} version {version.version} and set alias "
        f"'{CHAMPION_ALIAS}' -> load it with models:/{REGISTERED_NAME}@{CHAMPION_ALIAS}"
    )


if __name__ == "__main__":
    app()
