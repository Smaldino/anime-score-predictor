"""Record every evaluated model in the MLflow logbook (experiment tracking, theory 2B).

Called at the end of the `evaluate` stage, so each `dvc repro` or `dvc exp run` that
retrains the model leaves one MLflow run with:

    parameters   every setting of params.yaml (flattened: "train.ridge_alpha", ...)
    metrics      the validation numbers of metrics.json, per group too (PR-1 to PR-3);
                 pass/fail flags are logged as 1/0
    tags         Git commit and branch, uncommitted code changes, DVC experiment name, data
                 fingerprints: enough to trace the run back to its code and data (2A.17)
    artifacts    the model (MLflow sklearn format, ready for the Model Registry), its
                 description (model_info.json) and the detailed validation reports

Where the logbook lives (decision 24):

    MLFLOW_TRACKING_URI set (in .env or the shell)   that server, e.g. a hosted MLflow
    not set                                           local file mlflow.db in the project
                                                      folder, models in mlruns/ (not in Git)

Set ANIME_SCORE_MLFLOW=off to skip logging, e.g. in a CI job without a logbook.
"""

from __future__ import annotations

from collections.abc import Mapping
import json
import os
from pathlib import Path
import subprocess

from loguru import logger
import pandas as pd

from anime_score.config import PROJ_ROOT

EXPERIMENT_NAME = "anime-score-predictor"
LOCAL_DB = PROJ_ROOT / "mlflow.db"
LOCAL_ARTIFACTS = PROJ_ROOT / "mlruns"
DISABLE_VARIABLE = "ANIME_SCORE_MLFLOW"
CODE_PATHS = ("anime_score", "dvc.yaml", "pyproject.toml", "uv.lock")


def tracking_enabled() -> bool:
    """False when ANIME_SCORE_MLFLOW is "off", "0" or "false"."""
    return os.getenv(DISABLE_VARIABLE, "on").strip().lower() not in {"off", "0", "false"}


def tracking_uri() -> str:
    """The logbook address: MLFLOW_TRACKING_URI if set, else the local SQLite file."""
    # as_posix(): "sqlite:///C:/Users/..." also works on Windows (backslashes would not).
    return os.getenv("MLFLOW_TRACKING_URI") or f"sqlite:///{LOCAL_DB.as_posix()}"


def flatten(values: Mapping[str, object], prefix: str = "") -> dict[str, object]:
    """{"train": {"model": "ridge"}} -> {"train.model": "ridge"}."""
    flat: dict[str, object] = {}
    for key, value in values.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            flat.update(flatten(value, f"{name}."))
        else:
            flat[name] = value
    return flat


def numeric_metrics(result: Mapping[str, object], groups: Mapping[str, Mapping]) -> dict:
    """Numbers MLflow can chart: booleans become 1/0, text and None are skipped."""
    metrics: dict[str, float] = {}
    for key, value in result.items():
        if isinstance(value, bool | int | float):
            metrics[key] = float(value)
    for group, numbers in groups.items():
        # MLflow names allow letters, digits, _ - . / and spaces; "&" is not allowed.
        safe = group.replace(" & ", "_and_").replace(" ", "_")
        for key, value in numbers.items():
            if isinstance(value, bool | int | float):
                metrics[f"group.{safe}.{key}"] = float(value)
    return metrics


def git_tags() -> dict[str, str]:
    """Commit, branch, and whether the code differs from that commit.

    Only code and pipeline files are checked: the pipeline's own outputs (dvc.lock,
    reports/) always change during a run, and `dvc exp run -S` changes params.yaml on
    purpose (the parameters are logged anyway).
    """

    def git(*args: str) -> str:
        try:
            done = subprocess.run(
                ["git", *args],
                cwd=PROJ_ROOT,
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return ""
        return done.stdout.strip() if done.returncode == 0 else ""

    return {
        "git.commit": git("rev-parse", "HEAD") or "unknown",
        "git.branch": git("rev-parse", "--abbrev-ref", "HEAD") or "unknown",
        # "true" means the run used code that no commit contains yet.
        "git.uncommitted_code": str(bool(git("status", "--porcelain", "--", *CODE_PATHS))).lower(),
    }


def log_run(
    *,
    model_path: Path,
    info_path: Path,
    params: Mapping[str, object],
    result: Mapping[str, object],
    groups: Mapping[str, Mapping],
    report_paths: list[Path],
    input_example: pd.DataFrame,
) -> str | None:
    """Create one MLflow run for the evaluated model; return its id (None if skipped)."""
    if not tracking_enabled():
        logger.info(f"MLflow logging skipped ({DISABLE_VARIABLE} is off)")
        return None

    # Imported here: MLflow is a development tool and is not needed by the API.
    import joblib
    import mlflow
    import mlflow.sklearn

    mlflow.set_tracking_uri(tracking_uri())
    if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
        location = None if os.getenv("MLFLOW_TRACKING_URI") else LOCAL_ARTIFACTS.as_uri()
        mlflow.create_experiment(EXPERIMENT_NAME, artifact_location=location)
    mlflow.set_experiment(EXPERIMENT_NAME)

    info = json.loads(info_path.read_text(encoding="utf-8"))
    experiment_name = os.getenv("DVC_EXP_NAME", "")
    run_name = experiment_name or f"{info['model']}-{info['trained_at']}"
    tags = {
        **git_tags(),
        "model": str(info["model"]),
        "data.train_md5": str(info["training_data"]["md5"]),
        "dvc.experiment": experiment_name or "none",
    }

    with mlflow.start_run(run_name=run_name, tags=tags) as run:
        mlflow.log_params({k: str(v) for k, v in flatten(params).items()})
        mlflow.log_metrics(numeric_metrics(result, groups))
        mlflow.log_artifact(str(info_path))
        for path in report_paths:
            mlflow.log_artifact(str(path), artifact_path="reports")
        mlflow.sklearn.log_model(
            joblib.load(model_path),
            name="model",
            input_example=input_example,
            # The model uses this package's own feature classes, which MLflow's default
            # format (skops) refuses. cloudpickle is the same kind of format as
            # models/model.joblib: load only models this project produced.
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            # Copied next to the model so it can be loaded again without this repo.
            code_paths=[str(PROJ_ROOT / "anime_score")],
        )
        logger.success(f"Logged MLflow run {run.info.run_id} ({run_name}) to {tracking_uri()}")
        return run.info.run_id
