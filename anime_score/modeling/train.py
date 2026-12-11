"""Train the model on the training years and save it, with its features, as one file.

The saved file is a scikit-learn Pipeline: feature preparation (anime_score.features)
followed by the regressor. Training and the API therefore turn raw anime facts into
numbers in exactly the same way (decision 23; theory 2A.18). Next to it, a small JSON
file records what produced the model: settings, data fingerprint, library versions
(model versioning, 2A.17).

Models available (chosen with --model, set in params.yaml):

    ridge    linear regression with a small penalty (alpha) that keeps it stable with
             hundreds of 0/1 feature columns
    linear   plain linear regression (ordinary least squares)

Usage:
    python -m anime_score.modeling.train --min-count 10 --model ridge --ridge-alpha 1.0
"""

from __future__ import annotations

from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
import platform

import joblib
from loguru import logger
import pandas as pd
import sklearn
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
import typer

from anime_score.config import MODELS_DIR, PROCESSED_DATA_DIR
from anime_score.evaluation import TARGET
from anime_score.features import FEATURE_COLUMNS, build_preprocessor, select_features

app = typer.Typer(add_completion=False)

MODEL_TYPES = ("ridge", "linear")


def build_regressor(model: str, ridge_alpha: float) -> object:
    """The learning algorithm named in params.yaml."""
    if model == "ridge":
        if ridge_alpha <= 0:
            raise typer.BadParameter("ridge_alpha must be greater than 0")
        return Ridge(alpha=ridge_alpha)
    if model == "linear":
        return LinearRegression()
    raise typer.BadParameter(f"unknown model {model!r}; choose one of {MODEL_TYPES}")


def build_model(model: str, ridge_alpha: float, min_count: int) -> Pipeline:
    """Features + regressor, unfitted."""
    return Pipeline(
        [
            ("features", build_preprocessor(min_count)),
            ("regressor", build_regressor(model, ridge_alpha)),
        ]
    )


def file_md5(path: Path) -> str:
    """Fingerprint of a file, the same kind DVC uses."""
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@app.command()
def main(
    train_path: Path = PROCESSED_DATA_DIR / "train.csv",
    model_path: Path = MODELS_DIR / "model.joblib",
    info_path: Path = MODELS_DIR / "model_info.json",
    model: str = typer.Option("ridge", help=f"One of {MODEL_TYPES}."),
    ridge_alpha: float = typer.Option(1.0, help="Penalty strength for ridge."),
    min_count: int = typer.Option(
        10, min=1, help="Training anime needed to keep a label or category by name."
    ),
) -> None:
    """Fit the model on the training years and save model + description."""
    if not train_path.exists():
        raise typer.BadParameter(f"training file not found: {train_path} (run `dvc repro`)")
    train = pd.read_csv(train_path)
    if train[TARGET].isna().any():
        raise ValueError("every training anime needs a score")

    pipeline = build_model(model, ridge_alpha, min_count)
    pipeline.fit(select_features(train), train[TARGET])
    n_features = len(pipeline.named_steps["features"].get_feature_names_out())
    logger.info(f"Trained {model} on {len(train):,} anime with {n_features} feature columns")

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)

    info = {
        "model": model,
        "settings": {"ridge_alpha": ridge_alpha, "min_count": min_count},
        "input_columns": FEATURE_COLUMNS,
        "feature_columns": n_features,
        "training_data": {
            "file": train_path.name,
            "md5": file_md5(train_path),
            "anime": len(train),
            "years": [int(train["year"].min()), int(train["year"].max())],
        },
        "versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
        },
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    logger.success(f"Saved the model to {model_path}")


if __name__ == "__main__":
    app()
