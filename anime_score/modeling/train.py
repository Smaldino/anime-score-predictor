"""Train the model on the training years and save it, with its features, as one file.

The saved file is a scikit-learn Pipeline: feature preparation (anime_score.features)
followed by the regressor. Training and the API therefore turn raw anime facts into
numbers in exactly the same way (decision 23; theory 2A.18). Next to it, a small JSON
file records what produced the model: settings, data fingerprint, library versions
(model versioning, 2A.17).

Models available (`train.model` in params.yaml; each has its own settings section):

    ridge                    linear regression with a small penalty (alpha) that keeps
                             it stable with hundreds of 0/1 feature columns
    linear                   plain linear regression (ordinary least squares)
    random_forest            many decision trees on random parts of the data, averaged
    hist_gradient_boosting   trees added one at a time, each fixing the previous errors

The random models use `train.random_state`, so the same data and settings always give
the same model (non-determinism, theory 2A.15).

Settings are read from params.yaml, the same file DVC watches (dvc.yaml `params:`).
Try one without editing the file:  dvc exp run -S train.model=random_forest

Usage:
    python -m anime_score.modeling.train
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
import platform
from typing import Any

import joblib
from loguru import logger
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
import typer
import yaml

from anime_score.config import MODELS_DIR, PROCESSED_DATA_DIR, PROJ_ROOT
from anime_score.evaluation import TARGET
from anime_score.features import FEATURE_COLUMNS, build_preprocessor, select_features

app = typer.Typer(add_completion=False)

MODEL_TYPES = ("ridge", "linear", "random_forest", "hist_gradient_boosting")


def build_regressor(train_params: Mapping[str, Any]) -> object:
    """The learning algorithm named in params.yaml, with its own settings."""
    model = train_params.get("model")
    seed = int(train_params.get("random_state", 42))
    settings = dict(train_params.get(model) or {}) if isinstance(model, str) else {}
    try:
        if model == "ridge":
            alpha = float(settings.get("alpha", 1.0))
            if alpha <= 0:
                raise ValueError("ridge.alpha must be greater than 0")
            return Ridge(alpha=alpha)
        if model == "linear":
            return LinearRegression()
        if model == "random_forest":
            return RandomForestRegressor(
                n_estimators=int(settings.get("n_estimators", 300)),
                max_features=settings.get("max_features", 0.3),
                min_samples_leaf=int(settings.get("min_samples_leaf", 5)),
                max_depth=settings.get("max_depth"),  # None: grow until min_samples_leaf
                # All CPU cores. The trees are identical on every run; only the order in
                # which predictions are averaged can vary, by about 1e-15.
                n_jobs=-1,
                random_state=seed,
            )
        if model == "hist_gradient_boosting":
            return HistGradientBoostingRegressor(
                learning_rate=float(settings.get("learning_rate", 0.05)),
                max_iter=int(settings.get("max_iter", 500)),
                max_leaf_nodes=int(settings.get("max_leaf_nodes", 31)),
                min_samples_leaf=int(settings.get("min_samples_leaf", 20)),
                l2_regularization=float(settings.get("l2_regularization", 0.0)),
                # A fixed number of rounds: early stopping would set aside a random part
                # of the training data, and the 2021-2022 years are for comparing models.
                early_stopping=False,
                random_state=seed,
            )
    except (TypeError, ValueError) as error:
        raise typer.BadParameter(f"invalid settings for {model}: {error}") from error
    raise typer.BadParameter(f"unknown model {model!r}; choose one of {MODEL_TYPES}")


def build_model(train_params: Mapping[str, Any], min_count: int) -> Pipeline:
    """Features + regressor, unfitted."""
    return Pipeline(
        [
            ("features", build_preprocessor(min_count)),
            ("regressor", build_regressor(train_params)),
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
    params_path: Path = PROJ_ROOT / "params.yaml",
) -> None:
    """Fit the model on the training years and save model + description."""
    if not train_path.exists():
        raise typer.BadParameter(f"training file not found: {train_path} (run `dvc repro`)")
    params = yaml.safe_load(params_path.read_text(encoding="utf-8"))
    train_params = params["train"]
    min_count = int(params["features"]["min_count"])
    if min_count < 1:
        raise typer.BadParameter("features.min_count must be at least 1")
    model = str(train_params["model"])
    train = pd.read_csv(train_path)
    if train[TARGET].isna().any():
        raise ValueError("every training anime needs a score")

    pipeline = build_model(train_params, min_count)
    pipeline.fit(select_features(train), train[TARGET])
    n_features = len(pipeline.named_steps["features"].get_feature_names_out())
    logger.info(f"Trained {model} on {len(train):,} anime with {n_features} feature columns")

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)

    info = {
        "model": model,
        "settings": {
            "min_count": min_count,
            "random_state": train_params.get("random_state"),
            model: train_params.get(model) or {},
        },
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
    # LF line endings on every OS: DVC fingerprints files byte by byte (see .gitattributes).
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8", newline="\n")
    logger.success(f"Saved the model to {model_path}")


if __name__ == "__main__":
    app()
