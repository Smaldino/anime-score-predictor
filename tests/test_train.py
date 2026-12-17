"""Unit tests of anime_score/modeling/train.py, the `train` stage (theory 3A Lab Pytest).

Checks that params.yaml picks the right algorithm with its settings, that bad settings
are refused with a clear message, that training is repeatable with a fixed seed
(theory 2A.15), and that the stage writes the model and its description (2A.17).
Training data are made up (decision 30): a few dozen rows, so each test takes a second.
"""

from __future__ import annotations

import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from typer import BadParameter
from typer.testing import CliRunner
import yaml

from anime_score.features import FEATURE_COLUMNS, select_features
from anime_score.modeling.train import app, build_model, build_regressor, file_md5

# The settings of params.yaml, reduced to what the tests need (small, so tests are fast).
TRAIN_PARAMS = {
    "model": "hist_gradient_boosting",
    "random_state": 42,
    "ridge": {"alpha": 1.0},
    "random_forest": {"n_estimators": 20, "max_features": 0.3, "min_samples_leaf": 2},
    "hist_gradient_boosting": {"learning_rate": 0.1, "max_iter": 20, "min_samples_leaf": 2},
}


def with_model(model: str, **settings: object) -> dict[str, object]:
    """TRAIN_PARAMS with another model chosen and, optionally, its settings replaced."""
    params = {**TRAIN_PARAMS, "model": model}
    if settings:
        params[model] = settings
    return params


@pytest.fixture
def training_data(make_clean) -> pd.DataFrame:
    """40 made-up training anime: the score grows with the year, plus some noise."""
    rng = np.random.default_rng(0)
    types = ["TV", "Movie", "ONA", "OVA"]
    return make_clean(
        *[
            {
                "mal_id": i,
                "year": 2000 + i % 20,
                "type": types[i % 4],
                "episodes": float(1 + i % 26),
                "score": round(6.0 + (i % 20) / 10 + rng.normal(0, 0.2), 2),
            }
            for i in range(40)
        ]
    )


# --------------------------------------------------------------------------------------
# Choosing the algorithm (params.yaml `train`)
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("model", "kind"),
    [
        ("ridge", Ridge),
        ("linear", LinearRegression),
        ("random_forest", RandomForestRegressor),
        ("hist_gradient_boosting", HistGradientBoostingRegressor),
    ],
)
def test_each_model_name_builds_its_algorithm(model, kind):
    assert isinstance(build_regressor(with_model(model)), kind)


def test_settings_and_seed_reach_the_algorithm():
    forest = build_regressor(with_model("random_forest", n_estimators=7, min_samples_leaf=3))
    assert (forest.n_estimators, forest.min_samples_leaf, forest.random_state) == (7, 3, 42)
    boosting = build_regressor(TRAIN_PARAMS)
    # Early stopping would set aside a random part of the training years (train.py).
    assert boosting.early_stopping is False
    assert boosting.max_iter == 20


def test_missing_settings_use_the_documented_defaults():
    ridge = build_regressor({"model": "ridge"})
    assert ridge.alpha == 1.0


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"model": "xgboost"}, "unknown model 'xgboost'"),
        ({"model": None}, "unknown model None"),
        (with_model("ridge", alpha=0), "ridge.alpha must be greater than 0"),
        (with_model("random_forest", n_estimators="many"), "invalid settings for random_forest"),
    ],
)
def test_bad_settings_are_refused_with_a_clear_message(params, message):
    with pytest.raises(BadParameter, match=message):
        build_regressor(params)


# --------------------------------------------------------------------------------------
# Features + algorithm, fitted
# --------------------------------------------------------------------------------------
def test_model_is_one_pipeline_features_then_regressor():
    """Decision 23: the feature step is saved inside the model, so the API reuses it."""
    model = build_model(TRAIN_PARAMS, min_count=2)
    assert isinstance(model, Pipeline)
    assert list(model.named_steps) == ["features", "regressor"]


@pytest.mark.parametrize("model", ["ridge", "random_forest", "hist_gradient_boosting"])
def test_same_data_and_seed_give_the_same_predictions(training_data, model):
    """Theory 2A.15: a fixed random_state makes training repeatable."""
    X, y = select_features(training_data), training_data["score"]
    first = build_model(with_model(model), min_count=2).fit(X, y).predict(X)
    second = build_model(with_model(model), min_count=2).fit(X, y).predict(X)
    np.testing.assert_allclose(first, second, rtol=0, atol=1e-12)


def test_fitted_model_accepts_one_new_raw_anime(training_data, make_clean):
    """What the API will do: one row of raw facts in, one number out."""
    X, y = select_features(training_data), training_data["score"]
    model = build_model(TRAIN_PARAMS, min_count=2).fit(X, y)
    prediction = model.predict(select_features(make_clean({"studios": "Unknown Studio"})))
    assert prediction.shape == (1,)
    assert np.isfinite(prediction[0])


def test_file_md5_matches_hashlib(tmp_path):
    path = tmp_path / "data.csv"
    path.write_bytes(b"mal_id,score\n1,7.0\n")
    assert file_md5(path) == hashlib.md5(b"mal_id,score\n1,7.0\n").hexdigest()


# --------------------------------------------------------------------------------------
# The whole command, as DVC runs it
# --------------------------------------------------------------------------------------
def run_train(tmp_path, training_data, train_params=TRAIN_PARAMS, min_count=2):
    """Write a params.yaml and a train.csv in tmp_path, then run `train` on them."""
    params_path = tmp_path / "params.yaml"
    params_path.write_text(
        yaml.safe_dump({"features": {"min_count": min_count}, "train": train_params}),
        encoding="utf-8",
    )
    train_path = tmp_path / "train.csv"
    training_data.to_csv(train_path, index=False)
    result = CliRunner().invoke(
        app,
        [
            "--train-path", str(train_path),
            "--model-path", str(tmp_path / "models" / "model.joblib"),
            "--info-path", str(tmp_path / "models" / "model_info.json"),
            "--params-path", str(params_path),
        ],
    )  # fmt: skip
    return result, train_path


def test_command_saves_the_model_and_its_description(tmp_path, training_data):
    result, train_path = run_train(tmp_path, training_data)
    assert result.exit_code == 0, result.output

    model = joblib.load(tmp_path / "models" / "model.joblib")
    assert model.predict(select_features(training_data)).shape == (40,)

    info_path = tmp_path / "models" / "model_info.json"
    assert b"\r\n" not in info_path.read_bytes()  # LF: DVC fingerprints bytes
    info = json.loads(info_path.read_text(encoding="utf-8"))
    assert info["model"] == "hist_gradient_boosting"
    assert info["input_columns"] == FEATURE_COLUMNS
    assert info["training_data"] == {
        "file": "train.csv",
        "md5": file_md5(train_path),
        "anime": 40,
        "years": [2000, 2019],
    }
    assert set(info["versions"]) == {"python", "scikit-learn", "pandas"}


def test_command_refuses_a_missing_training_file(tmp_path):
    result = CliRunner().invoke(app, ["--train-path", str(tmp_path / "missing.csv")])
    assert result.exit_code != 0
    assert "training file not found" in result.output


def test_command_refuses_min_count_below_one(tmp_path, training_data):
    result, _ = run_train(tmp_path, training_data, min_count=0)
    assert result.exit_code != 0
    assert "min_count must be at least 1" in result.output


def test_command_refuses_training_anime_without_a_score(tmp_path, training_data):
    result, _ = run_train(tmp_path, training_data.assign(score=np.nan))
    assert result.exit_code != 0
    assert isinstance(result.exception, ValueError)
    assert "needs a score" in str(result.exception)
