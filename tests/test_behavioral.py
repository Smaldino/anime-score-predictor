"""Behavioral tests of the trained model, CheckList style (theory 3C, Ribeiro et al. 2020).

The MAE says how good the model is on average; these tests say what it must ALWAYS do,
whatever its MAE. They run on the real model (models/model.joblib) and the real
validation anime (data/processed/validation.csv), both made by `dvc repro`; without them
the tests are skipped, not failed. The test years are never used (DR-7).

    MFT  Minimum Functionality Test: simple cases the model must handle. Here: every
         prediction is a finite score between 1 and 10, also for odd inputs (FR-1, FR-5).
    INV  Invariance test: a change that must NOT move the prediction. Here: identifiers,
         the order of a list ("Action, Comedy" = "Comedy, Action"), which never-seen
         name a studio has, and the other anime predicted at the same time.

Expectations chosen on 2026-12-17 (MFT and INV; the DIR tests were not adopted).
Run only these:  uv run pytest -m behavioral
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest

from anime_score.config import MODELS_DIR, PROCESSED_DATA_DIR
from anime_score.dataset import KEEP_TYPES
from anime_score.evaluation import SCORE_MAX, SCORE_MIN
from anime_score.features import LIST_COLUMNS, select_features

pytestmark = pytest.mark.behavioral

MODEL_PATH = MODELS_DIR / "model.joblib"
VALIDATION_PATH = PROCESSED_DATA_DIR / "validation.csv"


@pytest.fixture(scope="module")
def model():
    if not MODEL_PATH.is_file():
        pytest.skip(f"{MODEL_PATH.name} not found: run `uv run dvc repro` first")
    return joblib.load(MODEL_PATH)


@pytest.fixture(scope="module")
def anime() -> pd.DataFrame:
    """The 784 validation anime (2021-2022), as the cleaned table stores them."""
    if not VALIDATION_PATH.is_file():
        pytest.skip(f"{VALIDATION_PATH.name} not found: run `uv run dvc repro` first")
    return pd.read_csv(VALIDATION_PATH)


def predict(model, df: pd.DataFrame) -> np.ndarray:
    """What the API will do: keep the allowed columns, then predict (raw, not clipped)."""
    return model.predict(select_features(df))


def assert_valid_scores(predictions: np.ndarray) -> None:
    assert np.isfinite(predictions).all(), "a prediction is not a number"
    assert predictions.min() >= SCORE_MIN, f"prediction below 1: {predictions.min():.2f}"
    assert predictions.max() <= SCORE_MAX, f"prediction above 10: {predictions.max():.2f}"


def assert_same_predictions(before: np.ndarray, after: np.ndarray) -> None:
    """Equal up to rounding noise (1e-9 points); reports how many anime moved."""
    moved = int((np.abs(before - after) > 1e-9).sum())
    assert moved == 0, f"{moved} anime changed score, by up to {np.abs(before - after).max():.3f}"


# --------------------------------------------------------------------------------------
# MFT: minimum functionality
# --------------------------------------------------------------------------------------
def test_mft_every_validation_anime_gets_a_valid_score(model, anime):
    """Even before clipping (FR-1), the raw prediction is a score between 1 and 10."""
    predictions = predict(model, anime)
    assert predictions.shape == (len(anime),)
    assert_valid_scores(predictions)


@pytest.mark.parametrize("kind", KEEP_TYPES)
def test_mft_each_of_the_six_types_gets_a_valid_score(model, anime, kind):
    assert_valid_scores(predict(model, anime.head(50).assign(type=kind)))


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("episodes", 1787.0),  # the longest show in the data
        ("episodes", 5000.0),  # longer than anything seen
        ("episodes", 1.0),
        ("duration_min", 0.12),  # the shortest
        ("duration_min", 600.0),  # far longer than anything seen (168 min)
        ("year", 2030),  # a show announced years ahead
    ],
)
def test_mft_extreme_numbers_still_give_a_valid_score(model, anime, column, value):
    assert_valid_scores(predict(model, anime.head(50).assign(**{column: value})))


def test_mft_an_anime_known_only_by_type_and_year_gets_a_valid_score(model, anime):
    """FR-5: only type and start date are required; every other fact may be "Unknown"."""
    optional = [c for c in select_features(anime).columns if c not in ("type", "year")]
    bare = anime.head(50).copy()
    bare[optional] = np.nan
    assert_valid_scores(predict(model, bare))


def test_mft_values_never_seen_in_training_give_a_valid_score(model, anime):
    """A new studio, producer, genre, source or rating must not break the API."""
    new = anime.head(50).assign(
        studios="A Studio Founded In 2030",
        producers="A New Producer",
        genres="A New Genre",
        themes="A New Theme",
        demographics="A New Audience",
        source="Hologram",
        rating="A New Rating",
    )
    assert_valid_scores(predict(model, new))


def test_mft_a_single_anime_can_be_predicted_alone(model, anime):
    """The API predicts one anime at a time: one row in, one score out."""
    prediction = predict(model, anime.iloc[[0]])
    assert prediction.shape == (1,)
    assert_valid_scores(prediction)


# --------------------------------------------------------------------------------------
# INV: invariance
# --------------------------------------------------------------------------------------
def test_inv_identifiers_do_not_change_the_score(model, anime):
    """DR-4: title and mal_id are not features, so renaming an anime changes nothing."""
    renamed = anime.assign(title="Another Title", mal_id=anime["mal_id"] + 1_000_000)
    assert_same_predictions(predict(model, anime), predict(model, renamed))


@pytest.mark.parametrize("column", LIST_COLUMNS)
def test_inv_order_inside_a_list_does_not_change_the_score(model, anime, column):
    """ "Action, Comedy" and "Comedy, Action" describe the same anime."""

    def reverse(text: object) -> object:
        return ", ".join(reversed(text.split(", "))) if isinstance(text, str) else text

    reordered = anime.assign(**{column: anime[column].map(reverse)})
    assert_same_predictions(predict(model, anime), predict(model, reordered))


@pytest.mark.parametrize("column", ["studios", "producers"])
def test_inv_which_unseen_name_does_not_matter(model, anime, column):
    """Two different never-seen names are both "Other": same score (decision 23)."""
    first = predict(model, anime.assign(**{column: "Brand New Studio A"}))
    second = predict(model, anime.assign(**{column: "Totally Different Name B"}))
    assert_same_predictions(first, second)


def test_inv_the_other_anime_in_the_request_do_not_matter(model, anime):
    """An anime gets the same score alone, in its season, or in a shuffled list (FR-2)."""
    together = predict(model, anime)
    shuffled_order = np.random.default_rng(42).permutation(len(anime))
    shuffled = predict(model, anime.iloc[shuffled_order])
    assert_same_predictions(together[shuffled_order], shuffled)
    alone = np.array([predict(model, anime.iloc[[i]])[0] for i in range(20)])
    assert_same_predictions(together[:20], alone)


def test_inv_column_order_of_the_input_does_not_matter(model, anime):
    """The API may send the fields in any order; columns are picked by name."""
    columns = list(select_features(anime).columns)
    reordered = select_features(anime)[list(reversed(columns))]
    assert_same_predictions(model.predict(select_features(anime)), model.predict(reordered))
