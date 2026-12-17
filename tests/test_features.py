"""Unit tests of anime_score/features.py, the feature step inside the model (theory 3A Lab Pytest).

Everything in features.py is fitted on the training years only and saved with the model
(decision 23, theory 2A.18 Transform pattern). These tests check, on small made-up
tables (decision 30), that each part learns only from the data given to `fit` and treats
gaps and never-seen values the agreed way (DR-4, DR-6).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from anime_score.dataset import OUTPUT_COLUMNS
from anime_score.features import (
    FEATURE_COLUMNS,
    MultiLabelEncoder,
    TypeMedianImputer,
    _first_column,
    build_preprocessor,
    select_features,
    split_labels,
)


def test_clean_helper_matches_the_real_clean_columns(make_clean):
    """The made-up clean rows have exactly the columns `prepare` writes, in order."""
    assert list(make_clean({}).columns) == OUTPUT_COLUMNS


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "labels"),
    [
        ("Comedy, Drama", ["Comedy", "Drama"]),
        ("Comedy", ["Comedy"]),
        ("Comedy, , Drama", ["Comedy", "Drama"]),  # a blank entry is dropped
        ("", []),
        (None, []),
        (float("nan"), []),
    ],
)
def test_split_labels_turns_text_into_a_list(text, labels):
    assert split_labels(text) == labels


def test_first_column_accepts_the_three_shapes_scikit_learn_may_pass():
    """ColumnTransformer gives a one-column table; a Series or an array also work."""
    expected = ["a", "b"]
    assert _first_column(pd.DataFrame({"genres": expected})).tolist() == expected
    assert _first_column(pd.Series(expected)).tolist() == expected
    assert _first_column(np.array([["a"], ["b"]], dtype=object)).tolist() == expected


def test_first_column_refuses_a_table_with_two_columns():
    with pytest.raises(ValueError, match="expected one column, got 2"):
        _first_column(pd.DataFrame({"a": [1], "b": [2]}))


# --------------------------------------------------------------------------------------
# TypeMedianImputer: numeric gaps (DR-6)
# --------------------------------------------------------------------------------------
def numbers(rows: list[tuple[str, float, float, float]]) -> pd.DataFrame:
    """A table with the numeric columns plus `type`: (type, year, episodes, duration_min)."""
    return pd.DataFrame(rows, columns=["type", "year", "episodes", "duration_min"])


TRAIN_NUMBERS = numbers(
    [
        ("TV", 2010, 12, 24),
        ("TV", 2012, 24, 24),
        ("TV", 2014, 36, 24),
        ("Movie", 2000, 1, 100),
        ("Movie", 2004, 1, 120),
    ]
)


def test_gap_gets_the_median_of_the_same_type():
    """A TV gap gets the TV median (24 episodes), a Movie gap the Movie median (110 min)."""
    imputer = TypeMedianImputer(log_columns=()).fit(TRAIN_NUMBERS)
    out = imputer.transform(numbers([("TV", 2020, math.nan, 24), ("Movie", 2020, 1, math.nan)]))
    # Columns: year, episodes, duration_min (log turned off to read the medians directly).
    assert out.tolist() == [[2020.0, 24.0, 24.0], [2020.0, 1.0, 110.0]]


def test_type_never_seen_in_training_gets_the_overall_median():
    """The type "ONA" is not in the training rows: the median of all training rows is used."""
    imputer = TypeMedianImputer(log_columns=()).fit(TRAIN_NUMBERS)
    out = imputer.transform(numbers([("ONA", math.nan, math.nan, math.nan)]))
    assert out.tolist() == [[2010.0, 12.0, 24.0]]


def test_log_columns_are_log1p_and_negative_values_are_clipped():
    """episodes and duration use log(1 + x); a value below 0 is treated as 0."""
    imputer = TypeMedianImputer().fit(TRAIN_NUMBERS)
    out = imputer.transform(numbers([("TV", 2020, 12, -5)]))
    assert out[0, 0] == 2020.0
    assert out[0, 1] == pytest.approx(math.log(13))
    assert out[0, 2] == 0.0  # log(1 + 0)


def test_transform_does_not_depend_on_the_row_index():
    """Rows with a shuffled index (as after a split) get the right type median."""
    imputer = TypeMedianImputer(log_columns=()).fit(TRAIN_NUMBERS)
    rows = numbers([("Movie", 2020, 1, math.nan), ("TV", 2020, 12, math.nan)])
    rows.index = [70, 3]
    assert imputer.transform(rows)[:, 2].tolist() == [110.0, 24.0]


def test_fit_refuses_a_column_with_no_values_at_all():
    empty = TRAIN_NUMBERS.assign(duration_min=math.nan)
    with pytest.raises(ValueError, match="no training values at all"):
        TypeMedianImputer().fit(empty)


def test_imputer_must_be_fitted_before_use():
    with pytest.raises(NotFittedError):
        TypeMedianImputer().transform(TRAIN_NUMBERS)


def test_imputer_names_the_log_columns():
    names = TypeMedianImputer().get_feature_names_out().tolist()
    assert names == ["year", "log_episodes", "log_duration_min"]


# --------------------------------------------------------------------------------------
# MultiLabelEncoder: list columns (decision 23)
# --------------------------------------------------------------------------------------
GENRES = pd.DataFrame(
    {"genres": ["Action, Comedy", "Action", "Comedy, Action", "Drama", None, "Action, Action"]}
)


def test_vocabulary_keeps_labels_seen_in_at_least_min_count_rows():
    """Action is in 4 rows, Comedy in 2, Drama in 1; with min_count 2, Drama is dropped."""
    encoder = MultiLabelEncoder(min_count=2).fit(GENRES)
    assert encoder.vocabulary_ == ["Action", "Comedy"]


def test_a_label_repeated_in_one_row_counts_once():
    """A row with "Action, Action" is one anime: with min_count 5, Action (4 rows) is not kept."""
    assert MultiLabelEncoder(min_count=5).fit(GENRES).vocabulary_ == []


def test_encoding_with_other_and_unknown_columns():
    """Known labels get their column; rare or new ones "Other"; an empty cell "Unknown"."""
    encoder = MultiLabelEncoder(min_count=2).fit(GENRES)
    out = encoder.transform(pd.DataFrame({"genres": ["Comedy, Drama", "Isekai", None]}))
    names = encoder.get_feature_names_out().tolist()
    assert names == ["genres=Action", "genres=Comedy", "genres=Other", "genres=Unknown"]
    assert out.tolist() == [
        [0.0, 1.0, 1.0, 0.0],  # Comedy known, Drama too rare -> Other
        [0.0, 0.0, 1.0, 0.0],  # never seen -> Other
        [0.0, 0.0, 0.0, 1.0],  # empty -> Unknown
    ]


def test_vocabulary_order_does_not_depend_on_row_order():
    """Same labels in another order, same columns: the model file is reproducible."""
    first = MultiLabelEncoder(min_count=1).fit(GENRES).vocabulary_
    second = MultiLabelEncoder(min_count=1).fit(GENRES.iloc[::-1]).vocabulary_
    assert first == second == ["Action", "Comedy", "Drama"]


def test_min_count_below_one_is_refused():
    with pytest.raises(ValueError, match="min_count must be at least 1"):
        MultiLabelEncoder(min_count=0).fit(GENRES)


def test_encoder_must_be_fitted_before_use():
    with pytest.raises(NotFittedError):
        MultiLabelEncoder().transform(GENRES)


# --------------------------------------------------------------------------------------
# The whole feature step
# --------------------------------------------------------------------------------------
def training_table(make_clean) -> pd.DataFrame:
    """Six training anime: 3 by Wit Studio, 3 by other studios; one duration gap."""
    return make_clean(
        {"mal_id": 1, "studios": "Wit Studio", "year": 2015},
        {"mal_id": 2, "studios": "Wit Studio", "year": 2016, "duration_min": None},
        {"mal_id": 3, "studios": "Wit Studio", "year": 2017},
        {"mal_id": 4, "studios": "MAPPA", "type": "Movie", "episodes": 1.0},
        {"mal_id": 5, "studios": "Bones", "season": None},
        {"mal_id": 6, "studios": None, "rating": None},
    )


def test_preprocessor_gives_numbers_only_with_no_gaps(make_clean):
    train = training_table(make_clean)
    features = build_preprocessor(min_count=3).fit(select_features(train))
    out = features.transform(select_features(train))
    assert out.shape[0] == len(train)
    assert not np.isnan(out).any()
    names = features.get_feature_names_out().tolist()
    assert out.shape[1] == len(names)
    # Wit Studio is in 3 training rows (= min_count): it gets its own column.
    assert "studios=Wit Studio" in names
    # MAPPA and Bones are in 1 row each: they share "Other".
    assert "studios=MAPPA" not in names
    assert "studios=Other" in names


def test_preprocessor_handles_values_never_seen_in_training(make_clean):
    """A new type, source, rating and studio at prediction time must not crash (API)."""
    train = training_table(make_clean)
    features = build_preprocessor(min_count=3).fit(select_features(train))
    new = make_clean(
        {"type": "ONA", "source": "Original", "rating": "R+ - Mild Nudity",
         "studios": "A Brand New Studio", "episodes": None, "year": 2030},
    )  # fmt: skip
    out = features.transform(select_features(new))
    assert out.shape == (1, len(features.get_feature_names_out()))
    assert not np.isnan(out).any()


def test_select_features_keeps_only_the_allowed_columns_in_order(make_clean):
    """DR-4: identifiers and the score never reach the model."""
    selected = select_features(make_clean({}))
    assert list(selected.columns) == FEATURE_COLUMNS
    for column in ("mal_id", "title", "score"):
        assert column not in selected.columns


def test_select_features_fails_loudly_when_a_column_is_missing(make_clean):
    with pytest.raises(ValueError, match=r"feature columns missing: \['themes'\]"):
        select_features(make_clean({}).drop(columns="themes"))
