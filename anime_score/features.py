"""Turn the cleaned anime table into the numbers a model can learn from.

Everything here is fitted on the training years only and saved inside the model file
(decision 23), so the API prepares features exactly as training did: no training-serving
skew (theory 2A.18, the Transform pattern).

Columns used (the allowed list of DR-4 in docs/requirements.md, nothing else):

    numbers      year, episodes, duration_min
    categories   type, source, rating, season
    lists        genres, themes, studios, producers, demographics  ("A, B" strings)

How each kind is handled:

    numbers      a gap gets the median of the same `type` in the training years (DR-6);
                 episodes and duration are log-scaled (a few 1,000-episode shows would
                 otherwise dominate); then everything is standardised
    categories   one column per value; a gap becomes "Unknown"; a value seen fewer than
                 `min_count` times in training is grouped as "infrequent"
    lists        one 0/1 column per label seen at least `min_count` times in training,
                 plus "Other" (has a rarer or never-seen label) and "Unknown" (empty)
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

NUMERIC_COLUMNS = ["year", "episodes", "duration_min"]
LOG_COLUMNS = ["episodes", "duration_min"]  # long-tailed counts
CATEGORICAL_COLUMNS = ["type", "source", "rating", "season"]
LIST_COLUMNS = ["genres", "themes", "studios", "producers", "demographics"]
# DR-4: the only columns that may reach the model.
FEATURE_COLUMNS = [*NUMERIC_COLUMNS, *CATEGORICAL_COLUMNS, *LIST_COLUMNS]
GROUP_COLUMN = "type"  # numeric gaps are filled with the median of the same type
LIST_SEPARATOR = ", "  # same convention as anime_score.dataset
UNKNOWN = "Unknown"
OTHER = "Other"


def split_labels(text: object) -> list[str]:
    """Turn "Comedy, Drama" into ["Comedy", "Drama"]; a gap or blank gives []."""
    if not isinstance(text, str):
        return []
    return [label.strip() for label in text.split(LIST_SEPARATOR) if label.strip()]


def _first_column(X: pd.DataFrame | pd.Series | np.ndarray) -> pd.Series:
    """ColumnTransformer passes a one-column table; return that column as a Series."""
    if isinstance(X, pd.DataFrame):
        if X.shape[1] != 1:
            raise ValueError(f"expected one column, got {X.shape[1]}")
        return X.iloc[:, 0]
    if isinstance(X, np.ndarray):
        return pd.Series(X.reshape(-1))
    return pd.Series(X)


class TypeMedianImputer(BaseEstimator, TransformerMixin):
    """Fill numeric gaps with the training median of the same `type` (DR-6).

    Input: a table with the numeric columns plus `type`. Output: the numeric columns
    only, gap-free, with `log_columns` transformed by log(1 + x).
    """

    def __init__(
        self,
        numeric_columns: Iterable[str] = tuple(NUMERIC_COLUMNS),
        log_columns: Iterable[str] = tuple(LOG_COLUMNS),
        group_column: str = GROUP_COLUMN,
    ) -> None:
        self.numeric_columns = numeric_columns
        self.log_columns = log_columns
        self.group_column = group_column

    def fit(self, X: pd.DataFrame, y: object = None) -> TypeMedianImputer:
        columns = list(self.numeric_columns)
        values = X[columns].apply(pd.to_numeric, errors="coerce")
        self.global_medians_ = values.median()
        if self.global_medians_.isna().any():
            empty = list(self.global_medians_[self.global_medians_.isna()].index)
            raise ValueError(f"no training values at all for {empty}")
        self.group_medians_ = values.groupby(X[self.group_column]).median()
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, "global_medians_")
        columns = list(self.numeric_columns)
        values = X[columns].apply(pd.to_numeric, errors="coerce").reset_index(drop=True)
        groups = X[self.group_column].reset_index(drop=True)
        # Median of the same type; a type never seen in training uses the overall median.
        typical = self.group_medians_.reindex(groups).reset_index(drop=True)
        filled = values.fillna(typical).fillna(self.global_medians_)
        for column in self.log_columns:
            # Values below 0 are invalid (the API rejects them); clip as a last guard.
            filled[column] = np.log1p(filled[column].clip(lower=0))
        return filled.to_numpy(dtype=float)

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        names = [f"log_{c}" if c in self.log_columns else c for c in self.numeric_columns]
        return np.asarray(names, dtype=object)


class MultiLabelEncoder(BaseEstimator, TransformerMixin):
    """One 0/1 column per frequent label of a list column, plus "Other" and "Unknown".

    A label is kept if it appears in at least `min_count` training rows (decision 23).
    "Other" = the row has a rarer or never-seen label; "Unknown" = the row has no label.
    """

    def __init__(self, min_count: int = 10) -> None:
        self.min_count = min_count

    def fit(self, X: pd.DataFrame | pd.Series, y: object = None) -> MultiLabelEncoder:
        if self.min_count < 1:
            raise ValueError("min_count must be at least 1")
        column = _first_column(X)
        self.column_name_ = str(column.name) if column.name is not None else "labels"
        counts = Counter(label for text in column for label in set(split_labels(text)))
        # Sorted so the column order, and therefore the model, is the same on every run.
        self.vocabulary_ = sorted(label for label, n in counts.items() if n >= self.min_count)
        self._index = {label: i for i, label in enumerate(self.vocabulary_)}
        return self

    def transform(self, X: pd.DataFrame | pd.Series) -> np.ndarray:
        check_is_fitted(self, "vocabulary_")
        column = _first_column(X)
        size = len(self.vocabulary_)
        out = np.zeros((len(column), size + 2), dtype=float)
        for row, text in enumerate(column):
            labels = split_labels(text)
            if not labels:
                out[row, size + 1] = 1.0  # Unknown
                continue
            for label in labels:
                position = self._index.get(label)
                if position is None:
                    out[row, size] = 1.0  # Other
                else:
                    out[row, position] = 1.0
        return out

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        check_is_fitted(self, "vocabulary_")
        names = [*self.vocabulary_, OTHER, UNKNOWN]
        return np.asarray([f"{self.column_name_}={name}" for name in names], dtype=object)


def build_preprocessor(min_count: int) -> ColumnTransformer:
    """The whole feature step, unfitted. It is fitted inside the model pipeline."""
    numeric = Pipeline(
        [
            ("impute_by_type", TypeMedianImputer()),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("unknown", SimpleImputer(strategy="constant", fill_value=UNKNOWN)),
            (
                "one_hot",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=min_count,
                    sparse_output=False,
                ),
            ),
        ]
    )
    transformers = [
        ("numeric", numeric, [*NUMERIC_COLUMNS, GROUP_COLUMN]),
        ("categorical", categorical, CATEGORICAL_COLUMNS),
        *[(name, MultiLabelEncoder(min_count=min_count), [name]) for name in LIST_COLUMNS],
    ]
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def select_features(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only the allowed feature columns (DR-4); fail loudly if one is missing."""
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"feature columns missing: {missing}")
    return df[FEATURE_COLUMNS]
