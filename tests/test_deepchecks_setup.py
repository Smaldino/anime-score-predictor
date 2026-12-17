"""Checks on the Deepchecks script (qa/deepchecks/run_checks.py) that run in the main environment.

The script lives in its own environment and cannot import `anime_score`, so it repeats
the allowed column list (DR-4). These tests keep the copy equal to the original and check
that the script reads the files the way the pipeline writes them. They import the script
only: Deepchecks itself is imported inside its main(), so it is not needed here.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from anime_score.config import PROJ_ROOT
from anime_score.features import CATEGORICAL_COLUMNS, FEATURE_COLUMNS, LIST_COLUMNS

SCRIPT = PROJ_ROOT / "qa" / "deepchecks" / "run_checks.py"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("run_checks", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_script_uses_the_same_allowed_columns_as_the_model(script):
    assert script.FEATURE_COLUMNS == FEATURE_COLUMNS
    assert script.CATEGORICAL_COLUMNS == CATEGORICAL_COLUMNS
    assert script.LIST_COLUMNS == LIST_COLUMNS


def test_load_keeps_the_allowed_columns_and_indexes_by_mal_id(script, make_clean, tmp_path):
    path = tmp_path / "train.csv"
    make_clean({"mal_id": 1}, {"mal_id": 2}).to_csv(path, index=False)
    df = script.load(path)
    assert df.index.tolist() == [1, 2]
    assert list(df.columns) == [*FEATURE_COLUMNS, "score"]  # no title: not a feature


def test_load_stops_on_a_missing_file_or_column(script, make_clean, tmp_path):
    with pytest.raises(SystemExit, match="file not found"):
        script.load(Path(tmp_path / "missing.csv"))
    path = tmp_path / "train.csv"
    make_clean({}).drop(columns="studios").to_csv(path, index=False)
    with pytest.raises(SystemExit, match=r"columns missing from train.csv: \['studios'\]"):
        script.load(path)
