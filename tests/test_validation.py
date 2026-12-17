"""Unit tests of anime_score/validation.py, the Great Expectations suites (theory 3B).

A data check that never fails is useless, so each test breaks the data in one way and
checks that the right expectation, tagged with the right requirement, catches it.
Tables are made up (decision 30). One Validator is shared by all tests of this file
(fixture with scope="module"), because creating a Great Expectations context takes time.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest
from typer.testing import CliRunner

from anime_score.validation import (
    Validator,
    app,
    validate_clean,
    validate_split,
    write_report,
)


@pytest.fixture(scope="module")
def validator() -> Validator:
    return Validator()


def failures(results: list[dict[str, object]]) -> list[tuple[object, object, object]]:
    """(rule, check, column) of every failed expectation, easy to compare in an assert."""
    return [(r["rule"], r["check"], r["column"]) for r in results if not r["success"]]


def check_clean_table(df: pd.DataFrame, validator: Validator) -> list[tuple]:
    return failures(validate_clean(df, 2025, 0.5, validator))


# --------------------------------------------------------------------------------------
# The cleaned table (validate_clean)
# --------------------------------------------------------------------------------------
def test_valid_clean_table_passes_every_expectation(make_clean, validator):
    df = make_clean({"mal_id": 1}, {"mal_id": 2, "season": None, "rating": None})
    results = validate_clean(df, 2025, 0.5, validator)
    assert len(results) == 15
    assert failures(results) == []


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({"score": 11.0}, ("DR-10", "expect_column_values_to_be_between", "score")),
        ({"score": None}, ("DR-10", "expect_column_values_to_not_be_null", "score")),
        ({"type": "Music"}, ("DR-3", "expect_column_values_to_be_in_set", "type")),
        ({"rating": "Rx - Hentai"}, ("DR-3", "expect_column_values_to_not_match_regex", "rating")),
        (
            {"genres": "Comedy, Hentai"},
            ("DR-3, DR-4", "expect_column_values_to_not_match_regex", "genres"),
        ),
        (
            {"genres": "Award Winning, Drama"},
            ("DR-3, DR-4", "expect_column_values_to_not_match_regex", "genres"),
        ),
        ({"year": 2031}, ("DR-5", "expect_column_values_to_be_between", "year")),
        ({"season": "autumn"}, ("DR-5", "expect_column_values_to_be_in_set", "season")),
        ({"duration_min": 0.0}, ("DR-5", "expect_column_values_to_be_between", "duration_min")),
        ({"episodes": 0.0}, ("FR-5", "expect_column_values_to_be_between", "episodes")),
    ],
)
def test_each_kind_of_bad_value_is_caught(make_clean, validator, change, expected):
    """Row 2 has one bad value; exactly one expectation fails, the right one."""
    df = make_clean({"mal_id": 1}, {"mal_id": 2, **change})
    assert check_clean_table(df, validator) == [expected]


def test_genre_names_that_only_contain_a_banned_word_are_fine(make_clean, validator):
    """The genre check matches whole entries: "Hentaiish" is not "Hentai"."""
    df = make_clean({"genres": "Comedy, Hentaiish"})
    assert check_clean_table(df, validator) == []


def test_repeated_id_and_extra_column_are_caught(make_clean, validator):
    df = make_clean({}, {}).assign(members=[100, 200])
    assert check_clean_table(df, validator) == [
        ("DR-4", "expect_table_columns_to_match_ordered_list", None),
        ("DR-10", "expect_column_values_to_be_unique", "mal_id"),
    ]


def test_too_many_season_gaps_fail_but_a_few_are_allowed(make_clean, validator):
    """DR-5: season gaps are expected for year-only dates, but only for a few anime."""
    df = make_clean(*[{"mal_id": i, "season": None if i < 2 else "fall"} for i in range(10)])
    assert failures(validate_clean(df, 2025, 0.8, validator)) == []  # 2 gaps of 10: 80% ok
    assert failures(validate_clean(df, 2025, 0.9, validator)) == [
        ("DR-5", "expect_column_values_to_not_be_null", "season")
    ]


# --------------------------------------------------------------------------------------
# The three splits (validate_split)
# --------------------------------------------------------------------------------------
GROUP_TYPES = ["TV", "Movie", "ONA", "OVA"]  # one type per group of DR-8


def splits(make_clean, **overrides: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Valid splits: each group twice in train (2019-2020), once in validation and test."""
    ids = iter(range(1, 100))
    parts = {
        "train": make_clean(
            *[
                {"mal_id": next(ids), "type": t, "year": y}
                for t in GROUP_TYPES
                for y in (2019, 2020)
            ]
        ),
        "validation": make_clean(
            *[{"mal_id": next(ids), "type": t, "year": 2021} for t in GROUP_TYPES]
        ),
        "test": make_clean(*[{"mal_id": next(ids), "type": t, "year": 2024} for t in GROUP_TYPES]),
    }
    return {**parts, **overrides}


def check_splits(parts, validator, min_train=2, min_test=1) -> list[tuple]:
    return failures(validate_split(parts, 2020, 2022, min_train, min_test, validator))


def test_valid_splits_pass(make_clean, validator):
    results = validate_split(splits(make_clean), 2020, 2022, 2, 1, validator)
    # 3 per split + 1 overlap check + 4 groups in train + 4 in test
    assert len(results) == 9 + 1 + 8
    assert failures(results) == []


@pytest.mark.parametrize(
    ("part", "year"),
    [("train", 2021), ("validation", 2020), ("validation", 2023), ("test", 2022)],
)
def test_a_year_in_the_wrong_split_is_caught(make_clean, validator, part, year):
    """DR-7: e.g. a 2021 anime in the training file would leak the validation years."""
    parts = splits(make_clean)
    parts[part].loc[0, "year"] = year
    assert check_splits(parts, validator) == [
        ("DR-7", "expect_column_values_to_be_between", "year")
    ]


def test_an_anime_in_two_splits_is_caught(make_clean, validator):
    parts = splits(make_clean)
    parts["test"].loc[0, "mal_id"] = parts["train"].loc[0, "mal_id"]
    assert check_splits(parts, validator) == [
        ("DR-7", "expect_column_values_to_be_unique", "mal_id")
    ]


def test_a_group_with_too_few_test_anime_is_caught(make_clean, validator):
    """DR-8: with at least 2 per group required in test, every group fails (1 each)."""
    results = validate_split(splits(make_clean), 2020, 2022, 2, 2, validator)
    failed_tables = [r["table"] for r in results if not r["success"]]
    assert failed_tables == ["test: Movie", "test: ONA", "test: OVA & specials", "test: TV"]


def test_an_empty_split_is_caught(make_clean, validator):
    parts = splits(make_clean, validation=make_clean({}).iloc[0:0])
    assert ("DR-7", "expect_table_row_count_to_be_between", None) in check_splits(parts, validator)


# --------------------------------------------------------------------------------------
# Report and command
# --------------------------------------------------------------------------------------
def test_report_records_the_outcome(tmp_path, make_clean, validator):
    df = make_clean({"mal_id": 1}, {"mal_id": 2, "score": 11.0})
    path = tmp_path / "clean.json"
    ok = write_report(validate_clean(df, 2025, 0.5, validator), "anime_clean", path)
    report = json.loads(path.read_text(encoding="utf-8"))
    assert ok is False
    assert (report["success"], report["checks"], report["failed"]) == (False, 15, 1)
    bad = [r for r in report["results"] if not r["success"]][0]
    assert (bad["unexpected"], bad["examples"]) == (1, ["11.0"])
    assert b"\r\n" not in path.read_bytes()


def test_command_stops_the_pipeline_when_data_is_invalid(tmp_path, make_clean):
    """A failed expectation must give a non-zero exit code: that is what stops dvc repro."""
    data = tmp_path / "anime_clean.csv"
    report = tmp_path / "clean.json"
    make_clean({"mal_id": 1}, {"mal_id": 2, "type": "Music"}).to_csv(data, index=False)
    args = ["clean", "--input-path", str(data), "--report-path", str(report)]
    assert CliRunner().invoke(app, args).exit_code == 1
    assert json.loads(report.read_text(encoding="utf-8"))["success"] is False

    make_clean({"mal_id": 1}, {"mal_id": 2}).to_csv(data, index=False)
    assert CliRunner().invoke(app, args).exit_code == 0


def test_command_refuses_a_missing_file(tmp_path):
    result = CliRunner().invoke(app, ["split", "--input-dir", str(tmp_path)])
    assert result.exit_code != 0
    assert "file not found" in result.output
