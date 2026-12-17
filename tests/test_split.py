"""Unit tests of anime_score/split.py, the `split` stage (theory 3A Lab Pytest).

The split cuts by start year (decision 11, DR-7): train <= last_train_year, validation up to
last_val_year, test after it. These tests use made-up tables (decision 30).
"""

from __future__ import annotations

import pandas as pd
import pytest
from typer.testing import CliRunner

from anime_score.split import app, split_by_year


def table(*years: int) -> pd.DataFrame:
    """A small clean table: one anime per year given, mal_id = 1, 2, 3 ..."""
    return pd.DataFrame(
        {"mal_id": range(1, len(years) + 1), "year": years, "score": [7.0] * len(years)}
    )


def test_each_year_goes_to_the_right_group():
    """The boundaries: 2020 is train, 2021 and 2022 validation, 2023 test."""
    parts = split_by_year(table(2019, 2020, 2021, 2022, 2023, 2025), 2020, 2022)
    assert parts["train"]["year"].tolist() == [2019, 2020]
    assert parts["validation"]["year"].tolist() == [2021, 2022]
    assert parts["test"]["year"].tolist() == [2023, 2025]


def test_every_anime_lands_in_exactly_one_group():
    """No anime lost, none in two groups (no overlap = no leakage between groups)."""
    df = table(1990, 2005, 2020, 2021, 2022, 2023, 2024)
    parts = split_by_year(df, 2020, 2022)
    ids = [mal_id for part in parts.values() for mal_id in part["mal_id"]]
    assert sorted(ids) == sorted(df["mal_id"])


def test_groups_are_sorted_by_year_then_mal_id():
    """Stable order: same file content and DVC fingerprint on every run."""
    df = pd.DataFrame(
        {"mal_id": [30, 10, 20, 40, 50], "year": [2020, 2019, 2019, 2021, 2023], "score": 7.0}
    )
    assert split_by_year(df, 2020, 2022)["train"]["mal_id"].tolist() == [10, 20, 30]


@pytest.mark.parametrize(("last_train", "last_val"), [(2022, 2020), (2021, 2021)])
def test_years_in_the_wrong_order_are_refused(last_train, last_val):
    """Guard 1: swapped or equal years would leave validation empty or inverted."""
    with pytest.raises(ValueError, match="must be earlier"):
        split_by_year(table(2019, 2021, 2023), last_train, last_val)


def test_a_missing_year_is_refused():
    """Guard 2: an anime without a start year can't be placed on the timeline."""
    df = table(2019, 2021, 2023).astype({"year": "float64"})
    df.loc[1, "year"] = None
    with pytest.raises(ValueError, match="needs a start year"):
        split_by_year(df, 2020, 2022)


def test_a_table_without_a_year_column_is_refused():
    with pytest.raises(ValueError, match="needs a start year"):
        split_by_year(table(2019).drop(columns="year"), 2020, 2022)


def test_an_empty_group_is_refused_and_named():
    """Guard 3: e.g. last_val_year 2025 leaves the test group empty."""
    with pytest.raises(ValueError, match=r"empty split\(s\): \['test'\]"):
        split_by_year(table(2019, 2021, 2023), 2020, 2025)


def test_command_writes_three_files_with_lf_endings(tmp_path):
    """The `split` stage end to end, as DVC runs it."""
    clean_path = tmp_path / "anime_clean.csv"
    out_dir = tmp_path / "processed"
    table(2019, 2020, 2021, 2023).to_csv(clean_path, index=False)

    result = CliRunner().invoke(
        app,
        [
            "--input-path", str(clean_path),
            "--output-dir", str(out_dir),
            "--last-train-year", "2020",
            "--last-val-year", "2022",
        ],
    )  # fmt: skip

    assert result.exit_code == 0, result.output
    sizes = {
        name: len(pd.read_csv(out_dir / f"{name}.csv")) for name in ("train", "validation", "test")
    }
    assert sizes == {"train": 2, "validation": 1, "test": 1}
    for name in ("train", "validation", "test"):
        assert b"\r\n" not in (out_dir / f"{name}.csv").read_bytes()


def test_command_reports_a_missing_input_file(tmp_path):
    result = CliRunner().invoke(app, ["--input-path", str(tmp_path / "missing.csv")])
    assert result.exit_code != 0
