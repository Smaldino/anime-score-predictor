"""Unit tests of anime_score/dataset.py, the `prepare` stage (theory 3A Lab Pytest).

Each test checks one cleaning rule or one guard on a small made-up table (decision 30).
The rule letters match the project page in Notion (decisions 9 and 16) and the
requirement IDs match docs/requirements.md.
"""

from __future__ import annotations

import json
import math

import pandas as pd
import pytest
from typer import BadParameter
from typer.testing import CliRunner

from anime_score import dataset
from anime_score.dataset import (
    OUTPUT_COLUMNS,
    app,
    check_clean,
    clean,
    has_label,
    is_year_only,
    load_raw,
    parse_duration_minutes,
    remove_labels,
)

MIN_VOTES = 500
# An empty number cell, as pandas reads it from a CSV (not None).
NAN = float("nan")


def cleaned(make_raw, *changes: dict[str, object]) -> pd.DataFrame:
    """Run the cleaning on a few made-up rows and return the clean table only."""
    clean_df, _ = clean(make_raw(*changes), MIN_VOTES)
    return clean_df


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "minutes"),
    [
        ("24 min per ep", 24.0),
        ("1 hr 55 min", 115.0),
        ("2 hr", 120.0),
        ("30 sec", 0.5),
        ("1 HR 5 MIN", 65.0),  # the units are read in any case
        ("1 hr 30 min 30 sec", 90.5),
    ],
)
def test_duration_text_becomes_minutes(text, minutes):
    """Rule G: the duration text becomes a number of minutes."""
    assert parse_duration_minutes(text) == minutes


@pytest.mark.parametrize("text", ["Unknown", "", None, float("nan"), 24])
def test_duration_without_a_readable_value_is_a_gap(text):
    """Rule G: no readable duration gives a gap (NaN), filled later in features.py."""
    assert math.isnan(parse_duration_minutes(text))


def test_has_label_matches_whole_entries_only():
    """Rule D relies on it: only an exact entry of the list counts."""
    assert has_label("Comedy, Hentai", "Hentai")
    assert not has_label("Comedy, Hentaix", "Hentai")
    assert not has_label("Hentai Studio", "Hentai")
    assert not has_label(float("nan"), "Hentai")


def test_remove_labels_keeps_the_other_entries():
    """Rule E: "Award Winning" disappears, the other genres stay in their order."""
    labels = ("Award Winning",)
    assert remove_labels("Action, Award Winning, Comedy", labels) == "Action, Comedy"
    assert remove_labels("Action, Comedy", labels) == "Action, Comedy"


def test_remove_labels_leaves_a_gap_when_nothing_is_left():
    """Rule E: an anime whose only genre was "Award Winning" gets a gap, not ""."""
    assert math.isnan(remove_labels("Award Winning", ("Award Winning",)))
    assert math.isnan(remove_labels(float("nan"), ("Award Winning",)))


def test_is_year_only_spots_dates_known_only_by_year():
    """Rule B: "1969" and "1969 to 1970" are year-only; a full date is not."""
    texts = pd.Series(["1969", "1969 to 1970", "Apr 9, 2022 to Jun 25, 2022", None])
    assert is_year_only(texts).tolist() == [True, True, False, False]


# --------------------------------------------------------------------------------------
# The rules that remove rows (clean)
# --------------------------------------------------------------------------------------
def test_valid_anime_survives_with_the_allowed_columns_only(make_raw):
    """DR-4: the output has exactly the allowed columns, in order; no post-airing column."""
    result = cleaned(make_raw, {})
    assert len(result) == 1
    assert list(result.columns) == OUTPUT_COLUMNS
    for leaky in ("scored_by", "status", "members", "licensors", "duration"):
        assert leaky not in result.columns


def test_duplicate_mal_id_is_kept_once(make_raw):
    """Dedup: the same anime twice becomes one row (the first)."""
    result = cleaned(make_raw, {"title": "first"}, {"title": "second"})
    assert result["title"].tolist() == ["first"]


def test_anime_without_score_is_removed(make_raw):
    """No score, nothing to learn from."""
    result = cleaned(make_raw, {}, {"mal_id": 2, "score": None})
    assert result["mal_id"].tolist() == [50265]


def test_vote_threshold_keeps_500_and_removes_499(make_raw):
    """Rule A: at least `min_votes` votes (DR-2); the boundary value itself is kept."""
    result = cleaned(make_raw, {"mal_id": 1, "scored_by": 500}, {"mal_id": 2, "scored_by": 499})
    assert result["mal_id"].tolist() == [1]


@pytest.mark.parametrize("kind", ["Music", "CM", "PV"])
def test_non_show_types_are_removed(make_raw, kind):
    """Rule C: music videos, commercials and promotional videos are not shows."""
    assert cleaned(make_raw, {"type": kind}).empty


@pytest.mark.parametrize("kind", ["TV", "Movie", "OVA", "ONA", "Special", "TV Special"])
def test_the_six_show_types_are_kept(make_raw, kind):
    """Rule C: the six real show types stay."""
    assert len(cleaned(make_raw, {"type": kind})) == 1


def test_adult_titles_are_removed_by_rating_or_by_genre(make_raw):
    """Rule D: the "Rx" rating, or the "Hentai" genre without that rating."""
    result = cleaned(
        make_raw,
        {"mal_id": 1},
        {"mal_id": 2, "rating": "Rx - Hentai"},
        {"mal_id": 3, "genres": "Comedy, Hentai"},
        {"mal_id": 4, "rating": None},  # an empty rating is not adult
    )
    assert result["mal_id"].tolist() == [1, 4]


@pytest.mark.parametrize("status", ["Currently Airing", "Not yet aired"])
def test_only_finished_shows_are_kept(make_raw, status):
    """Rule H: the score of a show still on air can change."""
    assert cleaned(make_raw, {"status": status}).empty


# --------------------------------------------------------------------------------------
# The rules that change values (clean)
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("aired_from", "season"),
    [
        ("2022-01-08T00:00:00+00:00", "winter"),
        ("2022-04-09T00:00:00+00:00", "spring"),
        ("2022-07-02T00:00:00+00:00", "summer"),
        ("2022-12-31T00:00:00+00:00", "fall"),
    ],
)
def test_season_comes_from_the_start_month(make_raw, aired_from, season):
    """Rule B: Jan-Mar winter, Apr-Jun spring, Jul-Sep summer, Oct-Dec fall."""
    result = cleaned(make_raw, {"aired_from": aired_from})
    assert result.loc[0, "season"] == season
    assert result.loc[0, "year"] == 2022


def test_year_only_date_gets_a_year_but_no_season(make_raw):
    """Rule B: stored as 1 January, but it must not become a winter show."""
    result = cleaned(
        make_raw,
        {"aired_from": "1992-01-01T00:00:00+00:00", "aired_string": "1992", "year": NAN},
    )
    assert result.loc[0, "year"] == 1992
    assert pd.isna(result.loc[0, "season"])


def test_year_falls_back_to_the_year_column(make_raw):
    """Rule B: no readable start date, so the `year` column is used."""
    result = cleaned(make_raw, {"aired_from": None, "aired_string": None, "year": 2001.0})
    assert result.loc[0, "year"] == 2001
    assert pd.isna(result.loc[0, "season"])


def test_anime_without_any_year_is_removed(make_raw):
    """Rule B: without a year the time-based split is impossible."""
    assert cleaned(make_raw, {"aired_from": None, "aired_string": None, "year": NAN}).empty


def test_duration_and_award_genre_are_converted(make_raw):
    """Rule G gives minutes; rule E removes "Award Winning" from the genres."""
    result = cleaned(make_raw, {"duration": "1 hr 5 min per ep"})
    assert result.loc[0, "duration_min"] == 65.0
    assert result.loc[0, "genres"] == "Action, Comedy"


def test_output_is_sorted_by_year_then_mal_id(make_raw):
    """Same input, same order, same file bytes, same DVC fingerprint (1A.15)."""
    result = cleaned(
        make_raw,
        {"mal_id": 30, "aired_from": "2020-04-01T00:00:00+00:00"},
        {"mal_id": 20, "aired_from": "2019-04-01T00:00:00+00:00"},
        {"mal_id": 10, "aired_from": "2020-04-01T00:00:00+00:00"},
    )
    assert result["mal_id"].tolist() == [20, 10, 30]
    assert result.index.tolist() == [0, 1, 2]


def test_funnel_records_what_each_rule_removed(make_raw):
    """The funnel goes to the report and the Dataset Card: it must add up."""
    raw = make_raw({"mal_id": 1}, {"mal_id": 2, "type": "Music"}, {"mal_id": 3, "score": None})
    _, funnel = clean(raw, MIN_VOTES)
    removed = {step["step"]: step["removed"] for step in funnel}
    assert funnel[0] == {"step": "raw titles", "rows": 3, "removed": 0}
    assert removed["has a score"] == 1
    assert removed["C: real shows only"] == 1
    assert funnel[-1]["rows"] == 1
    assert sum(step["removed"] for step in funnel) == 3 - 1


# --------------------------------------------------------------------------------------
# The guards (check_clean = DR-10, load_raw)
# --------------------------------------------------------------------------------------
def test_check_clean_accepts_a_valid_table(make_raw):
    check_clean(cleaned(make_raw, {"mal_id": 1}, {"mal_id": 2}))  # no error = pass


@pytest.mark.parametrize(
    ("break_it", "message"),
    [
        (lambda df: df.assign(mal_id=[1, 1]), "mal_id is missing or repeated"),
        (lambda df: df.assign(score=[7.0, 11.0]), "score missing or outside"),
        (lambda df: df.assign(score=[7.0, None]), "score missing or outside"),
        (lambda df: df.assign(type=["TV", "Music"]), "unexpected type"),
        (lambda df: df.assign(year=[2022, None]), "start year missing"),
        (lambda df: df.iloc[0:0], "no rows left"),
        (lambda df: df.assign(members=[1, 2]), "columns differ"),
        (lambda df: df.drop(columns="season"), "columns differ"),
    ],
)
def test_check_clean_stops_an_invalid_table(make_raw, break_it, message):
    """DR-10: each kind of invalid table is refused, with a message naming the problem."""
    valid = cleaned(make_raw, {"mal_id": 1}, {"mal_id": 2})
    with pytest.raises(ValueError, match=message):
        check_clean(break_it(valid))


def test_load_raw_refuses_a_missing_file(tmp_path):
    with pytest.raises(BadParameter, match="raw file not found"):
        load_raw(tmp_path / "missing.csv")


def test_load_raw_refuses_a_file_without_the_expected_columns(tmp_path, make_raw):
    path = tmp_path / "anime.csv"
    make_raw({}).drop(columns=["aired_from"]).to_csv(path, index=False)
    with pytest.raises(BadParameter, match="aired_from"):
        load_raw(path)


# --------------------------------------------------------------------------------------
# The whole command, as DVC runs it
# --------------------------------------------------------------------------------------
def test_command_writes_the_clean_csv_and_the_report(tmp_path, make_raw):
    """The `prepare` stage end to end, on a 3-row file, with --min-votes from the pipeline."""
    raw_path = tmp_path / "anime.csv"
    out_path = tmp_path / "interim" / "anime_clean.csv"
    report_path = tmp_path / "prepare_report.json"
    make_raw(
        {"mal_id": 1, "scored_by": 900},
        {"mal_id": 2, "scored_by": 700},  # removed by --min-votes 800
        {"mal_id": 3, "status": "Currently Airing"},
    ).to_csv(raw_path, index=False)

    result = CliRunner().invoke(
        app,
        [
            "--input-path", str(raw_path),
            "--output-path", str(out_path),
            "--report-path", str(report_path),
            "--min-votes", "800",
        ],
    )  # fmt: skip

    assert result.exit_code == 0, result.output
    assert pd.read_csv(out_path)["mal_id"].tolist() == [1]
    # LF line endings on every OS: DVC fingerprints files byte by byte.
    assert b"\r\n" not in out_path.read_bytes()
    assert b"\r\n" not in report_path.read_bytes()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["min_votes"] == 800
    assert report["rows_out"] == 1
    assert report["rows_per_year"] == {"2022": 1}


def test_command_refuses_a_negative_vote_threshold(tmp_path):
    result = CliRunner().invoke(app, ["--min-votes", "-1"])
    assert result.exit_code != 0


def test_the_rule_settings_have_the_agreed_values():
    """A change to a rule must be a deliberate decision, not an accident."""
    assert dataset.KEEP_TYPES == ("TV", "Movie", "OVA", "ONA", "Special", "TV Special")
    assert dataset.POST_AIRING_GENRES == ("Award Winning",)
    assert dataset.FINISHED_STATUS == "Finished Airing"
    assert dataset.SCORE_RANGE == (1.0, 10.0)
