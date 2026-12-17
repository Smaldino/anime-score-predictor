"""Shared helpers for the tests: small made-up tables, never the real dataset (decision 30).

Pytest loads this file automatically before the tests. A *fixture* (a function marked
with @pytest.fixture) is something a test asks for by naming it as a parameter:
`def test_x(make_raw):` receives what the fixture returns.
"""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd
import pytest


def raw_anime(**changes: object) -> dict[str, object]:
    """One valid row of the RAW Kaggle file, with some values changed.

    The defaults copy the real row of Spy x Family (mal_id 50265), so every rule of
    anime_score.dataset keeps it. A test changes only what it is about, e.g.
    raw_anime(status="Currently Airing") to test rule H.
    """
    row: dict[str, object] = {
        "mal_id": 50265,
        "title": "Spy x Family",
        "score": 8.45,
        "scored_by": 1085044.0,
        "status": "Finished Airing",
        "aired_from": "2022-04-09T00:00:00+00:00",
        "aired_string": "Apr 9, 2022 to Jun 25, 2022",
        "year": 2022.0,
        "duration": "24 min per ep",
        "type": "TV",
        "source": "Manga",
        "episodes": 12.0,
        "rating": "PG-13 - Teens 13 or older",
        "studios": "Wit Studio, CloverWorks",
        "producers": "TV Tokyo, Shueisha",
        "genres": "Action, Award Winning, Comedy",
        "themes": "Childcare, Super Power",
        "demographics": "Shounen",
    }
    row.update(changes)
    return row


@pytest.fixture
def make_raw() -> Callable[..., pd.DataFrame]:
    """Build a raw table from a few rows, each given as the changes to the default anime.

    make_raw({}, {"mal_id": 2, "type": "Music"}) -> a 2-row table: Spy x Family as it is,
    and a second anime (id 2) that is a music video.
    """

    def build(*changes: dict[str, object]) -> pd.DataFrame:
        return pd.DataFrame([raw_anime(**change) for change in changes])

    return build


def clean_anime(**changes: object) -> dict[str, object]:
    """One row of the CLEAN table (the output of `prepare`), with some values changed.

    The defaults are Spy x Family after cleaning: the columns of
    anime_score.dataset.OUTPUT_COLUMNS, "Award Winning" removed, duration in minutes.
    Used by the tests of features, evaluation and training.
    """
    row: dict[str, object] = {
        "mal_id": 50265,
        "title": "Spy x Family",
        "score": 8.45,
        "year": 2022,
        "season": "spring",
        "duration_min": 24.0,
        "type": "TV",
        "source": "Manga",
        "episodes": 12.0,
        "rating": "PG-13 - Teens 13 or older",
        "studios": "Wit Studio, CloverWorks",
        "producers": "TV Tokyo, Shueisha",
        "genres": "Action, Comedy",
        "themes": "Childcare, Super Power",
        "demographics": "Shounen",
    }
    row.update(changes)
    return row


@pytest.fixture
def make_clean() -> Callable[..., pd.DataFrame]:
    """Like make_raw, but builds a CLEAN table: make_clean({}, {"mal_id": 2, "score": 6.0})."""

    def build(*changes: dict[str, object]) -> pd.DataFrame:
        return pd.DataFrame([clean_anime(**change) for change in changes])

    return build
