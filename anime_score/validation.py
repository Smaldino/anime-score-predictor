"""Data validation with Great Expectations: stop bad data before it reaches a model.

Two DVC stages (decision 29, theory 3B Great Expectations):

    validate_clean   after `prepare`, on data/interim/anime_clean.csv
                     DR-3 real shows only, no adult titles · DR-4 allowed columns, no
                     "Award Winning" · DR-5 year and season · DR-10 valid cleaned file
    validate_split   after `split`, on data/processed/{train,validation,test}.csv
                     DR-7 each split holds only its own years, no anime in two splits ·
                     DR-8 each of the four groups has enough anime in train and test

`dataset.check_clean` already stops `prepare` on the worst problems (DR-10). These suites
are the second, independent check, written as *expectations*: declarative statements
about the data ("score is between 1 and 10") that Great Expectations tests and reports
one by one. Each expectation carries the requirement it checks in `meta["rule"]`.

Each stage writes a JSON report to reports/data_validation/ and exits with an error if
any expectation fails, so `dvc repro` stops: `split` depends on the clean report and
`train` on the split report.

Usage:
    python -m anime_score.validation clean
    python -m anime_score.validation split --last-train-year 2020 --last-val-year 2022
"""

from __future__ import annotations

import json
from pathlib import Path

import great_expectations as gx
import great_expectations.expectations as gxe
from loguru import logger
import pandas as pd
import typer

from anime_score.config import INTERIM_DATA_DIR, PROCESSED_DATA_DIR, REPORTS_DIR
from anime_score.dataset import (
    ADULT_GENRE,
    ADULT_RATING_PREFIX,
    KEEP_TYPES,
    OUTPUT_COLUMNS,
    POST_AIRING_GENRES,
    SCORE_RANGE,
)
from anime_score.evaluation import TYPE_TO_GROUP
from anime_score.split import SPLITS

app = typer.Typer(add_completion=False)

REPORT_DIR = REPORTS_DIR / "data_validation"
SEASONS = ("winter", "spring", "summer", "fall")
FIRST_YEAR = 1900  # no anime started earlier; a smaller year is a parsing error
# A label of a list column ("A, B, C"): the whole entry, not part of a longer name.
_BANNED_GENRES = "|".join([ADULT_GENRE, *POST_AIRING_GENRES])
# Non-capturing groups (?:...): pandas warns about capturing groups in str.contains.
BANNED_GENRE_PATTERN = rf"(?:^|, )(?:{_BANNED_GENRES})(?:, |$)"


def expectation(kind: type, rule: str, **settings: object) -> gxe.Expectation:
    """One expectation, tagged with the requirement it checks (shown in the report)."""
    return kind(**settings, meta={"rule": rule})


def clean_expectations(last_year: int, min_season_share: float) -> list[gxe.Expectation]:
    """The suite for the cleaned table (output of `prepare`)."""
    e = expectation
    return [
        e(gxe.ExpectTableColumnsToMatchOrderedList, "DR-4", column_list=OUTPUT_COLUMNS),
        e(gxe.ExpectTableRowCountToBeBetween, "DR-10", min_value=1),
        e(gxe.ExpectColumnValuesToNotBeNull, "DR-10", column="mal_id"),
        e(gxe.ExpectColumnValuesToBeUnique, "DR-10", column="mal_id"),
        e(gxe.ExpectColumnValuesToNotBeNull, "DR-10", column="score"),
        e(
            gxe.ExpectColumnValuesToBeBetween,
            "DR-10",
            column="score",
            min_value=SCORE_RANGE[0],
            max_value=SCORE_RANGE[1],
        ),
        e(gxe.ExpectColumnValuesToBeInSet, "DR-3", column="type", value_set=list(KEEP_TYPES)),
        e(
            gxe.ExpectColumnValuesToNotMatchRegex,
            "DR-3",
            column="rating",
            regex=f"^{ADULT_RATING_PREFIX}",
        ),
        e(
            gxe.ExpectColumnValuesToNotMatchRegex,
            "DR-3, DR-4",
            column="genres",
            regex=BANNED_GENRE_PATTERN,
        ),
        e(gxe.ExpectColumnValuesToNotBeNull, "DR-10", column="year"),
        e(
            gxe.ExpectColumnValuesToBeBetween,
            "DR-5",
            column="year",
            min_value=FIRST_YEAR,
            max_value=last_year,
        ),
        e(gxe.ExpectColumnValuesToBeInSet, "DR-5", column="season", value_set=list(SEASONS)),
        # A season gap is allowed (year-only dates, DR-5), but only for a few anime.
        e(
            gxe.ExpectColumnValuesToNotBeNull,
            "DR-5",
            column="season",
            mostly=min_season_share,
        ),
        e(
            gxe.ExpectColumnValuesToBeBetween,
            "DR-5",
            column="duration_min",
            min_value=0,
            strict_min=True,
        ),
        e(gxe.ExpectColumnValuesToBeBetween, "FR-5", column="episodes", min_value=1),
    ]


def split_expectations(first: int | None, last: int | None) -> list[gxe.Expectation]:
    """The suite for one split: its own years only (DR-7). None = no limit on that side."""
    e = expectation
    return [
        e(gxe.ExpectTableColumnsToMatchOrderedList, "DR-4", column_list=OUTPUT_COLUMNS),
        e(gxe.ExpectTableRowCountToBeBetween, "DR-7", min_value=1),
        e(
            gxe.ExpectColumnValuesToBeBetween,
            "DR-7",
            column="year",
            min_value=first,
            max_value=last,
        ),
    ]


class Validator:
    """Runs expectation suites on pandas tables with an in-memory Great Expectations context.

    Ephemeral context: nothing is written to a gx/ folder, and the results go into our own
    JSON report, which DVC tracks.
    """

    def __init__(self) -> None:
        self._context = gx.get_context(mode="ephemeral")
        source = self._context.data_sources.add_pandas("tables")
        self._batches = source.add_dataframe_asset("table").add_batch_definition_whole_dataframe(
            "whole table"
        )

    def run(
        self, table_name: str, df: pd.DataFrame, expectations: list[gxe.Expectation]
    ) -> list[dict[str, object]]:
        """Check every expectation on `df`; one result line per expectation."""
        suite = gx.ExpectationSuite(name=table_name, expectations=expectations)
        batch = self._batches.get_batch(batch_parameters={"dataframe": df})
        outcome = batch.validate(suite)
        return [_result_line(table_name, result) for result in outcome.results]


def _result_line(table_name: str, result: object) -> dict[str, object]:
    """The part of one Great Expectations result worth keeping in the report."""
    config = result.expectation_config
    details = result.result or {}
    return {
        "table": table_name,
        "check": config.type,
        "column": config.kwargs.get("column"),
        "rule": (config.meta or {}).get("rule"),
        "success": bool(result.success),
        "unexpected": details.get("unexpected_count"),
        "examples": [str(v) for v in (details.get("partial_unexpected_list") or [])[:5]],
        "observed": _plain(details.get("observed_value")),
    }


def _plain(value: object) -> object:
    """JSON-friendly copy of an observed value (numbers, text, short lists)."""
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value[:20]]
    return str(value)


def validate_clean(
    df: pd.DataFrame, last_year: int, min_season_share: float, validator: Validator
) -> list[dict[str, object]]:
    return validator.run("anime_clean", df, clean_expectations(last_year, min_season_share))


def validate_split(
    parts: dict[str, pd.DataFrame],
    last_train_year: int,
    last_val_year: int,
    min_train_per_group: int,
    min_test_per_group: int,
    validator: Validator,
) -> list[dict[str, object]]:
    """DR-7 years and no overlap; DR-8 enough anime per group in train and test."""
    years = {
        "train": (None, last_train_year),
        "validation": (last_train_year + 1, last_val_year),
        "test": (last_val_year + 1, None),
    }
    results = []
    for name in SPLITS:
        results += validator.run(name, parts[name], split_expectations(*years[name]))

    # DR-7: an anime in two splits would leak the test years into training.
    every_id = pd.concat([parts[name][["mal_id"]] for name in SPLITS], ignore_index=True)
    unique = expectation(gxe.ExpectColumnValuesToBeUnique, "DR-7", column="mal_id")
    results += validator.run("all splits", every_id, [unique])

    # DR-8: each group needs enough anime for its own check (PR-2).
    minimum = {"train": min_train_per_group, "test": min_test_per_group}
    for name, min_rows in minimum.items():
        group_of = parts[name]["type"].map(TYPE_TO_GROUP)
        for group in sorted(set(TYPE_TO_GROUP.values())):
            rows = parts[name][group_of == group]
            count = expectation(gxe.ExpectTableRowCountToBeBetween, "DR-8", min_value=min_rows)
            results += validator.run(f"{name}: {group}", rows, [count])
    return results


def write_report(results: list[dict[str, object]], suite: str, path: Path) -> bool:
    """Save the JSON report (LF line endings, for DVC) and log any failure."""
    failed = [r for r in results if not r["success"]]
    report = {
        "suite": suite,
        "success": not failed,
        "checks": len(results),
        "failed": len(failed),
        "results": results,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    for r in failed:
        where = f"{r['table']}.{r['column']}" if r["column"] else r["table"]
        logger.error(
            f"FAILED {r['rule']}: {r['check']} on {where} (unexpected: {r['unexpected']})"
        )
    return not failed


def _read(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise typer.BadParameter(f"file not found: {path} (run `dvc repro`)")
    return pd.read_csv(path)


@app.command()
def clean(
    input_path: Path = INTERIM_DATA_DIR / "anime_clean.csv",
    report_path: Path = REPORT_DIR / "clean.json",
    last_year: int = typer.Option(2025, help="Latest start year in the snapshot (DR-1)."),
    min_season_share: float = typer.Option(
        0.95, min=0.0, max=1.0, help="Share of anime that must have a season (DR-5)."
    ),
) -> None:
    """Check the cleaned table; stop the pipeline if an expectation fails."""
    results = validate_clean(_read(input_path), last_year, min_season_share, Validator())
    if not write_report(results, "anime_clean", report_path):
        raise typer.Exit(code=1)
    logger.success(f"Cleaned data valid: {len(results)} expectations met")


@app.command()
def split(
    input_dir: Path = PROCESSED_DATA_DIR,
    report_path: Path = REPORT_DIR / "split.json",
    last_train_year: int = typer.Option(2020, help="Last start year in the training set."),
    last_val_year: int = typer.Option(2022, help="Last start year in the validation set."),
    min_train_per_group: int = typer.Option(100, min=1, help="DR-8: anime per group, train."),
    min_test_per_group: int = typer.Option(30, min=1, help="DR-8: anime per group, test."),
) -> None:
    """Check the three splits; stop the pipeline if an expectation fails."""
    parts = {name: _read(input_dir / f"{name}.csv") for name in SPLITS}
    results = validate_split(
        parts,
        last_train_year,
        last_val_year,
        min_train_per_group,
        min_test_per_group,
        Validator(),
    )
    if not write_report(results, "splits", report_path):
        raise typer.Exit(code=1)
    logger.success(f"Splits valid: {len(results)} expectations met")


if __name__ == "__main__":
    app()
