"""Clean the raw MyAnimeList snapshot into the dataset the model is allowed to see.

This is the project's *prepare* step (it becomes the `prepare` stage of the DVC
pipeline in Milestone 2). It reads the raw Kaggle CSV, applies the cleaning rules
agreed in the project page, and writes a new CSV. The raw file is never modified.

Rules applied, in order (letters match the project page in Notion):
    dedup  drop repeated rows of the same anime (same `mal_id`)
    score  keep only titles that have a score (the target)
    A      keep only titles with at least `min_votes` votes (reliable labels);
           the vote count is used to choose rows, then dropped (never a feature)
    C      keep only real shows: TV, Movie, OVA, ONA, Special, TV Special
    D      drop adult titles (rating "Rx - Hentai")
    B      year and season taken from the start date `aired_from`
           (the `year`/`season` columns are ~73% empty); rows with no year are dropped
    G      `duration` text ("1 hr 5 min per ep") turned into minutes (65.0)
    E      keep only pre-airing feature columns; `licensors` and every
           post-airing column (members, rank, popularity, ...) are left out

What is deliberately NOT done here: filling gaps (rule F) and encoding lists such as
genres. Those need statistics (e.g. the typical episode count) that must be learned
from the training years only, so they belong to the `features` step, after the split.
Doing them here, on all years at once, would leak information from the test years.

Usage (from the project folder):
    uv run python -m anime_score.dataset
    uv run python -m anime_score.dataset --min-votes 1000
    uv run python -m anime_score.dataset --input-path data/raw/anime.csv \
        --output-path data/interim/anime_clean.csv
"""

from __future__ import annotations

import json
from pathlib import Path
import re

from loguru import logger
import pandas as pd
import typer

from anime_score.config import INTERIM_DATA_DIR, RAW_DATA_DIR, REPORTS_DIR

app = typer.Typer(add_completion=False)

# --------------------------------------------------------------------------------------
# Rule settings. Kept as named constants so tests (Milestone 3) and the Dataset Card can
# refer to them; `min_votes` moves to params.yaml when DVC is added (Milestone 2).
# --------------------------------------------------------------------------------------
TARGET = "score"
VOTES = "scored_by"
KEEP_TYPES = ("TV", "Movie", "OVA", "ONA", "Special", "TV Special")  # rule C
ADULT_RATING_PREFIX = "Rx"  # rule D: "Rx - Hentai"

# Identifier columns: kept for traceability (which anime is this row?), never features.
ID_COLUMNS = ["mal_id", "title"]
# Pre-airing columns copied as they are (rule E). `licensors` is excluded on purpose.
FEATURE_COLUMNS = [
    "type",
    "source",
    "episodes",
    "rating",
    "studios",
    "producers",
    "genres",
    "themes",
    "demographics",
]
# Every column the raw file must contain for this script to work.
REQUIRED_COLUMNS = [*ID_COLUMNS, TARGET, VOTES, "aired_from", "year", "duration", *FEATURE_COLUMNS]

# Month of the start date -> anime season (the convention MyAnimeList uses).
MONTH_TO_SEASON = {
    1: "winter",
    2: "winter",
    3: "winter",
    4: "spring",
    5: "spring",
    6: "spring",
    7: "summer",
    8: "summer",
    9: "summer",
    10: "fall",
    11: "fall",
    12: "fall",
}

_DURATION_PART = re.compile(r"(\d+(?:\.\d+)?)\s*(hr|min|sec)", re.IGNORECASE)
_UNIT_TO_MINUTES = {"hr": 60.0, "min": 1.0, "sec": 1.0 / 60.0}


def parse_duration_minutes(text: object) -> float:
    """Rule G: turn a MyAnimeList duration string into minutes.

    Examples: "24 min per ep" -> 24.0, "1 hr 55 min" -> 115.0, "30 sec" -> 0.5.
    "Unknown", empty or unparseable values -> NaN (a gap, filled later in `features`).
    """
    if not isinstance(text, str):
        return float("nan")
    parts = _DURATION_PART.findall(text)
    if not parts:
        return float("nan")
    return round(sum(float(value) * _UNIT_TO_MINUTES[unit.lower()] for value, unit in parts), 2)


def load_raw(path: Path) -> pd.DataFrame:
    """Read the raw CSV and stop with a clear message if it is not the expected file."""
    if not path.is_file():
        raise typer.BadParameter(f"raw file not found: {path}")
    df = pd.read_csv(path, low_memory=False)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise typer.BadParameter(f"columns missing from {path.name}: {missing}")
    return df


def clean(raw: pd.DataFrame, min_votes: int) -> tuple[pd.DataFrame, list[dict]]:
    """Apply the rules in order. Returns the clean table and the filter funnel.

    The funnel records how many rows each rule removed; it is saved next to the output
    and goes into the Dataset Card.
    """
    funnel: list[dict] = []

    def record(step: str, frame: pd.DataFrame) -> None:
        before = funnel[-1]["rows"] if funnel else len(frame)
        funnel.append({"step": step, "rows": len(frame), "removed": before - len(frame)})

    record("raw titles", raw)
    df = raw.drop_duplicates(subset="mal_id").copy()
    record("no duplicate mal_id", df)

    df = df[df[TARGET].notna()]
    record("has a score", df)

    df = df[df[VOTES] >= min_votes]  # rule A
    record(f"A: at least {min_votes} votes", df)

    df = df[df["type"].isin(KEEP_TYPES)]  # rule C
    record("C: real shows only", df)

    is_adult = df["rating"].fillna("").str.startswith(ADULT_RATING_PREFIX)
    df = df[~is_adult]  # rule D
    record("D: no adult titles", df)

    # Rule B: year and season from the start date; fall back to the `year` column.
    start = pd.to_datetime(df["aired_from"], errors="coerce", utc=True)
    df = df.assign(
        year=start.dt.year.fillna(df["year"]),
        season=start.dt.month.map(MONTH_TO_SEASON),
    )
    df = df[df["year"].notna()]
    record("B: start year known", df)

    df = df.assign(duration_min=df["duration"].map(parse_duration_minutes))  # rule G

    # Rule E: keep identifiers, target and pre-airing features only, in a fixed order.
    columns = [*ID_COLUMNS, TARGET, "year", "season", "duration_min", *FEATURE_COLUMNS]
    clean_df = df[columns].astype({"year": "int64"}).sort_values(["year", "mal_id"])
    return clean_df.reset_index(drop=True), funnel


@app.command()
def main(
    input_path: Path = RAW_DATA_DIR / "anime.csv",
    output_path: Path = INTERIM_DATA_DIR / "anime_clean.csv",
    report_path: Path = REPORTS_DIR / "prepare_report.json",
    min_votes: int = typer.Option(500, min=0, help="Rule A: minimum number of votes."),
) -> None:
    """Clean the raw snapshot and write the cleaned CSV plus a small JSON report."""
    logger.info(f"Reading {input_path}")
    raw = load_raw(input_path)

    clean_df, funnel = clean(raw, min_votes)
    for step in funnel:
        logger.info(f"{step['step']:<32} {step['rows']:>7,} rows  (-{step['removed']:,})")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(output_path, index=False)

    # Small machine-readable summary: becomes a DVC metrics file in Milestone 2.
    per_year = clean_df["year"].value_counts().sort_index()
    report = {
        "min_votes": min_votes,
        "rows_out": len(clean_df),
        "funnel": funnel,
        "rows_per_year": {str(year): int(n) for year, n in per_year.items()},
        "missing_share": clean_df.isna().mean().round(4).to_dict(),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    logger.success(f"Wrote {len(clean_df):,} rows to {output_path} (report: {report_path})")


if __name__ == "__main__":
    app()