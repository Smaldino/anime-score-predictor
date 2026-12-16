"""First look at the MyAnimeList July 2025 snapshot (Phase 0 of the SEAES exam project).

Purpose
    Answer the three data questions still open before Milestone 1:
      1. How many scored titles fall in each year?  -> fixes the time-based split cut-offs.
      2. How are vote counts (scored_by) distributed? -> fixes the minimum-vote threshold.
      3. How complete are the pre-airing feature columns? -> tells us what needs imputing.

    Read-only: the script never modifies the CSV. It prints a plain-text report and,
    with --out, also writes it to a file you can paste into docs/ later.

Usage (from WSL, no install needed thanks to uv):
    uv run --with pandas python first_look.py path/to/anime.csv
    uv run --with pandas python first_look.py path/to/anime.csv --out first_look.txt
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys

import pandas as pd

# Target column and the columns we plan to use as features (known before airing).
TARGET = "score"
PRE_AIRING_FEATURES = [
    "type",
    "source",
    "episodes",
    "duration",
    "rating",
    "season",
    "year",
    "studios",
    "producers",
    "licensors",
    "genres",
    "themes",
    "demographics",
    "aired_from",
]
# Post-airing columns: they leak the target, so they are only inspected, never used as features.
LEAKAGE_COLUMNS = [
    "scored_by",
    "rank",
    "popularity",
    "members",
    "favorites",
    "status",
    "airing",
    "aired_to",
]
# Vote thresholds to compare when choosing the label-quality filter.
VOTE_THRESHOLDS = [0, 100, 500, 1_000, 5_000]


def section(title: str) -> None:
    """Print a visible section header so the report is easy to scan."""
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def load(path: Path) -> pd.DataFrame:
    """Load the CSV and fail early with a clear message if it is not the expected file."""
    if not path.is_file():
        sys.exit(f"ERROR: file not found: {path}")
    df = pd.read_csv(path, low_memory=False)
    missing = [
        c for c in [TARGET, "year", "scored_by", *PRE_AIRING_FEATURES] if c not in df.columns
    ]
    if missing:
        # Column names differ between MAL exports: report them instead of guessing.
        sys.exit(
            f"ERROR: expected columns not found: {missing}\nColumns present: {list(df.columns)}"
        )
    return df


def with_year(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with a usable year.

    `year` is often empty for non-TV entries (movies, OVAs); fall back to the year of
    `aired_from`, which is still pre-airing information (the announced start date).
    """
    out = df.copy()
    fallback = pd.to_datetime(out["aired_from"], errors="coerce", utc=True).dt.year
    out["year_filled"] = out["year"].fillna(fallback)
    return out


def report(df: pd.DataFrame) -> None:
    section("1. Shape")
    print(f"Rows: {len(df):,} | Columns: {df.shape[1]}")

    section("2. Target (score)")
    scored = df[df[TARGET].notna()]
    print(f"Titles with a score: {len(scored):,} ({len(scored) / len(df):.1%})")
    print(scored[TARGET].describe().round(3).to_string())

    section("3. Vote counts (scored_by) among scored titles -> minimum-vote threshold")
    print(
        scored["scored_by"].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).round(0).to_string()
    )
    print("\nTitles kept at each threshold:")
    for t in VOTE_THRESHOLDS:
        print(f"  scored_by >= {t:>5}: {int((scored['scored_by'] >= t).sum()):>6,}")

    section("4. Scored titles per year -> time-based split cut-offs")
    years = with_year(scored)
    print(f"Scored titles with no usable year: {int(years['year_filled'].isna().sum()):,}")
    counts = years["year_filled"].dropna().astype(int).value_counts().sort_index()
    recent = counts[counts.index >= 2000]
    print(recent.to_string())
    print(f"\nBefore 2000: {int(counts[counts.index < 2000].sum()):,} titles")
    for label, lo, hi in [
        ("train <= 2021", None, 2021),
        ("val 2022-2023", 2022, 2023),
        ("test 2024-2025", 2024, 2025),
    ]:
        mask = pd.Series(True, index=counts.index)
        if lo is not None:
            mask &= counts.index >= lo
        mask &= counts.index <= hi
        print(f"  Proposed {label}: {int(counts[mask].sum()):,} titles")

    section("5. Missing values in pre-airing feature columns (scored titles)")
    na = scored[PRE_AIRING_FEATURES].isna().mean().sort_values(ascending=False)
    print((na * 100).round(1).astype(str).add(" %").to_string())

    section("6. Categorical features: distinct values and top 5")
    for col in ["type", "source", "rating", "season", "demographics"]:
        vc = scored[col].value_counts(dropna=False)
        print(f"\n{col} ({vc.size} distinct)")
        print(vc.head(5).to_string())

    section("7. Multi-value text columns (sample) -> how lists are encoded")
    for col in ["genres", "themes", "studios"]:
        print(f"{col}: {scored[col].dropna().head(3).tolist()}")

    section("8. Leakage columns present (inspected only, never used as features)")
    print([c for c in LEAKAGE_COLUMNS if c in df.columns])


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("csv", type=Path, help="path to the MyAnimeList CSV")
    parser.add_argument("--out", type=Path, help="optional file to save the report to")
    args = parser.parse_args()

    df = load(args.csv)
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        report(df)
    text = buffer.getvalue()
    print(text)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
        print(f"\nReport saved to {args.out}")


if __name__ == "__main__":
    main()
