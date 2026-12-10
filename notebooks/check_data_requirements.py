"""Check the data requirement DR-8 of docs/requirements.md: enough anime in every group.

Read-only: nothing is written. The rows checked are exactly those kept by the cleaning
step, because `clean()` is imported, not copied. A group is too small if it has fewer than
100 anime in the training years or 30 in the test years: an average error measured on so
few shows is not reliable. The script ends with an error code if a group is too small.

Usage (from the project folder):
    uv run python notebooks/check_data_requirements.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

# Running a file inside notebooks/ puts notebooks/ on the import path, not the project
# folder: add it so `anime_score` is found even if the package is not installed.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from anime_score.config import RAW_DATA_DIR  # noqa: E402
from anime_score.dataset import check_clean, clean, load_raw  # noqa: E402

LAST_TRAIN_YEAR = 2020  # decision 11
LAST_VAL_YEAR = 2022  # decision 11
SPLITS = ["train", "validation", "test"]
# The four groups checked separately (PR-2). The model itself still sees the six types.
TYPE_TO_GROUP = {
    "TV": "TV",
    "Movie": "Movie",
    "ONA": "ONA",
    "OVA": "OVA & specials",
    "Special": "OVA & specials",
    "TV Special": "OVA & specials",
}
MIN_TRAIN, MIN_TEST = 100, 30


def count_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Number of anime per group (rows) and split (columns)."""
    split = pd.cut(
        df["year"],
        bins=[-float("inf"), LAST_TRAIN_YEAR, LAST_VAL_YEAR, float("inf")],
        labels=SPLITS,
    ).rename("split")
    group = df["type"].map(TYPE_TO_GROUP).rename("group")
    groups = list(dict.fromkeys(TYPE_TO_GROUP.values()))
    return pd.crosstab(group, split).reindex(index=groups, columns=SPLITS, fill_value=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", type=Path, default=RAW_DATA_DIR / "anime.csv")
    parser.add_argument("--min-votes", type=int, default=500)
    args = parser.parse_args()

    df, _ = clean(load_raw(args.csv), args.min_votes)
    check_clean(df)
    counts = count_groups(df)
    enough = (counts["train"] >= MIN_TRAIN) & (counts["test"] >= MIN_TEST)

    print(f"Cleaned anime: {len(df):,}")
    print(counts.assign(result=enough.map({True: "OK", False: "TOO FEW"})).to_string())
    print(f"Total: {counts.sum().to_dict()}")
    if not enough.all():
        sys.exit("DR-8 not met: at least one group is too small")


if __name__ == "__main__":
    main()
