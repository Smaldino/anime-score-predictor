"""Split the cleaned anime by start year: learn from the past, test on the future.

Decision 11 and DR-7 in docs/requirements.md:

    train        start year <= last_train_year              (default 2020)
    validation   last_train_year < year <= last_val_year     (2021-2022): compare models
    test         year > last_val_year                        (2023-2025): used once,
                                                             by `final_test` only

A time-based split instead of a random one: the model always predicts new shows from
old ones, so a random split would let it peek at future trends (theory 3A.9, 3A.10).
The split is deterministic, so every run gives the same three files (2A.18).

Usage:
    python -m anime_score.split --last-train-year 2020 --last-val-year 2022
"""

from __future__ import annotations

from pathlib import Path

from loguru import logger
import pandas as pd
import typer

from anime_score.config import INTERIM_DATA_DIR, PROCESSED_DATA_DIR

app = typer.Typer(add_completion=False)

SPLITS = ("train", "validation", "test")


def split_by_year(
    df: pd.DataFrame, last_train_year: int, last_val_year: int
) -> dict[str, pd.DataFrame]:
    """Return the three splits as {"train": ..., "validation": ..., "test": ...}."""
    if last_train_year >= last_val_year:
        raise ValueError("last_train_year must be earlier than last_val_year")
    if "year" not in df.columns or df["year"].isna().any():
        raise ValueError("every row needs a start year (DR-10)")
    year = df["year"]
    parts = {
        "train": df[year <= last_train_year],
        "validation": df[(year > last_train_year) & (year <= last_val_year)],
        "test": df[year > last_val_year],
    }
    empty = [name for name, part in parts.items() if part.empty]
    if empty:
        raise ValueError(f"empty split(s): {empty}; check the split years")
    # Stable order: same file content, same DVC hash, on every run.
    return {name: part.sort_values(["year", "mal_id"]) for name, part in parts.items()}


@app.command()
def main(
    input_path: Path = INTERIM_DATA_DIR / "anime_clean.csv",
    output_dir: Path = PROCESSED_DATA_DIR,
    last_train_year: int = typer.Option(2020, help="Last start year in the training set."),
    last_val_year: int = typer.Option(2022, help="Last start year in the validation set."),
) -> None:
    """Write train.csv, validation.csv and test.csv to the processed-data folder."""
    if not input_path.exists():
        raise typer.BadParameter(f"cleaned file not found: {input_path} (run `dvc repro`)")
    df = pd.read_csv(input_path)
    parts = split_by_year(df, last_train_year, last_val_year)

    output_dir.mkdir(parents=True, exist_ok=True)
    for name in SPLITS:
        part = parts[name]
        # LF line endings on every OS: DVC fingerprints files byte by byte (see .gitattributes).
        part.to_csv(output_dir / f"{name}.csv", index=False, lineterminator="\n")
        years = f"{int(part['year'].min())}-{int(part['year'].max())}"
        logger.info(f"{name:<10} {len(part):>6,} anime  ({years})")
    logger.success(f"Wrote the three splits to {output_dir}")


if __name__ == "__main__":
    app()
