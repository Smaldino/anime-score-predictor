"""Follow one anime through the whole pipeline, step by step (study tool, not a stage).

It uses the project's own code and the trained model, so what you see is exactly what
the pipeline does. At each step it first asks you to PREDICT the result, waits for
Enter, then shows it. Default anime: Spy x Family (mal_id 50265, validation years).

    1  RAW       the row as Kaggle gives it (58 columns)
    2  PREPARE   the cleaning rules one by one (anime_score.dataset)
    3  SPLIT     which group it falls in (anime_score.split)
    4  FEATURES  the 528 numbers the model actually sees (anime_score.features)
    5  PREDICT   the model's score vs the real one and the two baselines
    6  SEASON    its rank and tier among the anime of the same season

Needs the files made by `uv run dvc repro` (data/raw, models/model.joblib).

Usage (from the project folder):
    uv run python notebooks/follow_one_anime.py
    uv run python notebooks/follow_one_anime.py --mal-id 5114     # another anime
    uv run python notebooks/follow_one_anime.py --no-pause        # no stops
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import typer
import yaml

from anime_score import dataset
from anime_score.config import MODELS_DIR, PROJ_ROOT, RAW_DATA_DIR
from anime_score.evaluation import (
    TYPE_TO_GROUP,
    baseline_predictions,
    clip_scores,
    shortlist_size,
    top_tier,
)
from anime_score.features import select_features
from anime_score.split import split_by_year

app = typer.Typer(add_completion=False)

# Plain ASCII only: Windows PowerShell 5.1 can fail on emoji or box-drawing characters.
LINE = "=" * 78
pd.set_option("display.width", 120)
pd.set_option("display.max_colwidth", 60)


class Walk:
    """Prints the steps and, unless pause is off, waits for Enter between them."""

    def __init__(self, pause: bool) -> None:
        self.pause = pause

    def wait(self, text: str = "Press Enter to continue...") -> None:
        if self.pause:
            input(f"\n   [{text}] ")
        else:
            print()

    def step(self, number: int, title: str, file: str) -> None:
        print(f"\n{LINE}\n STEP {number} . {title}    (code: {file})\n{LINE}")

    def ask(self, question: str) -> None:
        """Ask the user to predict before the answer is printed."""
        print(f"\n   PREDICT FIRST: {question}")
        self.wait("think of your answer, then press Enter to see it")


def show(series: pd.Series) -> None:
    """Print one row (a Series) as 'column : value' lines, indented."""
    width = max(len(str(name)) for name in series.index)
    for name, value in series.items():
        print(f"   {name!s:<{width}} : {value}")


def rule_checks(row: pd.Series, min_votes: int) -> list[tuple[str, bool, str]]:
    """Each row-removing rule of dataset.clean, checked on one raw row, in the same order."""
    genres = row["genres"]
    rating = row["rating"] if isinstance(row["rating"], str) else ""
    adult = rating.startswith(dataset.ADULT_RATING_PREFIX) or dataset.has_label(
        genres, dataset.ADULT_GENRE
    )
    start = pd.to_datetime(row["aired_from"], errors="coerce", utc=True)
    has_year = not pd.isna(start) or not pd.isna(row["year"])
    return [
        ("has a score", not pd.isna(row["score"]), f"score = {row['score']}"),
        (
            f"A: at least {min_votes} votes",
            not pd.isna(row["scored_by"]) and row["scored_by"] >= min_votes,
            f"scored_by = {row['scored_by']}",
        ),
        ("C: real show type", row["type"] in dataset.KEEP_TYPES, f"type = {row['type']}"),
        ("D: not adult", not adult, f"rating = {row['rating']}; genres = {genres}"),
        (
            "H: finished airing",
            row["status"] == dataset.FINISHED_STATUS,
            f"status = {row['status']}",
        ),
        ("B: start year known", has_year, f"aired_from = {row['aired_from']}"),
    ]


@app.command()
def main(
    mal_id: int = typer.Option(50265, help="MyAnimeList id of the anime to follow."),
    pause: bool = typer.Option(True, help="Wait for Enter between steps."),
    params_path: Path = PROJ_ROOT / "params.yaml",
    model_path: Path = MODELS_DIR / "model.joblib",
) -> None:
    """Follow one anime from the raw file to its predicted score and season tier."""
    walk = Walk(pause)
    params = yaml.safe_load(params_path.read_text(encoding="utf-8"))
    min_votes = int(params["prepare"]["min_votes"])
    split_params = params["split"]
    recent_from_year = int(params["evaluate"]["recent_from_year"])

    # ---------------------------------------------------------------- 1 RAW
    walk.step(1, "RAW: the row as Kaggle gives it", "data/raw/anime.csv")
    raw = dataset.load_raw(RAW_DATA_DIR / "anime.csv")
    found = raw[raw["mal_id"] == mal_id]
    if found.empty:
        raise typer.BadParameter(f"mal_id {mal_id} is not in the raw file")
    raw_row = found.iloc[0]
    print(f"\n   The raw file has {len(raw):,} rows and {raw.shape[1]} columns.")
    print(f"   Our anime: {raw_row['title']} (mal_id {mal_id}). Some of its columns:\n")
    shown = [
        "title",
        "type",
        "source",
        "episodes",
        "duration",
        "rating",
        "aired_from",
        "status",
        "score",
        "scored_by",
        "members",
        "genres",
        "themes",
        "studios",
        "producers",
        "demographics",
        "licensors",
    ]
    show(raw_row[[c for c in shown if c in raw_row.index]])
    walk.ask("which of these columns will NEVER reach the model, and why?")
    print(
        "   score       -> it is the ANSWER (the target), not an input\n"
        "   scored_by   -> 0 on announcement day: used only to choose rows (rule A)\n"
        "   members     -> grows after airing: different meaning in training (leakage)\n"
        "   status      -> 'Not yet aired' on announcement day: chooses rows (rule H)\n"
        "   licensors   -> licences are often bought after a show proves popular\n"
        "   duration    -> replaced by the number duration_min (rule G)\n"
        "   title       -> kept only to know which anime a row is, never a feature"
    )
    walk.wait()

    # ---------------------------------------------------------------- 2 PREPARE
    walk.step(2, "PREPARE: the cleaning rules", "anime_score/dataset.py")
    walk.ask(f"does {raw_row['title']} survive every rule? which one could remove it?")
    for rule, passed, why in rule_checks(raw_row, min_votes):
        print(f"   [{'pass' if passed else 'OUT '}] {rule:<26} {why}")
    clean_df, funnel = dataset.clean(raw, min_votes)
    dataset.check_clean(clean_df)
    print("\n   The whole funnel (all anime):")
    for line in funnel:
        print(f"     {line['step']:<28} {line['rows']:>7,} rows  (-{line['removed']:,})")
    found = clean_df[clean_df["mal_id"] == mal_id]
    if found.empty:
        print(f"\n   {raw_row['title']} was removed by the cleaning: the journey ends here.")
        return
    clean_row = found.iloc[0]
    walk.ask(
        f"duration '{raw_row['duration']}' and aired_from '{raw_row['aired_from']}':"
        " what do they become?"
    )
    print(f"   The clean row has {len(clean_row)} columns (the allowed list, DR-4):\n")
    show(clean_row)
    print(
        "\n   duration_min comes from parse_duration_minutes (rule G);"
        "\n   year and season come from the month of the start date (rule B)."
    )
    if raw_row["genres"] != clean_row["genres"]:
        print(
            f"   genres: '{raw_row['genres']}' -> '{clean_row['genres']}'"
            " (rule E: awards come after airing)"
        )
    walk.wait()

    # ---------------------------------------------------------------- 3 SPLIT
    walk.step(3, "SPLIT: which group?", "anime_score/split.py")
    last_train, last_val = int(split_params["last_train_year"]), int(split_params["last_val_year"])
    walk.ask(
        f"start year {clean_row['year']}: train (<= {last_train}),"
        f" validation ({last_train + 1}-{last_val}) or test (> {last_val})?"
    )
    parts = split_by_year(clean_df, last_train, last_val)
    group = next(name for name, part in parts.items() if (part["mal_id"] == mal_id).any())
    for name, part in parts.items():
        marker = "   <-- our anime" if name == group else ""
        print(f"   {name:<11} {len(part):>6,} anime{marker}")
    if group == "test":
        print(
            "\n   Careful: this anime is in the TEST years. The final test has already"
            "\n   been run once; looking at single test anime for study is fine, but"
            "\n   nothing seen here may be used to change the model."
        )
    elif group == "train":
        print(
            "\n   This anime is in the TRAINING years: the model learned from it, so its"
            "\n   prediction below will look better than for an unseen anime."
        )
    walk.wait()

    # ---------------------------------------------------------------- 4 FEATURES
    walk.step(4, "FEATURES: the numbers the model sees", "anime_score/features.py")
    if not model_path.is_file():
        raise typer.BadParameter(f"model not found: {model_path} (run `uv run dvc repro`)")
    pipeline = joblib.load(model_path)
    features = pipeline.named_steps["features"]
    names = features.get_feature_names_out()
    one = select_features(clean_df[clean_df["mal_id"] == mal_id])
    values = features.transform(one)[0]
    nonzero = [(str(names[i]), float(values[i])) for i in range(len(values)) if values[i] != 0]
    walk.ask(f"the model sees {len(names)} numbers per anime: how many are NOT zero here?")
    print(f"   {len(nonzero)} of {len(names)} numbers are not zero. They are:\n")
    for name, value in nonzero:
        print(f"     {name:<45} {value:>8.3f}")
    print(
        f"\n   The other {len(names) - len(nonzero)} are 0: genres, studios, ... it does not have."
    )
    scaler = features.named_transformers_["numeric"].named_steps["scale"]
    mean_year, std_year = float(scaler.mean_[0]), float(scaler.scale_[0])
    print(
        f"\n   How 'year' became {values[0]:.3f}: (year - training mean) / training spread"
        f"\n     = ({clean_row['year']} - {mean_year:.1f}) / {std_year:.1f} = {values[0]:.3f}"
        "\n   The mean and spread were learned on the training years only (fit),"
        "\n   then reused unchanged for every other anime (transform): Transform pattern."
    )
    walk.wait()

    # ---------------------------------------------------------------- 5 PREDICT
    walk.step(5, "PREDICT: the model's score", "models/model.joblib")
    walk.ask("guess the predicted score. Higher, lower or equal to the real one?")
    raw_prediction = float(pipeline.predict(one)[0])
    shown_score = float(clip_scores(np.array([raw_prediction]))[0])
    real = float(clean_row["score"])
    baselines = baseline_predictions(
        parts["train"], clean_df[clean_df["mal_id"] == mal_id], recent_from_year
    )
    rows = [
        ("our model", shown_score),
        ("baseline: training mean", float(baselines["train_mean"][0])),
        (
            f"baseline: {recent_from_year}+ mean of type {clean_row['type']}",
            float(baselines["recent_type_mean"][0]),
        ),
    ]
    print(f"   real MyAnimeList score: {real:.2f}\n")
    for label, guess in rows:
        print(f"   {label:<38} {guess:6.2f}   mistake {abs(real - guess):5.2f}")
    print(
        "\n   The model is cautious: predictions are pulled towards the average (decision 12),"
        "\n   so a real hit is usually predicted a bit too low. What matters for the user is"
        "\n   whether it still ranks near the top of its season: next step."
    )
    walk.wait()

    # ---------------------------------------------------------------- 6 SEASON
    walk.step(6, "SEASON: rank and tier", "anime_score/evaluation.py")
    season = clean_row["season"]
    if pd.isna(season):
        print("   No season (only the start year is known): it cannot be ranked in a season.")
        return
    same = parts[group]
    same = same[(same["year"] == clean_row["year"]) & (same["season"] == season)].copy()
    same["predicted"] = pipeline.predict(select_features(same))
    size = shortlist_size(len(same))
    same["shortlist"] = top_tier(same["predicted"].to_numpy(), size)
    same["real_top"] = top_tier(same["score"].to_numpy(), size)
    same = same.sort_values(["predicted", "mal_id"], ascending=[False, True]).reset_index(
        drop=True
    )
    rank = int(same.index[same["mal_id"] == mal_id][0]) + 1
    walk.ask(
        f"{season} {clean_row['year']} has {len(same)} anime and a shortlist of {size}."
        " Is ours in it?"
    )
    print(f"   Rank {rank} of {len(same)} by predicted score (row numbers start at 1).\n")
    table = same[["title", "type", "predicted", "score", "shortlist", "real_top"]].assign(
        predicted=same["predicted"].round(2), title=same["title"].str.slice(0, 40)
    )
    table.index = table.index + 1
    if rank <= size + 2:
        print(table.head(size + 2).to_string())
    else:  # the shortlist, then only the rows around our anime
        print(table.head(size).to_string())
        print("   ...")
        print(table.iloc[rank - 3 : rank + 2].to_string(header=False))
    print(
        "\n   shortlist = in our top 20% (min 5)   real_top = in the REAL top 20% of scores"
        "\n   Top-tier recall (PR-3) = how many real_top anime our shortlist caught."
        f"\n   Group for the PR-2 check: {TYPE_TO_GROUP[clean_row['type']]}."
    )
    print(
        f"\n{LINE}\n End of the journey: raw row -> clean row -> {group} -> "
        f"{len(names)} numbers -> {shown_score:.2f} -> rank {rank}.\n{LINE}"
    )


if __name__ == "__main__":
    app()
