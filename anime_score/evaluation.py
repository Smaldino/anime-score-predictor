"""How a model is judged: the performance requirements of docs/requirements.md.

Shared by `modeling/evaluate.py` (validation years, every run) and
`modeling/final_test.py` (test years, once), so both measure in exactly the same way.

    PR-1  MAE at least `min_improvement` (15%) lower than "always predict the training
          mean", AND lower than "mean of the recent training years for the same type"
    PR-2  in each of four groups (TV, Movie, ONA, OVA & specials), MAE not higher than
          the training-mean baseline on that group
    PR-3  top-tier recall: of each season's real top tier, the share our shortlist
          caught (reported, not blocking); seasons with fewer than
          `min_season_size` anime are left out

The MAE uses the score the user would see, limited to 1-10 (FR-1); ranking uses the
full-precision prediction (FR-2). Theory: 3A.5 regression measures, 3A.8 baselines,
3A.12 slices.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

SCORE_MIN, SCORE_MAX = 1.0, 10.0  # FR-1
TARGET = "score"

# The four groups checked separately (DR-8, PR-2); the model still sees all six types.
TYPE_TO_GROUP = {
    "TV": "TV",
    "Movie": "Movie",
    "ONA": "ONA",
    "OVA": "OVA & specials",
    "Special": "OVA & specials",
    "TV Special": "OVA & specials",
}

SHORTLIST_SHARE = 0.20  # decision 12: top 20% ...
SHORTLIST_MINIMUM = 5  # ... but at least 5 shows (all of them if 5 or fewer)


def clip_scores(predictions: np.ndarray) -> np.ndarray:
    """The score shown to users: always between 1 and 10 (FR-1)."""
    return np.clip(np.asarray(predictions, dtype=float), SCORE_MIN, SCORE_MAX)


def mae(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> float:
    """Mean absolute error: the average size of a mistake, in score points."""
    return float(
        np.mean(np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)))
    )


def rmse(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> float:
    """Root mean squared error: like MAE, but big mistakes weigh more."""
    diff = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean(diff**2)))


def baseline_predictions(
    train: pd.DataFrame, frame: pd.DataFrame, recent_from_year: int
) -> dict[str, np.ndarray]:
    """The two simple guesses every model must beat (PR-1), learned on `train` only.

    train_mean          always the average score of the training years
    recent_type_mean    the average score of training anime of the same type that
                        started in `recent_from_year` or later (falls back to the recent
                        overall mean for a type with no recent anime)
    """
    overall = float(train[TARGET].mean())
    recent = train[train["year"] >= recent_from_year]
    if recent.empty:
        raise ValueError(f"no training anime from {recent_from_year} or later")
    recent_overall = float(recent[TARGET].mean())
    per_type = recent.groupby("type")[TARGET].mean()
    by_type = frame["type"].map(per_type).fillna(recent_overall).to_numpy(dtype=float)
    return {
        "train_mean": np.full(len(frame), overall),
        "recent_type_mean": by_type,
    }


def shortlist_size(n_shows: int) -> int:
    """Decision 12 / FR-2: top 20% rounded up, at least 5; all shows if 5 or fewer."""
    if n_shows < 0:
        raise ValueError("n_shows cannot be negative")
    if n_shows <= SHORTLIST_MINIMUM:
        return n_shows
    return max(SHORTLIST_MINIMUM, math.ceil(SHORTLIST_SHARE * n_shows))


def top_tier(values: np.ndarray, size: int) -> np.ndarray:
    """True for the `size` highest values; values tied at the cut-off all enter (FR-2)."""
    values = np.asarray(values, dtype=float)
    if size <= 0:
        return np.zeros(len(values), dtype=bool)
    if size >= len(values):
        return np.ones(len(values), dtype=bool)
    cut_off = np.sort(values)[::-1][size - 1]
    return values >= cut_off


def top_tier_recall(
    frame: pd.DataFrame, raw_predictions: np.ndarray, min_season_size: int
) -> dict[str, object]:
    """PR-3, season by season: share of the real top tier that our shortlist caught.

    Also reports precision (share of our shortlist that is really top tier): if many
    predictions tie, the shortlist grows and recall alone would look too good.
    """
    data = frame[["year", "season", TARGET]].copy()
    data["prediction"] = np.asarray(raw_predictions, dtype=float)
    seasons = []
    for (year, season), group in data.dropna(subset=["season"]).groupby(["year", "season"]):
        if len(group) < min_season_size:
            continue
        size = shortlist_size(len(group))
        real = top_tier(group[TARGET].to_numpy(), size)
        ours = top_tier(group["prediction"].to_numpy(), size)
        caught = int((real & ours).sum())
        seasons.append(
            {
                "season": f"{int(year)} {season}",
                "anime": len(group),
                "recall": caught / int(real.sum()),
                "precision": caught / int(ours.sum()),
            }
        )
    if not seasons:
        return {"recall": None, "precision": None, "seasons_counted": 0, "seasons": []}
    return {
        "recall": float(np.mean([s["recall"] for s in seasons])),
        "precision": float(np.mean([s["precision"] for s in seasons])),
        "seasons_counted": len(seasons),
        "seasons": seasons,
    }


def evaluate_predictions(
    train: pd.DataFrame,
    frame: pd.DataFrame,
    raw_predictions: np.ndarray,
    recent_from_year: int,
    min_season_size: int,
    min_improvement: float,
) -> dict[str, object]:
    """Every number of PR-1, PR-2 and PR-3 for one set of predictions."""
    if len(frame) != len(raw_predictions):
        raise ValueError("one prediction per anime is needed")
    if frame[TARGET].isna().any():
        raise ValueError("every evaluated anime needs a real score")
    shown = clip_scores(raw_predictions)
    baselines = baseline_predictions(train, frame, recent_from_year)
    y = frame[TARGET].to_numpy(dtype=float)

    model_mae = mae(y, shown)
    mean_mae = mae(y, baselines["train_mean"])
    recent_mae = mae(y, baselines["recent_type_mean"])
    improvement = 1.0 - model_mae / mean_mae

    groups = {}
    group_of = frame["type"].map(TYPE_TO_GROUP).fillna("other types").to_numpy()
    for group in sorted(set(group_of)):
        mask = group_of == group
        group_mae = mae(y[mask], shown[mask])
        group_baseline = mae(y[mask], baselines["train_mean"][mask])
        groups[group] = {
            "anime": int(mask.sum()),
            "mae": round(group_mae, 4),
            "baseline_mae": round(group_baseline, 4),
            "pass": bool(group_mae <= group_baseline),
        }

    ranking = top_tier_recall(frame, raw_predictions, min_season_size)
    return {
        "anime": len(frame),
        "mae": round(model_mae, 4),
        "rmse": round(rmse(y, shown), 4),
        "baseline_train_mean_mae": round(mean_mae, 4),
        "baseline_recent_type_mae": round(recent_mae, 4),
        "improvement_vs_train_mean": round(improvement, 4),
        "pr1_pass": bool(improvement >= min_improvement and model_mae < recent_mae),
        "pr2_pass": all(g["pass"] for g in groups.values()),
        "groups": groups,
        "top_tier_recall": None if ranking["recall"] is None else round(ranking["recall"], 4),
        "top_tier_precision": (
            None if ranking["precision"] is None else round(ranking["precision"], 4)
        ),
        "seasons_counted": ranking["seasons_counted"],
        "seasons": ranking["seasons"],
    }
