"""Unit tests of anime_score/evaluation.py, how a model is judged (theory 3A Lab Pytest).

The performance requirements PR-1, PR-2, PR-3 of docs/requirements.md are computed here,
for validation (evaluate.py) and for the final test (final_test.py). A mistake in this
file would make every reported number wrong, so each measure is checked on a tiny case
whose answer can be worked out by hand (theory 3A.5 regression measures, 3A.8 baselines,
3A.12 slices). Tables are made up (decision 30).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from anime_score.evaluation import (
    baseline_predictions,
    clip_scores,
    evaluate_predictions,
    mae,
    rmse,
    shortlist_size,
    top_tier,
    top_tier_recall,
)


# --------------------------------------------------------------------------------------
# Measures
# --------------------------------------------------------------------------------------
def test_clip_scores_keeps_every_shown_score_between_1_and_10():
    """FR-1: a raw prediction of 10.3 is shown as 10, of 0.4 as 1."""
    assert clip_scores(np.array([0.4, 7.25, 10.3])).tolist() == [1.0, 7.25, 10.0]


def test_mae_and_rmse_on_a_hand_worked_case():
    """Errors 0, 1, 3: MAE = 4 / 3; RMSE = sqrt((0 + 1 + 9) / 3)."""
    real, predicted = [7.0, 8.0, 6.0], [7.0, 7.0, 9.0]
    assert mae(real, predicted) == pytest.approx(4 / 3)
    assert rmse(real, predicted) == pytest.approx((10 / 3) ** 0.5)


def test_rmse_is_never_below_mae():
    """RMSE weighs big errors more, so it is at least the MAE (a sanity property)."""
    rng = np.random.default_rng(0)
    real, predicted = rng.uniform(1, 10, 50), rng.uniform(1, 10, 50)
    assert rmse(real, predicted) >= mae(real, predicted)


# --------------------------------------------------------------------------------------
# Baselines (PR-1)
# --------------------------------------------------------------------------------------
def test_baselines_are_learned_from_the_training_rows_only(make_clean):
    """train_mean = 7.0; recent (>= 2018) TV mean = 8.0, recent overall = 7.5."""
    train = make_clean(
        {"mal_id": 1, "year": 2010, "type": "TV", "score": 5.0},
        {"mal_id": 2, "year": 2019, "type": "TV", "score": 8.0},
        {"mal_id": 3, "year": 2020, "type": "Movie", "score": 7.0},
        {"mal_id": 4, "year": 2005, "type": "OVA", "score": 8.0},
    )
    frame = make_clean(
        {"mal_id": 10, "type": "TV", "score": 1.0},
        {"mal_id": 11, "type": "OVA", "score": 1.0},  # no recent OVA: recent overall
    )
    baselines = baseline_predictions(train, frame, recent_from_year=2018)
    assert baselines["train_mean"].tolist() == [7.0, 7.0]
    assert baselines["recent_type_mean"].tolist() == [8.0, 7.5]


def test_baselines_need_recent_training_anime(make_clean):
    with pytest.raises(ValueError, match="no training anime from 2018"):
        baseline_predictions(make_clean({"year": 2010}), make_clean({}), 2018)


# --------------------------------------------------------------------------------------
# Shortlist and top tier (decision 12, FR-2, PR-3)
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("n_shows", "size"),
    [(0, 0), (3, 3), (5, 5), (6, 5), (25, 5), (26, 6), (87, 18)],
)
def test_shortlist_is_top_20_percent_rounded_up_but_at_least_5(n_shows, size):
    """87 shows (spring 2022): 20% = 17.4, rounded up = 18."""
    assert shortlist_size(n_shows) == size


def test_shortlist_size_refuses_a_negative_count():
    with pytest.raises(ValueError, match="cannot be negative"):
        shortlist_size(-1)


def test_top_tier_lets_every_tie_at_the_cut_off_in():
    """Top 2 of [9, 8, 8, 7]: the two 8s tie for 2nd place, so 3 shows enter."""
    assert top_tier(np.array([9.0, 8.0, 8.0, 7.0]), 2).tolist() == [True, True, True, False]


@pytest.mark.parametrize(("size", "expected"), [(0, [False, False]), (5, [True, True])])
def test_top_tier_edge_sizes(size, expected):
    assert top_tier(np.array([6.0, 7.0]), size).tolist() == expected


def season_table(make_clean, real: list[float], season: str = "spring") -> pd.DataFrame:
    """One season of anime with the given real scores, mal_id 1, 2, 3 ..."""
    return make_clean(
        *[{"mal_id": i, "score": s, "season": season} for i, s in enumerate(real, start=1)]
    )


def test_top_tier_recall_and_precision_on_one_season(make_clean):
    """10 shows -> shortlist 5. Real top 5: ids 1-5. Ours: ids 1-4 and 6. Caught 4 of 5."""
    real = [9.0, 8.9, 8.8, 8.7, 8.6, 5.0, 5.0, 5.0, 5.0, 5.0]
    ours = np.array([9.0, 8.9, 8.8, 8.7, 1.0, 8.6, 2.0, 2.0, 2.0, 2.0])
    result = top_tier_recall(season_table(make_clean, real), ours, min_season_size=10)
    assert result["seasons_counted"] == 1
    assert result["recall"] == pytest.approx(0.8)
    assert result["precision"] == pytest.approx(0.8)
    assert result["seasons"][0]["season"] == "2022 spring"


def test_small_seasons_and_unknown_seasons_are_left_out(make_clean):
    """A season below min_season_size, or rows without a season, give no recall."""
    small = season_table(make_clean, [8.0, 7.0, 6.0])
    assert top_tier_recall(small, np.zeros(3), min_season_size=10)["recall"] is None
    no_season = season_table(make_clean, [8.0] * 12).assign(season=None)
    result = top_tier_recall(no_season, np.zeros(12), min_season_size=10)
    assert result == {"recall": None, "precision": None, "seasons_counted": 0, "seasons": []}


# --------------------------------------------------------------------------------------
# The whole evaluation (PR-1, PR-2, PR-3)
# --------------------------------------------------------------------------------------
@pytest.fixture
def train_and_frame(make_clean):
    """A training set (mean 7.0, recent TV mean 7.0) and 4 anime to evaluate."""
    train = make_clean(
        {"mal_id": 1, "year": 2019, "type": "TV", "score": 6.0},
        {"mal_id": 2, "year": 2020, "type": "TV", "score": 8.0},
        {"mal_id": 3, "year": 2020, "type": "Movie", "score": 7.0},
    )
    frame = make_clean(
        {"mal_id": 10, "type": "TV", "score": 8.0},
        {"mal_id": 11, "type": "Movie", "score": 6.0},
        {"mal_id": 12, "type": "OVA", "score": 7.5},
        {"mal_id": 13, "type": "Special", "score": 6.5},
    )
    return train, frame


def evaluate(train, frame, predictions, min_improvement=0.15):
    return evaluate_predictions(
        train, frame, np.asarray(predictions, dtype=float), 2018, 30, min_improvement
    )


def test_perfect_predictions_pass_every_requirement(train_and_frame):
    train, frame = train_and_frame
    result = evaluate(train, frame, frame["score"])
    assert result["mae"] == 0.0
    assert result["baseline_train_mean_mae"] == pytest.approx(0.75)  # |1|+|1|+|.5|+|.5| / 4
    assert result["improvement_vs_train_mean"] == 1.0
    assert result["pr1_pass"] and result["pr2_pass"]


def test_predicting_the_training_mean_fails_pr1(train_and_frame):
    """The model equal to the baseline improves 0%: PR-1 needs 15%."""
    train, frame = train_and_frame
    result = evaluate(train, frame, [7.0] * 4)
    assert result["improvement_vs_train_mean"] == 0.0
    assert not result["pr1_pass"]


def test_groups_follow_the_four_agreed_slices(train_and_frame):
    """PR-2 / DR-8: OVA and Special are checked together as "OVA & specials"."""
    train, frame = train_and_frame
    groups = evaluate(train, frame, frame["score"])["groups"]
    assert list(groups) == ["Movie", "OVA & specials", "TV"]
    assert groups["OVA & specials"]["anime"] == 2


def test_a_group_worse_than_its_baseline_fails_pr2(train_and_frame):
    """Movie: real 6.0, baseline 7.0 (error 1); a prediction of 9.0 (error 3) fails."""
    train, frame = train_and_frame
    result = evaluate(train, frame, [8.0, 9.0, 7.5, 6.5])
    assert result["groups"]["Movie"]["pass"] is False
    assert result["pr2_pass"] is False


def test_mae_uses_the_clipped_score_shown_to_users(train_and_frame):
    """FR-1: a raw 12.0 is shown as 10.0, so the error on a real 8.0 is 2, not 4."""
    train, frame = train_and_frame
    result = evaluate(train, frame, [12.0, 6.0, 7.5, 6.5])
    assert result["mae"] == pytest.approx(2 / 4)


def test_evaluation_refuses_inconsistent_input(train_and_frame):
    train, frame = train_and_frame
    with pytest.raises(ValueError, match="one prediction per anime"):
        evaluate(train, frame, [7.0] * 3)
    with pytest.raises(ValueError, match="needs a real score"):
        evaluate(train, frame.assign(score=[8.0, None, 7.5, 6.5]), [7.0] * 4)
