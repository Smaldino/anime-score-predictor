# Experiments and model choice

> Milestone 2 · v1.0 (2026-12-13), reviewed section by section. What was tried, how the winner was chosen, and how it did on the test years.
> Numbers come from `reports/` in this repository. Every run is also in the MLflow logbook, named like its DVC experiment.

## 1 · Setup

**Task.** Predict an anime's MyAnimeList score (1–10) from facts known before it airs (see `docs/requirements.md`).

**Data.** 10,575 cleaned anime, split by start year (decision 11):

| Split | Years | Anime | Used for |
| --- | --- | --- | --- |
| Train | up to 2020 | 8,940 | fitting every model |
| Validation | 2021–2022 | 784 | comparing models: the "practice exam" |
| Test | 2023–2025 | 851 | measuring the chosen model, **once** |

**Pipeline.** `dvc repro` runs prepare → split → train → evaluate (`dvc.yaml`); every setting lives in `params.yaml`. Features (`anime_score/features.py`) are fitted on the training years only and saved in the same file as the model, so the API prepares them exactly as training did. The random models use a fixed seed (`random_state: 42`), so the same data and settings always give the same model.

**What is measured** (`anime_score/evaluation.py`):

- **MAE**: the average size of a mistake, in score points. Lower is better.
- **PR-1**: MAE at least 15% lower than "always predict the training mean", and lower than "the 2018–2020 mean of the same type".
- **PR-2**: in each of four groups (TV, Movie, ONA, OVA & specials), MAE not higher than "always predict the training mean".
- **Top-tier recall** (PR-3, reported only): of each season's real top 20%, the share the model's shortlist caught. Random picking catches about 20%. Seasons with fewer than 30 anime are left out.

## 2 · Baselines

Two simple guesses, learned on the training years, that every model must beat:

| Baseline | Validation MAE | Test MAE |
| --- | --- | --- |
| Always the training mean (6.7) | 0.7264 | 0.7026 |
| Mean of 2018–2020 anime of the same type | 0.6741 | 0.6439 |

The second one is stronger because recent anime score higher than older ones (7.01 on average in 2021–2022, against 6.70 in training). A model that only learned "newer is higher" would not beat it.

## 3 · How the winner is chosen

Fixed **before** running the experiments (decision 25):

1. Only runs that pass PR-1 and PR-2 on the validation years can win.
2. The lowest validation MAE wins.
3. If two runs are within 0.01 MAE, the simpler one wins: ridge, then random forest, then gradient boosting. Within the same model type, fewer trees is simpler (clarified when the case arose, decision 26).
4. Top-tier recall is reported, not used to choose.

A difference of 0.01 on 784 anime is within luck, and a simpler model is easier to explain and to test.

## 4 · The 12 runs

Four model types, a few settings each. The search was kept small on purpose: with many tries, one run would do well on 2021–2022 by chance.

| # | Run | Model | Setting tried | Val. MAE | vs. training mean | Top-tier recall |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `sharp-brio` | gradient boosting | 600 trees, 31 leaves | **0.4967** | 31.6% | 57% |
| 2 | **`ashen-ally`** | **gradient boosting** | **300 trees, 31 leaves** | **0.5041** | **30.6%** | **57%** |
| 3 | `added-grub` | gradient boosting | 600 trees, 15 leaves | 0.5171 | 28.8% | 52% |
| 4 | `kempt-stay` | random forest | min_samples_leaf 2 | 0.5208 | 28.3% | 55% |
| 5 | `yummy-reif` | gradient boosting | 300 trees, 15 leaves | 0.5283 | 27.3% | 50% |
| 6 | `rathe-okra` | random forest | min_samples_leaf 5 | 0.5446 | 25.0% | 53% |
| 7 | `licht-yate` | ridge | alpha 10 | 0.5455 | 24.9% | 50% |
| 8 | `conic-daks` | ridge | alpha 3 | 0.5458 | 24.9% | 50% |
| 9 | *(first model)* | ridge | alpha 1 | 0.5489 | 24.4% | 47% |
| 10 | `shock-tiff` | linear | no penalty | 0.5516 | 24.1% | 47% |
| 11 | `cered-vows` | ridge | alpha 30 | 0.5536 | 23.8% | 51% |
| 12 | `perdu-look` | random forest | min_samples_leaf 10 | 0.5647 | 22.3% | 51% |

All 12 pass PR-1 and PR-2. Boosting used a learning rate of 0.05 and at least 20 anime per leaf; the forest used 300 trees and 30% of the feature columns per split. Full table: `reports/experiments.csv`.

**What the runs show.**

- **Trees beat weighted sums.** Every linear model (ridge, linear) stays between 0.545 and 0.554, whatever the penalty. Tree models can learn combinations, for example "manga movie" versus "manga TV series", which a weighted sum cannot.
- **More detail helped, up to the edge of the search.** Boosting with 31 leaves beat 15 leaves at both tree counts, and the forest did best with the smallest leaves (2). The best settings sit at the edge of what was tried; the search was not extended, to avoid fitting the validation years by chance.
- **The penalty barely mattered for ridge.** Alpha from 1 to 30 moves MAE by less than 0.01: with 8,940 anime, most weights are well supported.

## 5 · The choice

- Gradient boosting is clearly best: its top run is more than 0.01 ahead of every ridge, linear or forest run.
- The top two runs are both boosting and differ by 0.0074 MAE (0.4967 against 0.5041), a near-tie.
- By rule 3, the simpler one wins: **`ashen-ally`, 300 trees and 31 leaves** (decision 26). It also trains twice as fast.

Applied with `dvc exp apply ashen-ally`; the two settings it inherited from earlier runs and does not use (ridge alpha, forest leaf size) were reset to their defaults, and `dvc repro` rebuilt the same model.

**Validation results of the chosen model, per group:**

| Group | Anime | Model MAE | Training-mean MAE |
| --- | --- | --- | --- |
| TV | 362 | 0.550 | 0.761 |
| Movie | 103 | 0.463 | 0.857 |
| ONA | 217 | 0.441 | 0.646 |
| OVA & specials | 102 | 0.515 | 0.642 |

## 6 · Final test (2023–2025, run once)

Run with `python -m anime_score.modeling.final_test` on 2026-12-13, after the choice; the result is in `reports/final_test.json` with the fingerprint of the model it measured.

| | Validation (2021–22) | **Test (2023–25)** | Required |
| --- | --- | --- | --- |
| MAE | 0.504 | **0.516** | — |
| Better than the training mean | 30.6% | **26.6%** | at least 15% |
| Better than the recent same-type mean | 25.2% | **19.9%** | better |
| Every group no worse than the training mean | yes | **yes** | yes |
| Top-tier recall | 57% (8 seasons) | **49%** (10 seasons) | target 40% |

| Group (test) | Anime | Model MAE | Training-mean MAE |
| --- | --- | --- | --- |
| TV | 516 | 0.507 | 0.699 |
| Movie | 84 | 0.513 | 0.857 |
| ONA | 179 | 0.523 | 0.686 |
| OVA & specials | 72 | 0.565 | 0.593 |

**PR-1 and PR-2 pass**, so the model was registered in the MLflow Model Registry as `anime-score-predictor` **version 1**, alias `champion` (`anime_score/modeling/register.py`). The registry is local until the MLflow logbook moves online (decision 24); `reports/final_test.json` and `models/model_info.json` are in the repository as proof of what was tested and registered.

**Reading the result.** The small drop from validation (0.504 to 0.516) is expected: the model was chosen on 2021–2022, so it fits those years slightly better than truly unseen ones. On new anime it is off by about half a point on average, and it finds about half of each season's top shows, where random picking finds one in five.

## 7 · Limits

- **OVA & specials is the weakest group.** On the test years it beats the training mean by only 4.6% (0.565 against 0.593). It passes PR-2, but it is the first group to watch in monitoring (Milestone 6).
- **Hits caught vary by season:** from 35% (2023 spring) to 59% (2024 winter) on the test years. A single season says little; the average over many does.
- **Popularity bias in recent years.** A 2023–2025 anime enters the dataset only if it already has 500 votes, so the test anime lean towards popular shows. Results on brand-new, little-known shows will be somewhat worse.
- **Data as of July 2025.** The snapshot shows each anime as it was then, not as first announced: real announcements will have more gaps.
- **Summer and fall 2025 are not in the recall average**: too few finished anime with 500 votes (fewer than 30).

## 8 · Reproduce

First download the dataset as described in the README (Quick start, step 2): the raw data is not stored in Git.

```bash
uv sync
uv run dvc repro                     # rebuilds data, model and validation metrics
uv run dvc metrics show              # headline validation numbers
uv run dvc exp run -S train.model=random_forest   # try another model, logged to MLflow
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --workers 1   # the logbook
```

The final test is not part of the pipeline and refuses to run a second time; see `anime_score/modeling/final_test.py`.

## Change log

- v0.1 (2026-12-13): first draft.
- v1.0 (2026-12-13): reviewed; registry note in section 6 and dataset download in section 8 added.
