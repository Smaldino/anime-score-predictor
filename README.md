# Anime Score Predictor

Predict the [MyAnimeList](https://myanimelist.net) score (1–10) of an anime **before it airs**, using only what is known when it is announced: studio, source material, genres, type, episodes, season and similar facts.

The intended user is the content-acquisition team of an anime streaming service. Months before a season starts, they must choose which announced shows to license or promote. The system ranks the season's shows into *shortlist*, *middle* and *low priority*; a person makes the final decision.

Exam project for **Software Engineering for AI-enabled Systems**, MSc in Computer Science, University of Bari Aldo Moro, a.y. 2026/27. Author: Fabrizio Smaldino.

## Status

| Milestone | Status |
| --- | --- |
| [1 · Inception](#milestone-1--inception) | Done |
| [2 · Reproducibility](#milestone-2--reproducibility) | Done |
| 3 · Quality assurance | Not started |
| 4 · API | Not started |
| 5 · Deployment | Not started |
| 6 · Monitoring | Not started |

## Quick start

You need [Git](https://git-scm.com) and [uv](https://docs.astral.sh/uv/), which installs Python 3.12 and the exact library versions listed in `uv.lock`.

1. Get the code and install the environment:

   ```bash
   git clone https://github.com/Smaldino/anime-score-predictor.git
   cd anime-score-predictor
   uv sync
   ```

2. Download [Anime Database (July 2025)](https://www.kaggle.com/datasets/sazzadsiddiquelikhon/myanimelist-anime-database-july-2025) from Kaggle and save the CSV as `data/raw/anime.csv`. The data is not stored in Git.

3. Rebuild the whole pipeline (clean → split → train → evaluate) and see the results:

   ```bash
   uv run dvc repro
   uv run dvc metrics show
   ```

   `dvc repro` runs every step in `dvc.yaml` with the settings in `params.yaml`, then reruns only what changed on later runs. The model is saved in `models/model.joblib`; the validation results in `reports/metrics.json`.

4. Open the experiment logbook (MLflow) in the browser at http://127.0.0.1:5000:

   ```bash
   uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --workers 1
   ```

## Project structure

```text
├── anime_score/      Source code: cleaning, split, features, training, evaluation, tracking
├── data/             Raw and processed data, tracked by DVC (not in Git)
├── docs/             Project documentation
├── models/           Trained models
├── notebooks/        Exploration and one-off checks
├── reports/          Generated reports
├── tests/            Automated tests (Milestone 3)
├── dvc.yaml          The pipeline: its stages, inputs and outputs
├── dvc.lock          Fingerprints of the last run of every stage
├── params.yaml       Every setting of the pipeline and the model
├── pyproject.toml    Project settings and dependencies
└── uv.lock           Exact version of every library
```

## Milestone 1 · Inception

**Goal.** Define the problem, the data and what "good enough" means, before training any model.

| What was done | Where to look |
| --- | --- |
| Project skeleton with Cookiecutter Data Science and uv | [`pyproject.toml`](pyproject.toml), [`uv.lock`](uv.lock), [PR #2](https://github.com/Smaldino/anime-score-predictor/pull/2) |
| First look at the data | [`notebooks/first_look.py`](notebooks/first_look.py), [report](reports/first_look.txt), [PR #3](https://github.com/Smaldino/anime-score-predictor/pull/3) |
| Data cleaning, with a check that the result is valid | [`anime_score/dataset.py`](anime_score/dataset.py), [report](reports/prepare_report.json), [PR #3](https://github.com/Smaldino/anime-score-predictor/pull/3), [PR #5](https://github.com/Smaldino/anime-score-predictor/pull/5) |
| Machine Learning Canvas | [Markdown](docs/ml_canvas.md), [PDF](docs/ml_canvas.pdf), [PR #4](https://github.com/Smaldino/anime-score-predictor/pull/4) |
| Requirements, each linked to the check that verifies it | [`docs/requirements.md`](docs/requirements.md), [PR #7](https://github.com/Smaldino/anime-score-predictor/pull/7) |

**Main choices**

- **No peeking at the future.** Only facts known before airing may reach the model. Vote counts, popularity and even the "Award Winning" genre are excluded, because they exist only after a show airs.
- **Train on the past, test on the future.** Training uses anime up to 2020 (8,940), validation 2021–2022 (784) and test 2023–2025 (851). The test years are used once, for the final model.
- **A clear pass mark.** The model must have an average error at least 15% lower than always predicting the training average, beat the recent average for the same type of show, and do no worse than the training average on each of four groups: TV, Movie, ONA, and OVA & specials.
- **Low legal risk.** The system is minimal risk under the EU AI Act.

**Known limits.** Recent anime enter the dataset only if they are already popular, so test results will be slightly optimistic for little-known shows. The data shows each anime as it was in July 2025, not as first announced.

## Milestone 2 · Reproducibility

**Goal.** Anyone can rebuild every result exactly, and every model can be traced back to the code, data and settings that produced it.

| What was done | Where to look |
| --- | --- |
| Raw data versioned with DVC | [`data/raw/anime.csv.dvc`](data/raw/anime.csv.dvc), [PR #10](https://github.com/Smaldino/anime-score-predictor/pull/10) |
| Pipeline: prepare → split → train → evaluate, every setting in one file | [`dvc.yaml`](dvc.yaml), [`params.yaml`](params.yaml), [`dvc.lock`](dvc.lock), [PR #11](https://github.com/Smaldino/anime-score-predictor/pull/11) |
| Every evaluated model logged to MLflow: settings, metrics, model, Git commit, data fingerprint | [`anime_score/tracking.py`](anime_score/tracking.py), [PR #12](https://github.com/Smaldino/anime-score-predictor/pull/12) |
| 12 experiments over 4 model types, compared by a rule fixed in advance | [`reports/experiments.csv`](reports/experiments.csv), [PR #13](https://github.com/Smaldino/anime-score-predictor/pull/13) |
| Final test, run once, and model registered in the MLflow Model Registry (version 1, alias `champion`) | [`reports/final_test.json`](reports/final_test.json), [`anime_score/modeling/register.py`](anime_score/modeling/register.py), [PR #14](https://github.com/Smaldino/anime-score-predictor/pull/14) |
| Same file fingerprints on Windows and Linux (LF line endings) | [`.gitattributes`](.gitattributes), [PR #14](https://github.com/Smaldino/anime-score-predictor/pull/14) |
| Report: what was tried, the choice, the test result, the limits | [`docs/experiments.md`](docs/experiments.md), [PR #16](https://github.com/Smaldino/anime-score-predictor/pull/16) |

**Results.** The chosen model is gradient boosting (300 trees, 31 leaves).

| | Validation (2021–2022) | Test (2023–2025) |
| --- | --- | --- |
| Average error (MAE, score points) | 0.504 | 0.516 |
| Better than always predicting the training average | 30.6% | 26.6% |
| Share of each season's top 20% that the shortlist caught | 57% | 49% |

Both requirements that decide deployment pass on the test years: at least 15% better than the average guess and better than the recent average for the same type (PR-1), and no group of shows worse than the average guess (PR-2).

**Main choices**

- **Features and model in one file.** The step that turns an anime's facts into numbers is saved together with the model, so the API cannot prepare them differently from training.
- **The test years stay out of the pipeline.** Models are compared on 2021–2022; 2023–2025 is used once, by a separate command that refuses to run twice.
- **The winner is chosen by a rule written before the experiments**: pass the requirements, then lowest error; a near-tie (within 0.01) goes to the simpler model.
- **Fixed random seeds**, so the same data and settings always give the same model.

**Remote storage: not online yet.** The course uses DagsHub to host the DVC data and the MLflow logbook, but DagsHub is not accepting new accounts (December 2026). Until a hosted alternative is agreed with the lecturer, the data cache and the logbook (`mlflow.db`) stay on the author's computer; the dataset can be downloaded from Kaggle (Quick start, step 2) and `dvc repro` rebuilds everything from it. Moving them online changes one setting, not the code; the link will be added here.

## License

The code is released under the [MIT License](LICENSE). The dataset is not included and has its own license.
