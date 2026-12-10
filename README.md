# Anime Score Predictor

Predict the [MyAnimeList](https://myanimelist.net) score (1–10) of an anime **before it airs**, using only what is known when it is announced: studio, source material, genres, type, episodes, season and similar facts.

The intended user is the content-acquisition team of an anime streaming service. Months before a season starts, they must choose which announced shows to license or promote. The system ranks the season's shows into *shortlist*, *middle* and *low priority*; a person makes the final decision.

Exam project for **Software Engineering for AI-enabled Systems**, MSc in Computer Science, University of Bari Aldo Moro, a.y. 2026/27. Author: Fabrizio Smaldino.

## Status

| Milestone | Status |
| --- | --- |
| [1 · Inception](#milestone-1--inception) | Done |
| 2 · Reproducibility | Not started |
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

3. Clean the data and check it:

   ```bash
   uv run python -m anime_score.dataset
   uv run python notebooks/check_data_requirements.py
   ```

   The first command writes `data/interim/anime_clean.csv` (10,575 anime). The second checks that every group of shows has enough anime.

## Project structure

```text
├── anime_score/      Source code (dataset.py cleans the data)
├── data/             Raw and cleaned data, not in Git
├── docs/             Project documentation
├── models/           Trained models
├── notebooks/        Exploration and one-off checks
├── reports/          Generated reports
├── tests/            Automated tests (Milestone 3)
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

## License

The code is released under the [MIT License](LICENSE). The dataset is not included and has its own license.
