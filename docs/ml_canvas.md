# ML Canvas — Anime Score Predictor

> Template: OwnML Machine Learning Canvas v1.2 (Louis Dorard, CC BY-SA 4.0).
> Filled from the centre outwards: Value Proposition first, then Predict, then Learn, then Monitoring.
> Status: **draft v0.3** (Milestone 1). The canvas is revised at every milestone; changes are listed at the bottom.

---

## 1 · Value Proposition

**Who.** Content-acquisition and programming teams at an anime streaming service (or the editors of a seasonal anime guide) who must decide, months before a season starts, which announced shows to bid on, promote or feature.

**Pain.** Every season brings 50–80 new announced shows. At announcement time nobody knows which will be well received: the decision is made on gut feeling and studio reputation, and a wrong bet means paying for a show nobody watches or missing the season's hit.

**What we offer.** For every announced show, an estimate of the MyAnimeList score it will receive (1–10), computed only from facts known at announcement: studio, source material, genres, themes, type, episodes, episode length, age rating, airing season and year.

**Fit in their workflow.** A ranked list of the upcoming season, available through a web API and through an MCP tool an LLM assistant can call ("which of next season's shows look strongest?"). It supports a human decision; it does not make it.

---

## 2 · Prediction Task

- **Type:** regression (a number, not a class).
- **Entity:** one announced anime (one row = one show).
- **Output:** predicted MyAnimeList score, 1–10, plus the model version that produced it.
- **When the true outcome is known:** only weeks to months after the show airs, once enough users have voted (we treat a score as reliable from 500 votes).

## 3 · Decisions

Before each season, rank the season's **N** announced shows by predicted score (full precision, never the rounded value), then split them into three tiers:

- **Shortlist** (licensing bids / promotion review) = the top 20%, but **at least 5 shows**; if the season has 5 shows or fewer, all of them are shortlisted.
- **Low priority** = the bottom 30%, never overlapping the shortlist.
- **Middle** = everything else.
- **Ties.** Shows tied exactly at the shortlist cut-off all enter the shortlist (nobody is excluded by an arbitrary choice). Shows with equal predicted scores are listed by earlier start date, then by lower `mal_id`, so the same input always gives the same order.

Examples: N = 10 → 5 shortlisted / 2 middle / 3 low; N = 25 → 5 / 13 / 7; N = 60 → 12 / 30 / 18.

The percentages (20%, 30%) and the minimum (5) are business parameters; the prediction is one input to a human decision.

## 4 · Impact Simulation

- **Offline evaluation** on the most recent years (time-based split: train on the past, test on the latest seasons), never on a random sample.
- **Main metric:** MAE (mean absolute error, in score points). Secondary: RMSE, and Spearman rank correlation (decisions use the *ranking*).
- **Cost of errors:** under-predicting a future hit (we skip it) is worse than over-predicting an average show (we review it and drop it): a missed hit cannot be recovered after the season starts. We therefore also report **top-tier recall**: of the season's real top 20% (at least 5 shows), how many are in our shortlist.
- **Known limit:** recent test anime passed the 500-vote rule only if already popular, so results are slightly optimistic for little-known new shows.
- **Deployment criteria:** the model must beat the baseline "always predict the training mean" by at least 15% MAE on the test years, must also beat the stronger baseline "mean score of 2018–2020 anime of the same type", and must not be worse than the baseline on any of four groups checked separately: TV, Movie, ONA, and OVA & specials (OVA, Special, TV Special).

## 5 · Making Predictions

- **Batch:** once per season, when the line-up is announced (about every 3 months).
- **On demand:** single requests through the REST API and the MCP tool, answered in under 1 second.
- **Compute:** CPU only; the model is small (tabular, gradient boosting or linear).

---

## 6 · Data Sources

- **Training data:** MyAnimeList snapshot "Anime Database (July 2025)", Kaggle (28,858 titles, 58 columns). Inputs = announcement-time columns; outcome = `score`.
- **New data:** the Jikan API (unofficial MyAnimeList API) for newer seasons, used as production data for monitoring and retraining.

## 7 · Data Collection

- **Initial set:** the July 2025 snapshot, cleaned by `anime_score/dataset.py` (rules A–E, G, H): scored titles with ≥ 500 votes, real shows only, no adult titles, finished airing (the score of a show still on air can change), year known.
- **Holdout (time split, 10,575 cleaned anime):** train ≤ 2020 (8,940) · validation 2021–2022 (784) · test 2023–2025 (851). The test years are never used for training or tuning.
- **Updates:** each new season is collected through Jikan; its scores become usable labels only after the show has aired and collected enough votes, so labels arrive with a delay of one season or more.
- **Labelling cost:** none; labels are the public community scores.

## 8 · Features

Only information that exists **at announcement time** (no post-airing information such as members, popularity, rank, favourites, vote counts or the "Award Winning" genre):

- one category each: `type`, `source`, `rating`, `season`, `demographics`
- numbers: `year`, `episodes`, `duration_min`
- lists: `genres`, `themes`, `studios`, `producers` (the most frequent ones + "Other"; number fixed in the features step)

Gaps are kept as information: a missing category becomes "Unknown"; a missing number gets the typical value for the type, learned from the training years only. There is no "was missing" flag for episodes, because no cleaned anime lacks them; new announcements may.

## 9 · Building Models

- **One global model** for all shows.
- **Candidates:** mean baseline → linear regression → random forest → gradient boosting, compared in MLflow.
- **Retraining:** every 3 months, before each season, or earlier if drift is detected (block 10). The newest usable data is one season behind. The new model replaces the current one only if its MAE is not higher on the newest finished season, kept out of both trainings.
- **Time budget:** minutes on a laptop CPU; every run reproducible through the DVC pipeline.

---

## 10 · Monitoring

- **Value metric (delayed):** one season after each batch, compare predicted vs actual scores of that season: MAE and top-tier recall (real top shows caught by the shortlist). If MAE is more than 20% worse than at deployment: investigate after one season, review features and model type after two in a row.
- **Proxies (immediate, no labels needed):**
  - input drift: distribution of `type`, `source`, genres and studios in new requests vs the training data (Alibi Detect);
  - share of "Unknown" values and of studios never seen in training;
  - distribution of predicted scores per season.
- **Service health:** uptime of `/health`, request latency and error rate (Prometheus + Grafana).
- **Review:** every season, at retraining time.

---

## Consistency checks

- [x] Features ⊆ data available when predictions are made (block 8 vs 5): only announcement-time columns.
- [x] Decisions use the Prediction Task output (block 3 vs 2): tiers built from the ranking of predicted scores.
- [x] Impact Simulation prices errors in terms of the value proposition (block 4 vs 1): missed hits weigh more.
- [x] Monitoring measures value in production, not only test-set accuracy (block 10 vs 1): per-season MAE and hit recall after airing.

## Change log

- v0.1 (2026-12-08): first draft, Milestone 1.
- v0.2 (2026-12-09): Decisions become rank-based (top 20% / bottom 30%) with a minimum shortlist of 5 and tie rules; Impact Simulation and Monitoring use top-tier recall; studio/producer count left to the features step.
- v0.3 (2026-12-10): cleaning drops shows still airing and the "Award Winning" genre, new split counts; deployment rule checks four groups; episode flag removed; second baseline; retraining every season with a replacement rule.
