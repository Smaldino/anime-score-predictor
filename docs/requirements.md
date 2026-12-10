# Requirements — Anime Score Predictor

> Milestone 1 · v1.0 (2026-12-10), reviewed section by section. Companion of `docs/ml_canvas.md`.
> Every requirement has an ID, so tests, the Model Card and the README can point to it.
> PR-1 (the 15%) and PR-3 (the 40%) are starting values, revisited after the first experiments; any change is logged.

---

## 1 · Goal and scope

**Business objective.** Help the content-acquisition team of an anime streaming service choose, months before a season starts, which announced shows to license or promote.

**ML objective.** Predict the MyAnimeList score (1–10) an anime will receive, using only information known when it is announced.

The ML objective is only a **proxy**: the business cares about catching the season's best shows, not about score points. That is why the performance requirements include a business measure (top-tier recall, PR-3) next to the technical one (MAE).

**Assumptions about the world** (if one stops being true, the requirements must be revisited):
- A-1. Announcements list type, source material, studios, episodes and start season before airing.
- A-2. MyAnimeList community scores remain a reasonable measure of how well a show is received.
- A-3. What makes a show well received changes slowly, from season to season, not overnight.
- A-4. The July 2025 snapshot is representative of MyAnimeList as a whole (no large groups of titles missing from it).

**Out of scope.** Predicting viewership or revenue; using synopses, trailers or images; individual user data.

---

## 2 · Functional requirements (what the system does)

| ID | Requirement |
| --- | --- |
| FR-1 | Given one anime's announcement-time facts, return its predicted score, always between 1 and 10, and the model version that produced it. |
| FR-2 | Given a season's list of announced anime, return each show's score, rank and tier: **shortlist / middle / low priority**. Shows are ranked on the **full-precision** prediction, before any rounding or limiting to 1–10. Shortlist = top 20%, **rounded up** (at least 5 shows; all if 5 or fewer). Low priority = bottom 30%, **rounded down** (never overlapping the shortlist). Ties: shows tied at the shortlist cut-off all enter the shortlist; shows tied at the low-priority cut-off all go to the middle. Equal scores are ordered by earlier start date, then lower `mal_id`. |
| FR-3 | Offer **both** FR-1 and FR-2 as a REST API (FastAPI) and as tools of an MCP server. |
| FR-4 | Expose `/health` (is the service up and the model loaded?) and `/model-info` (model version, training data version, test metrics). |
| FR-5 | Reject invalid input with a clear error: `type` or start date missing (plus `mal_id` in a season list), `type` not one of the six supported, start year outside "earliest training year … current year + 3", or `episodes` below 1 when given. Any other missing fact is accepted as "Unknown" (DR-6). If one show in a season list is invalid, the **whole list** is rejected and every error is reported, because skipping a show would change the tiers. |

---

## 3 · Data requirements

| ID | Requirement | Why |
| --- | --- | --- |
| DR-1 | Training data comes from the MyAnimeList snapshot of 16/07/2025 (Kaggle, "Anime Database (July 2025)"); the raw file is never edited. | Provenance and reproducibility. |
| DR-2 | Only titles with a score, **at least 500 votes** and **finished airing** at the snapshot date are used as labels. Vote count and `status` choose the rows; they are never features. | Scores from few votes are unreliable, and the score of a show still on air can change. |
| DR-3 | Only real shows: TV, Movie, OVA, ONA, Special, TV Special; no adult titles (rating "Rx" or genre "Hentai"). | Match the intended use. |
| DR-4 | **Only announcement-time features** may reach the model, through an **allowed list**: `type`, `source`, `rating`, `season`, `demographics`, `year`, `episodes`, `duration_min`, `genres`, `themes`, `studios`, `producers`. Any other column is refused, for example `members`, `popularity`, `scored_by` or `licensors`. The genre "Award Winning" is removed. | Prevent target leakage. An allowed list also stops leaky columns nobody thought of; awards are given after airing. |
| DR-5 | Year and season come from the start date (`aired_from`); duration is converted to minutes. When only the start year is known (223 anime), the season is a gap. | The `year`/`season` columns are ~73% empty; year-only dates are stored as 1 January and would wrongly become "winter". |
| DR-6 | Gaps are kept as information (missing category → "Unknown"; missing number → typical value for the type), with every statistic learned on the **training years only**. | Avoid leaking test years into training. |
| DR-7 | Time-based split: train ≤ 2020 (8,940 anime) · validation 2021–2022 (784) · test 2023–2025 (851). The test years are never used for training or tuning. | Honest estimate of performance on future shows. |
| DR-8 | Representativeness: each of four groups — **TV, Movie, ONA, OVA & specials** (OVA, Special, TV Special) — has at least 100 anime in the training years and 30 in the test years. | The per-group check (PR-2) needs enough anime; OVA alone has only 10 in the test years. |
| DR-9 | Every dataset version (raw, cleaned, split) is versioned with DVC and linked to the models trained on it. | Any result can be traced back to its data. |
| DR-10 | The cleaned file is **valid**: exactly the allowed columns, `mal_id` unique, score between 1 and 10, type one of the six, start year present. The cleaning step stops if it is not. | Bad data is caught before it reaches a model. |

**Current state (from `reports/prepare_report.json`).** 28,858 raw titles → 10,575 after cleaning (231 duplicates, 9,965 unscored, 5,808 under 500 votes, 756 non-shows, 1,417 adult titles, 104 still airing, 2 without a start year removed). Remaining gaps: demographics 66%, themes 30%, producers 30%, studios 6%, genres 3%, season 2%, rating and duration under 0.2%; episodes none.

**Anime per group (DR-8).** TV 3,590 train / 516 test · Movie 1,618 / 84 · ONA 740 / 179 · OVA & specials 2,992 / 72.

**Known bias.** Recent anime pass the 500-vote rule only if already popular, so the newest test anime lean towards successful shows; test results are slightly optimistic for little-known new shows. This is stated in the Dataset Card and the Model Card.

**Known limit.** The snapshot shows each anime as it was in July 2025, not as first announced: details such as the number of episodes may have been filled in later. New announcements will have more gaps than the training data. Also stated in the Dataset Card.

---

## 4 · Performance requirements

Each requirement names the **metric, the threshold, the data, and when it is checked**.

| ID | Metric and threshold | Data | When checked | Kind |
| --- | --- | --- | --- | --- |
| PR-1 | **MAE at least 15% lower** than the baseline "always predict the training-set mean score", **and lower** than the stronger baseline "predict the mean score of 2018–2020 anime of the same type" | test years 2023–2025 | once, on the final candidate, before registering it | development time (expected) |
| PR-2 | For each group (TV, Movie, ONA, OVA & specials) separately, MAE **not higher** than the training-mean baseline's MAE on that group | test years 2023–2025 | once, on the final candidate, before registering it | development time (expected) |
| PR-3 | **Top-tier recall**: of each test season's real top 20% (at least 5 shows), the share caught by the predicted shortlist. **Target: 40%** on average over the seasons (random picking catches about 20%); reported, does not block deployment; revisited after the first experiments | test years, season by season; seasons with fewer than 30 anime are left out | once, on the final candidate | development time (business proxy) |
| PR-4 | Seasonal MAE in operation **no more than 20% worse** than the test MAE at deployment. One bad season: investigate. **Two in a row: review the features and the model type**, because the routine retraining (QR-7) is not fixing it | each new season, once its scores settle | every season | runtime (desired) |
| PR-5 | Single prediction answered in **under 1 second** (95th percentile) with **10 users at once**; the first request after the server wakes from sleep is not counted | load test (Locust) on the running service | Milestone 6, then monitored | runtime |

**One exam, taken once.** Models are trained on ≤ 2020 and compared on the validation years (2021–2022), where PR-1 to PR-3 can be computed as often as needed. The test years are used once, for the chosen model: picking the best of many models on the test years would reward luck and make the result too optimistic.

**Why two baselines.** Recent anime score higher (mean 7.01 in 2021–2022 against 6.70 in training), so part of any improvement over the training mean comes just from knowing that. On the validation years the stronger baseline already cuts the MAE by about 7%, without machine learning.

Also reported, without a threshold: RMSE and Spearman rank correlation (how well the ranking matches reality).

---

## 5 · Quality requirements

**Fairness.** The entities are anime, not people, so there are no protected characteristics in the legal sense. The fairness concern is that **no kind of show is served worse**: PR-2 checks each group of types separately. Studios with no past shows are a second risk: their predictions are flagged (QR-4).

**Explainability.** Who needs explanations: the acquisition team, for shortlist decisions.
- QR-1. The Model Card shows the **global feature importance** (which facts move the score most).
- QR-2. Each prediction can be explained by its **main contributing features**. Optional: decided in Milestone 4.

**Data privacy.** The data contains no personal data (titles, studios, aggregate community scores), so GDPR rights such as erasure do not apply to it.
- QR-8. The API **does not log IP addresses**, which count as personal data and which web servers record by default. No other user data is stored.

**System qualities.**

| ID | Quality | Requirement |
| --- | --- | --- |
| QR-3 | Reliability | If the model cannot be loaded, `/health` reports "not ready" and prediction endpoints return an error instead of a wrong answer. |
| QR-4 | Planning for mistakes | The model never decides alone: tiers are advice to a human. A prediction is flagged "low confidence" when the **studio is unknown or was never seen in training** (77 of 784 anime in 2021–2022, about 1 in 10). |
| QR-5 | Scalability | The service ranks a season of up to **300 shows in one request, in under 5 seconds** (a full season has 160–250 shows across the six types). Load-tested in Milestone 6; many users at once: see PR-5. |
| QR-6 | Maintainability | Standard layout (Cookiecutter Data Science), linted (Ruff), tested (Pytest), every change through a pull request. |
| QR-7 | Adaptability | Retraining is one command (DVC pipeline), run **every 3 months, before each season**, or earlier when drift is detected. The newest usable data is one season behind (DR-2). The new model **replaces the current one only if its MAE is not higher** on the newest finished season, which is kept out of the training of both. |

---

## 6 · Model requirements checklist

| # | Question | Answer |
| --- | --- | --- |
| 1 | Minimum performance? | PR-1 and PR-2: ≥ 15% lower MAE than the mean baseline, lower than the "recent mean of the same type" baseline, not worse on any group. |
| 2 | Runtime needs? | < 1 s per prediction; a season of up to 300 shows in < 5 s; CPU only; negligible cost. |
| 3 | Evolution needs? | One retraining every 3 months, before each season, or on drift (QR-7); the new model must do at least as well as the current one; training takes minutes; no incremental learning needed. |
| 4 | Explainability needs? | Global feature importance required; per-prediction explanations optional (QR-1, QR-2). |
| 5 | Safety and fairness concerns? | No safety risk to people; fairness = per-group quality (PR-2); a human makes every decision (QR-4). |
| 6 | Security and privacy concerns? | No personal data in the dataset; IP addresses not logged (QR-8); API input validation (FR-5); secrets (DagsHub token) kept out of the repository. |
| 7 | Data available? | 10,575 cleaned anime from a public snapshot; known gaps and the popularity bias documented. |

---

## 7 · Trustworthy AI and the AI Act

> Not legal advice: a course-level assessment based on the EU AI Act (Regulation (EU) 2024/1689, as amended in July 2026 by the Digital Omnibus on AI, Regulation (EU) 2026/1744) and the EU Ethics Guidelines for Trustworthy AI (2019).

**AI Act risk level: minimal risk.**
- Not a prohibited practice (Art. 5): no manipulation, social scoring or biometric use.
- Not high-risk (Art. 6 and Annex III): it does not decide on people's access to jobs, education, credit, essential services, law enforcement or justice. It ranks TV shows for a business decision.
- No specific transparency duty (Art. 50): it does not chat with people or generate content presented to the public; it returns scores to business users. An LLM assistant calling the MCP tool carries its own transparency duties as a separate system.
- Consequence: **no obligations beyond AI literacy** (Art. 4), which applies to providers and deployers at every risk level: the people who run the system must be supported in understanding it. Since the 2026 amendment no specific level is required. The Model Card and this documentation serve that purpose.
- Voluntary good practice is followed as well (documentation, human oversight, monitoring).

**The 7 key requirements of Trustworthy AI, and how the project covers them.**

| Requirement | How |
| --- | --- |
| Human agency and oversight | Tiers are advice; a human decides (QR-4). |
| Technical robustness and safety | Input validation, reliability rules, tests, monitoring (FR-5, QR-3, PR-4). |
| Privacy and data governance | No personal data; IP addresses not logged (QR-8); versioned, documented data (DR-1, DR-9). |
| Transparency | ML Canvas, Dataset Card, Model Card; model version returned with every prediction (FR-1). |
| Diversity, non-discrimination and fairness | Per-group quality check (PR-2). |
| Societal and environmental well-being | Small CPU model; negligible energy use. |
| Accountability | Every change through a pull request; experiments tracked in MLflow; decisions logged. |

---

## 8 · Where each requirement is verified

| Requirement | Verified by | Milestone |
| --- | --- | --- |
| DR-1 – DR-5, DR-7, DR-10 | cleaning and split steps + Great Expectations checks | M2, M3 |
| DR-6 | unit tests of the features step (statistics learned on the training years only) | M3 |
| DR-8 | `notebooks/check_data_requirements.py`, then data checks on the split | M3 |
| DR-9 | DVC pipeline | M2 |
| PR-1, PR-2 | evaluation stage + MLflow: must pass before a model is registered | M2 |
| PR-3 | evaluation stage + MLflow: reported only | M2 |
| FR-2 | unit tests of the tier and tie rules | M3 |
| FR-1, FR-3, FR-4, FR-5, QR-3, QR-4, QR-8 | API and MCP tests | M4 |
| QR-1 | Model Card | M4 |
| QR-2 | optional; decided in Milestone 4 | M4 |
| QR-6 | Ruff and Pytest, then run automatically by GitHub Actions on every pull request | M3, M5 |
| PR-5, QR-5 | Locust load test on the running service | M6 |
| PR-4, QR-7 | monitoring + drift detection | M6 |

## Change log

- v0.1 (2026-12-09): first draft, Milestone 1.
- v0.2 (2026-12-10): Section 2 reviewed. FR-1 score limited to 1–10; FR-2 full-precision ranking, rounding and low-tier ties fixed, returns score, rank and tier; FR-3 both tools on MCP; FR-5 required fields, ranges and whole-list rejection defined.
- v0.3 (2026-12-10): Section 3 reviewed on the real data. DR-2 finished shows only; DR-3 adult genre; DR-4 allowed list, "Award Winning" removed; DR-5 year-only dates; DR-6 no episode flag; DR-8 four groups (also PR-2); DR-10 added; counts updated.
- v0.4 (2026-12-10): Section 4 reviewed. Test years used once; PR-1 second baseline; PR-3 target 40%, not blocking; PR-4 one bad season vs two; PR-5 load conditions.
- v0.5 (2026-12-10): Section 5 reviewed. QR-2 stays optional; QR-4 studio rule only; QR-5 300 shows in 5 s; QR-8 no IP addresses in logs.
- v0.6 (2026-12-10): QR-7 retraining every 3 months with a replacement rule; PR-4 two bad seasons lead to a review; Section 6 approved.
- v1.0 (2026-12-10): Section 7 AI literacy duty corrected and 2026 amendment added; Section 8 covers every requirement; PR-5 checked in Milestone 6. Review complete.
