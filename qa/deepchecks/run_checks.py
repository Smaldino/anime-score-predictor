"""Deepchecks data suites on the training and validation years (theory 3C Deepchecks).

Runs in its own environment (qa/deepchecks/pyproject.toml): Deepchecks 0.19.1 does not
work with the project's scikit-learn 1.9 / numpy 2 / pandas 3. This script therefore
imports nothing from `anime_score`; the column lists below repeat the allowed list of
anime_score/features.py (DR-4), and a test in tests/test_deepchecks_setup.py checks that
the two stay the same.

Two suites, on the clean columns the model receives (before feature preparation):

    data_integrity          on train.csv: mixed types, mixed gaps, odd strings,
                            duplicates, conflicting rows, outliers
    train_test_validation   train.csv vs validation.csv: feature and label drift,
                            new categories, anime in both files (index leakage)

The test years (test.csv) are left out on purpose: they are looked at once, by
final_test.py only (DR-7).

This is a REPORT, not a gate: drift between 2020 and 2022 is expected (the anime market
changes), so failed conditions are listed but do not stop `dvc repro`. The blocking data
checks are the Great Expectations stages (anime_score/validation.py).

Output:
    reports/deepchecks/data_integrity.html, train_validation.html   (DVC-cached, large)
    reports/deepchecks/summary.json                                  (small, in Git)

Usage (from the project root; dvc repro runs exactly this):
    uv run --project qa/deepchecks python qa/deepchecks/run_checks.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import warnings

import pandas as pd

ID_COLUMN = "mal_id"
LABEL = "score"
NUMERIC_COLUMNS = ["year", "episodes", "duration_min"]
CATEGORICAL_COLUMNS = ["type", "source", "rating", "season"]
LIST_COLUMNS = ["genres", "themes", "studios", "producers", "demographics"]
# The allowed list (DR-4), in the order of anime_score.features.FEATURE_COLUMNS.
FEATURE_COLUMNS = [*NUMERIC_COLUMNS, *CATEGORICAL_COLUMNS, *LIST_COLUMNS]
RANDOM_STATE = 42  # some checks sample rows: fixed seed, same report on every run


def load(path: Path) -> pd.DataFrame:
    """The allowed columns and the score, indexed by mal_id (for the leakage check)."""
    if not path.is_file():
        raise SystemExit(f"file not found: {path} (run `dvc repro`)")
    df = pd.read_csv(path)
    missing = [c for c in [ID_COLUMN, LABEL, *FEATURE_COLUMNS] if c not in df.columns]
    if missing:
        raise SystemExit(f"columns missing from {path.name}: {missing}")
    # The list columns ("Comedy, Drama") are compared as whole strings: a category each.
    return df.set_index(ID_COLUMN)[[*FEATURE_COLUMNS, LABEL]]


def summarise(suite_result: object) -> dict[str, object]:
    """Per check: did it run, and did its conditions pass (Deepchecks' own verdict)?"""
    checks = []
    for result in suite_result.results:
        if type(result).__name__ == "CheckFailure":
            # Not applicable here (e.g. a classification-only check), or it crashed.
            checks.append(
                {"check": result.header, "status": "not run", "reason": str(result.exception)}
            )
            continue
        conditions = [
            {"condition": c.name, "passed": bool(c.is_pass()), "details": c.details}
            for c in result.conditions_results
        ]
        status = (
            "no condition"
            if not conditions
            else ("pass" if all(c["passed"] for c in conditions) else "fail")
        )
        checks.append({"check": result.get_header(), "status": status, "conditions": conditions})
    counts = {
        s: sum(c["status"] == s for c in checks)
        for s in ("pass", "fail", "no condition", "not run")
    }
    return {"suite": suite_result.name, "counts": counts, "checks": checks}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/deepchecks"))
    args = parser.parse_args()

    # Imported here, so `--help` and the input checks work without the heavy import.
    from deepchecks.tabular import Dataset
    from deepchecks.tabular.suites import data_integrity, train_test_validation

    train = load(args.data_dir / "train.csv")
    validation = load(args.data_dir / "validation.csv")

    def dataset(df: pd.DataFrame) -> Dataset:
        return Dataset(
            df,
            label=LABEL,
            cat_features=[*CATEGORICAL_COLUMNS, *LIST_COLUMNS],
            set_index_from_dataframe_index=True,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {"data": {"train": len(train), "validation": len(validation)}, "suites": []}
    with warnings.catch_warnings():
        # Deepchecks 0.19.1 on older libraries prints many deprecation warnings.
        warnings.simplefilter("ignore")
        runs = [
            ("data_integrity", data_integrity(random_state=RANDOM_STATE).run(dataset(train))),
            (
                "train_validation",
                train_test_validation(random_state=RANDOM_STATE).run(
                    dataset(train), dataset(validation)
                ),
            ),
        ]
        for name, result in runs:
            result.save_as_html(str(args.output_dir / f"{name}.html"), as_widget=False)
            summary["suites"].append({"file": f"{name}.html", **summarise(result)})

    path = args.output_dir / "summary.json"
    path.write_text(
        json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8", newline="\n"
    )
    for suite in summary["suites"]:
        print(f"{suite['file']:<24} {suite['counts']}")
        for check in suite["checks"]:
            if check["status"] == "fail":
                print(f"    FAIL  {check['check']}")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
