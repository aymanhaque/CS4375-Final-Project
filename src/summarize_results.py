"""Print the project's key results on one screen.

This script only READS saved result files; it never trains a model or changes a file.
Each section names the file it reads, so you can open that file for more detail.

Run from the project root:  python -m src.summarize_results
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
pd.set_option("display.max_colwidth", 55)


def section(title, filename):
    print("\n" + "=" * 90)
    print(title)
    print(f"source: results/tables/{filename}")
    print("=" * 90)


def load(filename):
    """Read a table, or say so if it does not exist yet."""
    path = TABLES / filename
    if not path.exists():
        print(f"(not found yet: {filename})")
        return None
    return pd.read_csv(path)


def show(df, columns):
    columns = [c for c in columns if c in df.columns]
    print(df[columns].to_string(index=False, float_format=lambda v: f"{v:.3f}"))


# 1. Default baselines (Experiments 0-4)
def default_baselines():
    section("1. DEFAULT BASELINES: 10-fold CV, no tuning, default threshold",
            "cv_experiment_comparison.csv")
    df = load("cv_experiment_comparison.csv")
    if df is None:
        return
    show(df.sort_values("F1_mean", ascending=False),
         ["Model", "Recall_mean", "Precision_mean", "F1_mean", "F1_std",
          "ROC-AUC_mean", "Average Precision_mean"])


# 2. Best tuned configuration per model (Experiments 8, 13, 16, 19 + Muhd's)
BEST_THRESHOLD_FILES = [
    "linear_regression_best_thresholds.csv",
    "logistic_regression_best_thresholds.csv",
    "naive_bayes_best_thresholds.csv",
    "random_forest_best_thresholds.csv",
    "xgboost_best_thresholds.csv",
    "mlp_best_thresholds.csv",
    "linear_svm_best_thresholds.csv",
]


def tuning_winners():
    section("2. BEST TUNED SETTING + THRESHOLD PER MODEL (mean 10-fold CV)",
            "<model>_best_thresholds.csv")
    rows = []
    for filename in BEST_THRESHOLD_FILES:
        if not (TABLES / filename).exists():
            continue
        df = pd.read_csv(TABLES / filename).sort_values(
            ["F1_mean", "Average Precision_mean"], ascending=False)
        rows.append(df.iloc[0])
    if not rows:
        print("(no best-threshold tables found)")
        return
    winners = pd.DataFrame(rows).sort_values("F1_mean", ascending=False)
    show(winners, ["Model", "Score Type", "Threshold", "Recall_mean",
                   "Precision_mean", "F1_mean", "F1_std", "Average Precision_mean"])


# 3. Held-out test set (Experiment 21)
def final_test():
    for filename in ["nicole_final_test_comparison.csv",
                     "combined_final_test_comparison.csv"]:
        if filename.startswith("combined") and not (TABLES / filename).exists():
            continue
        section("3. HELD-OUT TEST SET (2,046 companies, 66 bankrupt), used once",
                filename)
        df = load(filename)
        if df is not None:
            show(df, ["Model", "Threshold", "Recall", "Precision", "F1", "ROC-AUC",
                      "Average Precision", "TP", "FN", "FP",
                      "Train Error", "Test Error"])


# 4. Robustness: nested repeated splits (Experiment 23)
def robustness():
    section("4. ROBUSTNESS: test F1 over 10 splits, re-tuned inside each split",
            "nested_split_summary.csv, nested_split_results.csv")
    summary = load("nested_split_summary.csv")
    results = load("nested_split_results.csv")
    if summary is None or results is None:
        return
    tuned = results[results["Model"] != "Majority Baseline"]
    optimism = (tuned["Inner CV F1"] - tuned["F1"]).groupby(tuned["Model"]).mean()
    distinct = tuned.groupby("Model")["Chosen Settings"].nunique()
    summary = summary.set_index("Model")
    summary["Optimism (CV F1 - test F1)"] = optimism
    summary["Distinct settings chosen"] = distinct
    show(summary.reset_index().sort_values("F1_mean", ascending=False),
         ["Model", "F1_mean", "F1_std", "Average Precision_mean",
          "Optimism (CV F1 - test F1)", "Distinct settings chosen"])


# 5. McNemar's test (Experiment 24)
def mcnemar():
    section("5. McNEMAR'S TEST: which differences are real? (Holm-corrected, 0.05)",
            "mcnemar_results.csv")
    df = load("mcnemar_results.csv")
    if df is None:
        return
    significant = df[df["Significant"]]
    print(f"{len(significant)} of {len(df)} comparisons are significant.\n")
    print("Significant (excluding the majority baseline):")
    show(significant[significant["Model A"] != "Majority Baseline"],
         ["Companies", "Model A", "Model B", "A Right B Wrong",
          "B Right A Wrong", "Holm p-value"])
    print("\nNot significant (bankrupt companies only):")
    show(df[(~df["Significant"]) & (df["Companies"] == "Bankrupt only")],
         ["Model A", "Model B", "A Right B Wrong", "B Right A Wrong", "Holm p-value"])


# 6. Learning curves (Experiment 25)
def learning_curves():
    section("6. LEARNING CURVES: overfitting gap at full training size",
            "learning_curve_summary.csv")
    df = load("learning_curve_summary.csv")
    if df is None:
        return
    full = df[df["Fraction"] == 1.0].copy()
    smallest = df[df["Fraction"] == df["Fraction"].min()].set_index("Model")
    full["Gap (train - validation)"] = full["Train F1_mean"] - full["Validation F1_mean"]
    full["Validation F1 at 10% data"] = full["Model"].map(smallest["Validation F1_mean"])
    show(full.sort_values("Gap (train - validation)"),
         ["Model", "Train F1_mean", "Validation F1_mean",
          "Gap (train - validation)", "Validation F1 at 10% data"])
    print("\nGap near 0 with low scores = underfitting; large gap = overfitting.")


# 7. Failure cases
def failure_cases():
    section("7. FAILURE CASES: median ratios of missed vs caught bankruptcies",
            "failure_case_medians.csv")
    df = load("failure_case_medians.csv")
    if df is not None:
        print(df.rename(columns={df.columns[0]: "Feature"})
                .to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def main():
    default_baselines()
    tuning_winners()
    final_test()
    robustness()
    mcnemar()
    learning_curves()
    failure_cases()
    print("\nDone. Open the source files above for full detail.")


if __name__ == "__main__":
    main()
