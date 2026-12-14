"""Experiments 5-8: Linear Regression optimization."""
import argparse

import numpy as np
import pandas as pd

from models.linear_regression_optimized import create_optimized_linear_regression
from src.run_experiments import load_training_data
from src.experiment_utils import (
    TABLES_DIR, METRICS, CONFUSION_COLUMNS, RANKING_COLUMNS,
    load_saved_results, verify_predictions, get_results,
    summarize_results, evaluate_thresholds, save_comparison
)

BASELINES = ["Majority Baseline", "Linear Regression Baseline", "Linear Regression Scaled"]
CORRELATION_THRESHOLDS = [0.99, 0.95, 0.90]
CLIPPING_CONFIGURATIONS = [(0.005, 0.995), (0.01, 0.99), (0.05, 0.95)]
THRESHOLDS = np.round(np.arange(0.01, 0.51, 0.01), 2)
DISPLAY_METRICS = [f"{metric}_mean" for metric in METRICS] + ["TP", "FP", "FN", "TN"]


def create_model(correlation, clipping):
    return create_optimized_linear_regression(
        scale=True, correlation_threshold=correlation, clipping=clipping
    )


def summarize_linear_regression(results, detailed=False):
    metrics = METRICS + ["Rank", "Fitted Features"]
    summary = results.groupby("Model")[metrics].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    diagnostics = {
        "Minimum_Score": ("Minimum Score", "min"),
        "Maximum_Score": ("Maximum Score", "max")
    }
    if detailed:
        diagnostics.update({
            "Minimum_Rank": ("Rank", "min"),
            "Maximum_Rank": ("Rank", "max"),
            "Minimum_Features": ("Fitted Features", "min"),
            "Maximum_Features": ("Fitted Features", "max")
        })
    summary = summary.reset_index()

    diagnostic_summary = results.groupby("Model").agg(
        **diagnostics
    ).reset_index()

    confusion = results.groupby("Model")[CONFUSION_COLUMNS].sum()
    confusion = confusion.reset_index()

    summary = summary.merge(diagnostic_summary, on="Model")
    summary = summary.merge(confusion, on="Model")

    return summary

# Experiments 5-6

def analyze_preprocessing(X, y):
    all_results = []
    for name in BASELINES:
        folds, predictions = load_saved_results(name)
        verify_predictions(predictions, y)
        all_results.append(folds)

    configurations = []

    for corr in CORRELATION_THRESHOLDS:
        name = f"Linear Regression Corr {corr:.2f}"
        configurations.append((name, corr, None))

    for clip in CLIPPING_CONFIGURATIONS:
        name = f"Linear Regression Clip {clip[0]}"
        configurations.append((name, None, clip))
        
    for name, corr, clip in configurations:
        folds, _ = get_results(name, create_model(corr, clip), X, y, regression=True)
        all_results.append(folds)

    results = pd.concat(all_results, ignore_index=True)
    assert len(results) == 90
    results.to_csv(TABLES_DIR / "linear_regression_all_fold_results.csv", index=False)
    summary = summarize_linear_regression(results, detailed=True)
    summary.to_csv(TABLES_DIR / "linear_regression_experiment_comparison.csv", index=False)
    print("\nLINEAR REGRESSION PREPROCESSING SUMMARY")
    print(summary.T.round(4).to_string())


# Experiment 7

def analyze_combined(X, y):
    previous = pd.read_csv(TABLES_DIR / "linear_regression_all_fold_results.csv")
    assert len(previous) == 90
    all_results = [previous]
    for corr in CORRELATION_THRESHOLDS:
        for clip in CLIPPING_CONFIGURATIONS[:2]:
            name = f"Linear Regression Corr {corr:.2f} Clip {clip[0]}"
            folds, _ = get_results(name, create_model(corr, clip), X, y, regression=True)
            all_results.append(folds)

    results = pd.concat(all_results, ignore_index=True)
    assert len(results) == 150
    results.to_csv(TABLES_DIR / "linear_regression_combined_fold_results.csv", index=False)
    summary = summarize_linear_regression(results)
    summary.to_csv(TABLES_DIR / "linear_regression_combined_comparison.csv", index=False)
    print("\nCOMBINED PREPROCESSING SUMMARY")
    print(summary.T.round(4).to_string())


# Experiment 8

def analyze_thresholds(X, y):
    previous = pd.read_csv(TABLES_DIR / "linear_regression_combined_comparison.csv")
    names = previous.loc[previous["Model"].str.startswith("Linear Regression"), "Model"].tolist()
    assert len(names) == len(set(names)) == 14
    all_results = []
    for name in names:
        _, predictions = load_saved_results(name)
        verify_predictions(predictions, y)
        print(f"\nEvaluating: {name}")
        results = evaluate_thresholds(predictions, name, THRESHOLDS, score_type="Regression")
        # Preserve the original Experiment 8 CSV schema and row ordering.
        results = results[METRICS + CONFUSION_COLUMNS + ["Model", "Threshold", "Fold"]]
        all_results.append(results.sort_values(["Threshold", "Fold"]))

    results = pd.concat(all_results, ignore_index=True)
    assert len(results) == 7000
    results.to_csv(TABLES_DIR / "linear_regression_threshold_fold_results.csv", index=False)
    summary = summarize_results(results, ["Model", "Threshold"])
    assert len(summary) == 700
    summary.sort_values(["Model", "Threshold"]).to_csv(
        TABLES_DIR / "linear_regression_threshold_comparison.csv", index=False
    )
    best = summary.sort_values(RANKING_COLUMNS, ascending=False).groupby(
        "Model", sort=False
    ).head(1).reset_index(drop=True)
    save_comparison(best, "linear_regression_best_thresholds.csv",
                    "BEST LINEAR REGRESSION THRESHOLDS", ["Model", "Threshold"] + DISPLAY_METRICS)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True,
                        choices=["preprocessing", "combined", "threshold"])
    args = parser.parse_args()
    X, y = load_training_data()
    experiments = {
        "preprocessing": analyze_preprocessing,
        "combined": analyze_combined,
        "threshold": analyze_thresholds
    }
    experiments[args.experiment](X, y)
    print(f"\n{args.experiment.capitalize()} experiment completed successfully.")


if __name__ == "__main__":
    main()
