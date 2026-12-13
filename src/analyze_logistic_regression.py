"""Experiments 9-13: Logistic Regression optimization."""
import argparse

import numpy as np
import pandas as pd

from models.logistic_regression import create_logistic_regression
from src.run_experiments import load_training_data
from src.experiment_utils import (
    TABLES_DIR, PREDICTIONS_DIR, METRICS, CONFUSION_COLUMNS,
    model_filename, get_results, load_saved_results, verify_predictions,
    summarize_results, evaluate_thresholds, save_comparison
)

PREFIX = "Logistic Regression"
PREPROCESSING_CONFIGURATIONS = [
    (f"{PREFIX} Baseline", False, None, None),
    (f"{PREFIX} Scaled", True, None, None),
    (f"{PREFIX} Corr 0.99", True, 0.99, None),
    (f"{PREFIX} Corr 0.95", True, 0.95, None),
    (f"{PREFIX} Clip 0.005", True, None, (0.005, 0.995)),
    (f"{PREFIX} Clip 0.01", True, None, (0.01, 0.99)),
    (f"{PREFIX} Corr 0.99 Clip 0.005", True, 0.99, (0.005, 0.995)),
    (f"{PREFIX} Corr 0.99 Clip 0.01", True, 0.99, (0.01, 0.99)),
    (f"{PREFIX} Corr 0.95 Clip 0.01", True, 0.95, (0.01, 0.99)),
]
REGULARIZATION_CONFIGURATIONS = [
    ("Logistic Regression Corr 0.99 Clip 0.01",
     True, 0.99, (0.01, 0.99)),

    ("Logistic Regression Corr 0.99 Clip 0.005",
     True, 0.99, (0.005, 0.995)),

    ("Logistic Regression Clip 0.005",
     True, None, (0.005, 0.995)),
]
C_VALUES = [0.01, 0.1, 1.0, 10.0, 100.0]
WEIGHT_C_VALUES = [1, 10]
PREPROCESSING_NAME = REGULARIZATION_CONFIGURATIONS[0][0]
WEIGHT_CONFIGURATIONS = [
    ("Weight 2", {0: 1, 1: 2}),
    ("Weight 5", {0: 1, 1: 5}),
    ("Weight 10", {0: 1, 1: 10}),
    ("Weight 20", {0: 1, 1: 20}),
    ("Balanced", "balanced"),
]
THRESHOLDS = np.round(np.arange(0.01, 1.00, 0.01), 2)
DISPLAY_METRICS = [f"{metric}_mean" for metric in METRICS] + ["TP", "FP", "FN", "TN"]


def create_model(scale, correlation, clipping, C=1.0, class_weight=None):
    return create_logistic_regression(
        scale=scale, correlation_threshold=correlation, clipping=clipping,
        C=C, class_weight=class_weight, max_iter=5000, random_state=42
    )


def configuration_names():
    """Return the names of all evaluated configurations."""
    names = []

    for name, scale, corr, clip in PREPROCESSING_CONFIGURATIONS:
        names.append(name)

    for name, scale, corr, clip in REGULARIZATION_CONFIGURATIONS:
        for C in C_VALUES:
            if C != 1.0:
                names.append(f"{name} C {C}")

    for C in WEIGHT_C_VALUES:
        for weight, class_weight in WEIGHT_CONFIGURATIONS:
            names.append(f"{PREPROCESSING_NAME} C {C} {weight}")

    assert len(names) == len(set(names)) == 31

    return names


def summarize_original(results, groups):
    """Summarize Experiments 9-12 using their original ranking criteria."""
    summary = results.groupby(groups)[METRICS].agg(["mean", "std"])

    summary.columns = [
        f"{metric}_{stat}"
        for metric, stat in summary.columns
    ]

    summary = summary.reset_index()

    confusion = results.groupby(groups)[CONFUSION_COLUMNS].sum()
    confusion = confusion.reset_index()

    summary = summary.merge(confusion, on=groups)

    summary = summary.sort_values(
        ["F1_mean", "Average Precision_mean"],
        ascending=False,
    )

    return summary.reset_index(drop=True)
# Experiments 9-10

def analyze_preprocessing(X, y):
    all_results = []
    for name, scale, corr, clip in PREPROCESSING_CONFIGURATIONS:
        folds, _ = get_results(name, create_model(scale, corr, clip), X, y)
        all_results.append(folds)
    results = pd.concat(all_results, ignore_index=True)
    assert len(results) == 90
    results.to_csv(TABLES_DIR / "logistic_regression_all_fold_results.csv", index=False)
    summary = summarize_original(results, ["Model"])
    save_comparison(summary, "logistic_regression_preprocessing_comparison.csv",
                    "LOGISTIC REGRESSION PREPROCESSING", ["Model"] + DISPLAY_METRICS)


# Experiment 11

def analyze_regularization(X, y):
    all_results = []
    for name, scale, corr, clip in REGULARIZATION_CONFIGURATIONS:
        for C in C_VALUES:
            model_name = name if C == 1.0 else f"{name} C {C}"
            folds, _ = get_results(model_name, create_model(scale, corr, clip, C), X, y)
            folds = folds.copy()
            folds["Preprocessing"] = name
            folds["C"] = C
            all_results.append(folds)
    results = pd.concat(all_results, ignore_index=True)
    assert len(results) == 150
    results.to_csv(TABLES_DIR / "logistic_regression_regularization_fold_results.csv", index=False)
    groups = ["Model", "Preprocessing", "C"]
    summary = summarize_original(results, groups)
    save_comparison(summary, "logistic_regression_regularization_comparison.csv",
                    "LOGISTIC REGRESSION REGULARIZATION", groups + DISPLAY_METRICS)
    best = summary.groupby("Preprocessing", sort=False).head(1).reset_index(drop=True)
    save_comparison(best, "logistic_regression_best_regularization.csv",
                    "BEST C PER PREPROCESSING", groups + DISPLAY_METRICS)


# Experiment 12

def analyze_weights(X, y):
    previous = pd.read_csv(TABLES_DIR / "logistic_regression_regularization_fold_results.csv")
    all_results = []
    for C in WEIGHT_C_VALUES:
        control = previous[(previous["Preprocessing"] == PREPROCESSING_NAME)
                           & (previous["C"] == C)].copy()
        assert len(control) == control["Fold"].nunique() == 10
        assert control["TP"].sum() + control["FN"].sum() == y.sum()
        assert control["TN"].sum() + control["FP"].sum() == (y == 0).sum()
        control["Weight"] = "Unweighted"
        all_results.append(control)
    for C in WEIGHT_C_VALUES:
        for weight_name, class_weight in WEIGHT_CONFIGURATIONS:
            name = f"{PREPROCESSING_NAME} C {C} {weight_name}"
            model = create_model(True, 0.99, (0.01, 0.99), C, class_weight)
            folds, _ = get_results(name, model, X, y)
            folds = folds.copy()
            folds["Preprocessing"] = PREPROCESSING_NAME
            folds["C"] = C
            folds["Weight"] = weight_name
            all_results.append(folds)
    results = pd.concat(all_results, ignore_index=True)
    assert len(results) == 120
    assert (results.groupby(["C", "Weight"]).size() == 10).all()
    results.to_csv(TABLES_DIR / "logistic_regression_weight_fold_results.csv", index=False)
    groups = ["Model", "C", "Weight"]
    summary = summarize_original(results, groups)
    save_comparison(summary, "logistic_regression_weight_comparison.csv",
                    "LOGISTIC REGRESSION CLASS WEIGHTS", groups + DISPLAY_METRICS)
    best = summary.groupby("C", sort=False).head(1)
    save_comparison(best, "logistic_regression_best_weights.csv",
                    "BEST WEIGHTS PER C", groups + DISPLAY_METRICS)


# Experiment 13

def analyze_thresholds(X, y):
    names = set()
    for stage in ("preprocessing", "regularization", "weight"):
        comparison = pd.read_csv(TABLES_DIR / f"logistic_regression_{stage}_comparison.csv")
        names.update(comparison["Model"])
    assert names == set(configuration_names())
    all_results = []
    for name in sorted(names):
        _, predictions = load_saved_results(name)
        verify_predictions(predictions, y, probability=True)
        print(f"Evaluating thresholds: {name}")
        all_results.append(evaluate_thresholds(predictions.sort_values("Row"), name, THRESHOLDS)
                           .drop(columns="Score Type"))
    results = pd.concat(all_results, ignore_index=True)
    assert len(results) == 30690
    summary = summarize_results(results, ["Model", "Threshold"])
    assert len(summary) == 3069
    summary.to_csv(TABLES_DIR / "logistic_regression_threshold_comparison.csv", index=False)
    best = summary.groupby("Model", sort=False).head(1)
    assert len(best) == 31
    save_comparison(best, "logistic_regression_best_thresholds.csv",
                    "BEST LOGISTIC REGRESSION THRESHOLDS", ["Model", "Threshold"] + DISPLAY_METRICS)
    print("Additional model fits: 0")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True,
                        choices=["preprocessing", "regularization", "weights", "threshold"])
    args = parser.parse_args()
    X, y = load_training_data()
    experiments = {"preprocessing": analyze_preprocessing,
                   "regularization": analyze_regularization,
                   "weights": analyze_weights, "threshold": analyze_thresholds}
    experiments[args.experiment](X, y)
    print(f"\n{args.experiment.capitalize()} experiment completed successfully.")


if __name__ == "__main__":
    main()
