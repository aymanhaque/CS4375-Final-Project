"""Experiments 14-16: Gaussian Naive Bayes optimization."""
import argparse

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

from models.naive_bayes_optimized import create_optimized_naive_bayes
from src.run_experiments import load_training_data

from src.experiment_utils import (
    TABLES_DIR,
    PREDICTIONS_DIR,
    model_filename,
    load_saved_results,
    verify_predictions,
    summarize_results,
    evaluate_thresholds,
    score_diagnostics,
    save_comparison,
    get_results
)


PREPROCESSING_CONFIGURATIONS = [
    ("Naive Bayes Corr 0.95", 0.95, None),
    ("Naive Bayes Corr 0.99", 0.99, None),
    ("Naive Bayes Clip 0.005", None, (0.005, 0.995)),
    ("Naive Bayes Clip 0.01", None, (0.01, 0.99)),
    ("Naive Bayes Corr 0.95 Clip 0.01", 0.95, (0.01, 0.99)),
    ("Naive Bayes Corr 0.99 Clip 0.01", 0.99, (0.01, 0.99)),
    ("Naive Bayes Corr 0.99 Clip 0.005", 0.99, (0.005, 0.995))
]

SELECTED_CONFIGURATIONS = [
    ("Naive Bayes Corr 0.99 Clip 0.005", 0.99, (0.005, 0.995)),
    ("Naive Bayes Corr 0.95 Clip 0.01", 0.95, (0.01, 0.99))
]

SMOOTHING_VALUES = [1e-9, 1e-7, 1e-5, 1e-3, 1e-1]

PROBABILITY_THRESHOLDS = np.round(
    np.arange(0.01, 1.00, 0.01), 2
)

LOG_ODDS_THRESHOLDS = np.arange(-10, 101, 1)

DISPLAY_METRICS = [
    "Accuracy_mean",
    "Precision_mean",
    "Recall_mean",
    "F1_mean",
    "ROC-AUC_mean",
    "Average Precision_mean",
    "TP", "FP", "FN", "TN"
]

"""Create Gaussian Naive Bayes with selected preprocessing."""
def create_model(correlation, clipping, smoothing=1e-9):

    return create_optimized_naive_bayes(
        scale=True,
        correlation_threshold=correlation,
        clipping=clipping,
        var_smoothing=smoothing,
        priors=None
    )

# Experiment 14
"""Compare feature preprocessing configurations."""
def analyze_preprocessing(X, y):

    all_results = []

    for name in ["Naive Bayes Baseline", "Naive Bayes Scaled"]:

        folds, predictions = load_saved_results(name)

        verify_predictions(predictions, y, probability=True)

        all_results.append(folds)

    for name, correlation, clipping in PREPROCESSING_CONFIGURATIONS:

        model = create_model(correlation, clipping)

        folds, _ = get_results(name, model, X, y)

        all_results.append(folds)

    results = pd.concat(all_results, ignore_index=True)

    assert len(results) == 90

    results.to_csv(
        TABLES_DIR / "naive_bayes_all_fold_results.csv",
        index=False
    )

    summary = summarize_results(results, ["Model"])

    save_comparison(
        summary,
        "naive_bayes_preprocessing_comparison.csv",
        "NAIVE BAYES PREPROCESSING COMPARISON",
        ["Model"] + DISPLAY_METRICS
    )


# Experiment 15
"""Evaluate variance smoothing and probability saturation."""
def analyze_smoothing(X, y):

    all_results = []
    diagnostics = []

    for name, correlation, clipping in SELECTED_CONFIGURATIONS:

        for smoothing in SMOOTHING_VALUES:

            model_name = (
                name if smoothing == 1e-9
                else f"{name} Smoothing {smoothing:g}"
            )

            model = create_model(
                correlation, clipping, smoothing
            )

            folds, predictions = get_results(
                model_name, model, X, y
            )

            folds["Preprocessing"] = name
            folds["Variance Smoothing"] = smoothing

            all_results.append(folds)

            diagnostics.append(
                score_diagnostics(predictions, model_name)
            )

    results = pd.concat(all_results, ignore_index=True)

    assert len(results) == 100

    results.to_csv(
        TABLES_DIR / "naive_bayes_smoothing_fold_results.csv",
        index=False
    )

    summary = summarize_results(
        results,
        ["Model", "Preprocessing", "Variance Smoothing"]
    )

    summary = summary.merge(
        pd.DataFrame(diagnostics), on="Model"
    )

    save_comparison(
        summary,
        "naive_bayes_smoothing_comparison.csv",
        "NAIVE BAYES VARIANCE SMOOTHING COMPARISON",
        ["Preprocessing", "Variance Smoothing"] + DISPLAY_METRICS
    )

    print("\nPROBABILITY SATURATION DIAGNOSTICS")
    print(pd.DataFrame(diagnostics).to_string(index=False))

"""Generate out-of-fold log-odds scores."""
def generate_log_odds(model, X, y):

    cv = StratifiedKFold(
        n_splits=10,
        shuffle=True,
        random_state=42
    )

    predictions = []

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X, y), start=1
    ):

        fitted = clone(model)

        fitted.fit(
            X.iloc[train_idx],
            y.iloc[train_idx]
        )

        assert np.array_equal(fitted.classes_, [0, 1])

        log_probabilities = fitted.predict_log_proba(
            X.iloc[val_idx]
        )

        scores = log_probabilities[:, 1] - log_probabilities[:, 0]

        predictions.append(pd.DataFrame({
            "Row": val_idx,
            "Fold": fold,
            "Actual": y.iloc[val_idx].to_numpy(),
            "Score": scores
        }))

        print(f"Log-odds generated: Fold {fold}")

    return pd.concat(
        predictions, ignore_index=True
    ).sort_values("Row").reset_index(drop=True)


# Experiment 16
"""Compare probability and log-odds thresholds."""
def analyze_thresholds(X, y):

    all_results = []

    for name, correlation, clipping in SELECTED_CONFIGURATIONS:

        model_name = f"{name} Smoothing 0.1"
        filename = model_filename(model_name)

        print(f"\nAnalyzing: {model_name}")

        _, probabilities = load_saved_results(model_name)

        probabilities = probabilities.sort_values(
            "Row"
        ).reset_index(drop=True)

        verify_predictions(probabilities, y, probability=True)

        all_results.append(
            evaluate_thresholds(
                probabilities,
                model_name,
                PROBABILITY_THRESHOLDS
            )
        )

        log_odds_path = (
            PREDICTIONS_DIR /
            f"{filename}_log_odds_predictions.csv"
        )

        if log_odds_path.exists():

            print("Reusing saved log-odds predictions")

            log_odds = pd.read_csv(log_odds_path)

        else:

            model = create_model(
                correlation, clipping, smoothing=0.1
            )

            log_odds = generate_log_odds(model, X, y)

        log_odds = log_odds.sort_values(
            "Row"
        ).reset_index(drop=True)

        verify_predictions(log_odds, y)

        assert np.array_equal(
            probabilities["Fold"].to_numpy(),
            log_odds["Fold"].to_numpy()
        )

        recovered = np.exp(
            -np.logaddexp(0, -log_odds["Score"].to_numpy())
        )

        np.testing.assert_allclose(
            recovered,
            probabilities["Score"].to_numpy(),
            rtol=1e-7,
            atol=1e-10
        )

        log_odds.to_csv(log_odds_path, index=False)

        print("Unique probability scores:", probabilities["Score"].nunique())
        print("Unique log-odds scores:", log_odds["Score"].nunique())

        all_results.append(
            evaluate_thresholds(
                log_odds,
                model_name,
                LOG_ODDS_THRESHOLDS,
                score_type="Log Odds"
            )
        )

    results = pd.concat(all_results, ignore_index=True)

    assert len(results) == 4200

    summary = summarize_results(
        results,
        ["Model", "Score Type", "Threshold"]
    )

    summary.to_csv(
        TABLES_DIR / "naive_bayes_threshold_comparison.csv",
        index=False
    )

    best = summary.groupby(
        ["Model", "Score Type"], sort=False
    ).head(1)

    save_comparison(
        best,
        "naive_bayes_best_thresholds.csv",
        "BEST NAIVE BAYES THRESHOLDS",
        ["Model", "Score Type", "Threshold"] + DISPLAY_METRICS
    )

    print("\nTOP 10 OVERALL CONFIGURATIONS")

    print(
        summary[
            ["Model", "Score Type", "Threshold"] + DISPLAY_METRICS
        ].head(10).to_string(index=False)
    )

    print(f"\nThreshold combinations: {len(summary)}")
    print(f"Total fold evaluations: {len(results)}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--experiment",
        required=True,
        choices=["preprocessing", "smoothing", "threshold"]
    )

    args = parser.parse_args()

    X, y = load_training_data()

    experiments = {
        "preprocessing": analyze_preprocessing,
        "smoothing": analyze_smoothing,
        "threshold": analyze_thresholds
    }

    experiments[args.experiment](X, y)

    print(f"\n{args.experiment.capitalize()} experiment completed successfully.")


if __name__ == "__main__":
    main()