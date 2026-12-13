import argparse

import numpy as np
import pandas as pd

from models.random_forest import create_random_forest
from src.run_experiments import load_training_data

from src.experiment_utils import (
    TABLES_DIR,
    get_results,
    load_saved_results,
    verify_predictions,
    summarize_results,
    evaluate_thresholds,
    save_comparison
)

CONFIGURATIONS = [
    ("Random Forest Baseline", 100, None, 1),
    ("Random Forest Trees 300", 300, None, 1),
    ("Random Forest Depth 5", 100, 5, 1),
    ("Random Forest Depth 10", 100, 10, 1),
    ("Random Forest Leaf 5", 100, None, 5),
    ("Random Forest Leaf 10", 100, None, 10),
    ("Random Forest Depth 10 Leaf 5", 100, 10, 5)
]

SELECTED_CONFIGURATIONS = [
    ("Random Forest Depth 10", 100, 10, 1),
    ("Random Forest Leaf 5", 100, None, 5),
    ("Random Forest Depth 10 Leaf 5", 100, 10, 5)
]

WEIGHT_CONFIGURATIONS = [
    ("Weight 5", {0: 1, 1: 5}),
    ("Weight 10", {0: 1, 1: 10}),
    ("Balanced", "balanced")
]

PROBABILITY_THRESHOLDS = np.round(
    np.arange(0.01, 1.00, 0.01), 2
)

DISPLAY_METRICS = [
    "Accuracy_mean",
    "Precision_mean",
    "Recall_mean",
    "F1_mean",
    "ROC-AUC_mean",
    "Average Precision_mean",
    "TP", "FP", "FN", "TN"
]


# Experiment 17
def analyze_hyperparameters(X, y):

    all_results = []

    for name, trees, depth, leaf in CONFIGURATIONS:

        model = create_random_forest(
            n_estimators=trees,
            max_depth=depth,
            min_samples_leaf=leaf,
            max_features="sqrt",
            class_weight=None,
            random_state=42
        )

        folds, _ = get_results(name, model, X, y)

        folds["Trees"] = trees
        folds["Max Depth"] = (
            str(depth) if depth is not None else "None"
        )
        folds["Min Samples Leaf"] = leaf

        all_results.append(folds)

    results = pd.concat(all_results, ignore_index=True)

    assert len(results) == len(CONFIGURATIONS) * 10

    results.to_csv(
        TABLES_DIR / "random_forest_hyperparameter_fold_results.csv",
        index=False
    )

    group_columns = [
        "Model",
        "Trees",
        "Max Depth",
        "Min Samples Leaf"
    ]

    summary = summarize_results(results, group_columns)

    save_comparison(
        summary,
        "random_forest_hyperparameter_comparison.csv",
        "RANDOM FOREST HYPERPARAMETER COMPARISON",
        group_columns + DISPLAY_METRICS
    )

    print(f"\nConfigurations evaluated: {len(summary)}")
    print(f"Total fold results: {len(results)}")


# Experiment 18
def analyze_weights(X, y):

    all_results = []

    for name, trees, depth, leaf in SELECTED_CONFIGURATIONS:

        weight_configurations = [
            ("Unweighted", None)
        ] + WEIGHT_CONFIGURATIONS

        for weight_name, class_weight in weight_configurations:

            model_name = (
                name if class_weight is None
                else f"{name} {weight_name}"
            )

            model = create_random_forest(
                n_estimators=trees,
                max_depth=depth,
                min_samples_leaf=leaf,
                max_features="sqrt",
                class_weight=class_weight,
                random_state=42
            )

            folds, _ = get_results(
                model_name, model, X, y
            )

            folds["Configuration"] = name
            folds["Weight"] = weight_name

            all_results.append(folds)

    results = pd.concat(
        all_results, ignore_index=True
    )

    assert len(results) == 120

    results.to_csv(
        TABLES_DIR / "random_forest_weight_fold_results.csv",
        index=False
    )

    group_columns = [
        "Model",
        "Configuration",
        "Weight"
    ]

    summary = summarize_results(
        results, group_columns
    )

    assert len(summary) == 12

    save_comparison(
        summary,
        "random_forest_weight_comparison.csv",
        "RANDOM FOREST CLASS WEIGHT COMPARISON",
        group_columns + DISPLAY_METRICS
    )

    best = summary.groupby(
        "Configuration", sort=False
    ).head(1)

    best.to_csv(
        TABLES_DIR / "random_forest_best_weights.csv",
        index=False
    )

    print("\nBEST WEIGHT PER CONFIGURATION")

    print(
        best[
            group_columns + DISPLAY_METRICS
        ].to_string(index=False)
    )

    print(f"\nConfigurations evaluated: {len(summary)}")
    print(f"Total fold results: {len(results)}")


# Experiment 19
def analyze_thresholds(X, y):

    hyperparameter_results = pd.read_csv(
        TABLES_DIR / "random_forest_hyperparameter_comparison.csv"
    )

    weight_results = pd.read_csv(
        TABLES_DIR / "random_forest_weight_comparison.csv"
    )

    model_names = pd.concat([
        hyperparameter_results["Model"],
        weight_results["Model"]
    ]).drop_duplicates().tolist()

    assert len(model_names) == 16

    all_results = []

    for model_name in model_names:

        print(f"\nAnalyzing: {model_name}")

        _, predictions = load_saved_results(model_name)

        verify_predictions(
            predictions, y, probability=True
        )

        threshold_results = evaluate_thresholds(
            predictions,
            model_name,
            PROBABILITY_THRESHOLDS
        )

        all_results.append(threshold_results)

    results = pd.concat(
        all_results, ignore_index=True
    )

    assert len(results) == 15840

    results.to_csv(
        TABLES_DIR / "random_forest_threshold_fold_results.csv",
        index=False
    )

    group_columns = [
        "Model",
        "Threshold"
    ]

    summary = summarize_results(
        results, group_columns
    )

    assert len(summary) == 1584

    summary.to_csv(
        TABLES_DIR / "random_forest_threshold_comparison.csv",
        index=False
    )

    best = summary.groupby(
        "Model", sort=False
    ).head(1)

    assert len(best) == 16

    save_comparison(
        best,
        "random_forest_best_thresholds.csv",
        "BEST RANDOM FOREST THRESHOLDS",
        group_columns + DISPLAY_METRICS
    )

    print("\nTOP 10 OVERALL CONFIGURATIONS")

    print(
        summary[
            group_columns + DISPLAY_METRICS
        ].head(10).to_string(index=False)
    )

    print(f"\nUnique models: {len(model_names)}")
    print(f"Threshold combinations: {len(summary)}")
    print(f"Total fold evaluations: {len(results)}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--experiment",
        required=True,
        choices=[
            "hyperparameters",
            "weights",
            "threshold"
        ]
    )

    args = parser.parse_args()

    X, y = load_training_data()

    experiments = {
        "hyperparameters": analyze_hyperparameters,
        "weights": analyze_weights,
        "threshold": analyze_thresholds
    }

    experiments[args.experiment](X, y)

    print("\nExperiment completed successfully.")


if __name__ == "__main__":
    main()