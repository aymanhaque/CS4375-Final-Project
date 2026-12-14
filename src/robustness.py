
"""Evaluate model robustness using additional cross-validation seeds."""

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

from src.evaluate_final_models import final_config_parser, get_final_models, get_scores, read_final_config
from src.run_experiments import load_training_data
from src.metrics import evaluate_model
from src.experiment_utils import (
    TABLES_DIR,
    PREDICTIONS_DIR,
    classify_threshold,
    model_filename,
    summarize_results,
    verify_predictions,
)


SEEDS = [123, 456]
N_SPLITS = 10


def run_one_setting(name, model, score_type, threshold, X, y, seed, prefix=""):
    """Evaluate one model using the specified cross-validation seed."""
    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=seed,
    )

    results = []
    predictions = []

    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y), start=1):
        X_train = X.iloc[train_idx]
        y_train = y.iloc[train_idx]

        X_val = X.iloc[val_idx]
        y_val = y.iloc[val_idx]

        estimator = clone(model)
        estimator.fit(X_train, y_train)

        scores = get_scores(estimator, X_val, score_type)
        y_pred = classify_threshold(scores, threshold, score_type)

        metrics = evaluate_model(y_val, y_pred, scores)

        results.append({
            "Model": name,
            "Seed": seed,
            "Fold": fold,
            "Threshold": threshold,
            **metrics,
        })

        predictions.append(pd.DataFrame({
            "Row": val_idx,
            "Fold": fold,
            "Actual": y_val.to_numpy(),
            "Predicted": y_pred,
            "Score": scores,
        }))

        print(
            f"Fold {fold:02d} | "
            f"F1: {metrics['F1']:.4f} | "
            f"Recall: {metrics['Recall']:.4f}"
        )

    predictions_df = pd.concat(predictions, ignore_index=True)
    predictions_df = predictions_df.sort_values("Row").reset_index(drop=True)

    verify_predictions(
        predictions_df, y,
        probability=(score_type == "Probability"),
    )

    filename = f"{prefix}{model_filename(name)}_seed_{seed}_predictions.csv"
    predictions_df.to_csv(PREDICTIONS_DIR / filename, index=False)

    return results


def summarize_robustness(fold_results, prefix=""):
    """Save and display robustness results by seed and overall."""
    fold_results.to_csv(
        TABLES_DIR / f"{prefix}robustness_fold_results.csv",
        index=False,
    )

    seed_summary = summarize_results(fold_results, ["Model", "Seed"])
    overall_summary = summarize_results(fold_results, ["Model"])

    assert len(seed_summary) == fold_results["Model"].nunique() * len(SEEDS)
    assert len(overall_summary) == fold_results["Model"].nunique()

    seed_summary.to_csv(
        TABLES_DIR / f"{prefix}robustness_seed_comparison.csv",
        index=False,
    )

    overall_summary.to_csv(
        TABLES_DIR / f"{prefix}robustness_overall_comparison.csv",
        index=False,
    )

    display_columns = [
        "Model",
        "Seed",
        "Accuracy_mean",
        "Precision_mean",
        "Recall_mean",
        "F1_mean",
        "F1_std",
        "ROC-AUC_mean",
        "Average Precision_mean",
    ]

    print("\nROBUSTNESS COMPARISON BY SEED")
    print(seed_summary[display_columns].to_string(
        index=False, float_format=lambda x: f"{x:.6f}"
    ))

    print("\nOVERALL ROBUSTNESS COMPARISON")
    print(overall_summary.to_string(
        index=False, float_format=lambda x: f"{x:.6f}"
    ))


def main():
    args = final_config_parser(__doc__).parse_args()
    config = read_final_config(args.final_config) if args.final_config else None
    prefix = "combined_" if config is not None else ""
    models = get_final_models(config)
    X, y = load_training_data()
    results = []

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    for seed in SEEDS:
        print(f"\nCROSS-VALIDATION SEED: {seed}")

        for name, model, score_type, threshold in models:
            print(f"\nEvaluating: {name}")

            model_results = run_one_setting(
                name, model, score_type, threshold, X, y, seed, prefix
            )

            results.extend(model_results)

    fold_results = pd.DataFrame(results)

    assert len(fold_results) == len(models) * len(SEEDS) * N_SPLITS

    summarize_robustness(fold_results, prefix)

    print(f"\nModels evaluated: {len(models)}")
    print(f"Additional seeds: {len(SEEDS)}")
    print(f"Total model fits: {len(fold_results)}")
    print("Robustness analysis completed successfully.")


if __name__ == "__main__":
    main()
