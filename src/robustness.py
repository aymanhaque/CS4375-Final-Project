
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

from src.evaluate_final_models import (
    get_final_models,
    get_scores
)

from src.run_experiments import load_training_data
from src.metrics import evaluate_model

from src.experiment_utils import (
    TABLES_DIR,
    PREDICTIONS_DIR,
    model_filename,
    summarize_results
)


SEEDS = [123, 456]


def main():

    X, y = load_training_data()

    models = get_final_models()
    results = []

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    for seed in SEEDS:

        print(f"\nCROSS-VALIDATION SEED: {seed}")

        cv = StratifiedKFold(
            n_splits=10,
            shuffle=True,
            random_state=seed
        )

        for name, model, score_type, threshold in models:

            print(f"\nEvaluating: {name}")

            model_results = []
            model_predictions = []

            for fold, (train_idx, val_idx) in enumerate(
                cv.split(X, y), start=1
            ):

                X_train = X.iloc[train_idx]
                y_train = y.iloc[train_idx]

                X_val = X.iloc[val_idx]
                y_val = y.iloc[val_idx]

                estimator = clone(model)
                estimator.fit(X_train, y_train)

                scores = get_scores(
                    estimator, X_val, score_type
                )

                predictions = (
                    scores >= threshold
                ).astype(int)

                metrics = evaluate_model(
                    y_val, predictions, scores
                )

                model_results.append({
                    "Model": name,
                    "Seed": seed,
                    "Fold": fold,
                    "Threshold": threshold,
                    **metrics
                })

                model_predictions.append(
                    pd.DataFrame({
                        "Row": val_idx,
                        "Fold": fold,
                        "Actual": y_val.to_numpy(),
                        "Predicted": predictions,
                        "Score": scores
                    })
                )

                print(
                    f"Fold {fold:02d} | "
                    f"F1: {metrics['F1']:.4f} | "
                    f"Recall: {metrics['Recall']:.4f}"
                )

            results.extend(model_results)

            predictions_df = pd.concat(
                model_predictions,
                ignore_index=True
            ).sort_values("Row").reset_index(drop=True)

            assert len(predictions_df) == len(y)
            assert predictions_df["Row"].is_unique
            assert predictions_df["Fold"].nunique() == 10

            assert np.array_equal(
                predictions_df["Row"].to_numpy(),
                np.arange(len(y))
            )

            assert np.array_equal(
                predictions_df["Actual"].to_numpy(),
                y.to_numpy()
            )

            predictions_df.to_csv(
                PREDICTIONS_DIR /
                f"{model_filename(name)}_seed_{seed}_predictions.csv",
                index=False
            )

    fold_results = pd.DataFrame(results)

    assert len(fold_results) == 100

    fold_results.to_csv(
        TABLES_DIR / "robustness_fold_results.csv",
        index=False
    )

    # Compare performance separately for each seed
    seed_summary = summarize_results(
        fold_results,
        ["Model", "Seed"]
    )

    assert len(seed_summary) == 10

    seed_summary.to_csv(
        TABLES_DIR / "robustness_seed_comparison.csv",
        index=False
    )

    # Aggregate performance across the two additional seeds
    overall_summary = summarize_results(
        fold_results,
        ["Model"]
    )

    assert len(overall_summary) == 5

    overall_summary.to_csv(
        TABLES_DIR / "robustness_overall_comparison.csv",
        index=False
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
        "Average Precision_mean"
    ]

    print("\nROBUSTNESS COMPARISON BY SEED")

    print(
        seed_summary[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nOVERALL ROBUSTNESS COMPARISON")

    print(
        overall_summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print(f"\nModels evaluated: {len(models)}")
    print(f"Additional seeds: {len(SEEDS)}")
    print(f"Total model fits: {len(fold_results)}")
    print("Robustness analysis completed successfully.")


if __name__ == "__main__":
    main()

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

from src.evaluate_final_models import (
    get_final_models,
    get_scores
)

from src.run_experiments import load_training_data
from src.metrics import evaluate_model

from src.experiment_utils import (
    TABLES_DIR,
    PREDICTIONS_DIR,
    model_filename,
    summarize_results
)


SEEDS = [123, 456]


def main():

    X, y = load_training_data()

    models = get_final_models()
    results = []

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    for seed in SEEDS:

        print(f"\nCROSS-VALIDATION SEED: {seed}")

        cv = StratifiedKFold(
            n_splits=10,
            shuffle=True,
            random_state=seed
        )

        for name, model, score_type, threshold in models:

            print(f"\nEvaluating: {name}")

            model_results = []
            model_predictions = []

            for fold, (train_idx, val_idx) in enumerate(
                cv.split(X, y), start=1
            ):

                X_train = X.iloc[train_idx]
                y_train = y.iloc[train_idx]

                X_val = X.iloc[val_idx]
                y_val = y.iloc[val_idx]

                estimator = clone(model)
                estimator.fit(X_train, y_train)

                scores = get_scores(
                    estimator, X_val, score_type
                )

                predictions = (
                    scores >= threshold
                ).astype(int)

                metrics = evaluate_model(
                    y_val, predictions, scores
                )

                model_results.append({
                    "Model": name,
                    "Seed": seed,
                    "Fold": fold,
                    "Threshold": threshold,
                    **metrics
                })

                model_predictions.append(
                    pd.DataFrame({
                        "Row": val_idx,
                        "Fold": fold,
                        "Actual": y_val.to_numpy(),
                        "Predicted": predictions,
                        "Score": scores
                    })
                )

                print(
                    f"Fold {fold:02d} | "
                    f"F1: {metrics['F1']:.4f} | "
                    f"Recall: {metrics['Recall']:.4f}"
                )

            results.extend(model_results)

            predictions_df = pd.concat(
                model_predictions,
                ignore_index=True
            ).sort_values("Row").reset_index(drop=True)

            assert len(predictions_df) == len(y)
            assert predictions_df["Row"].is_unique
            assert predictions_df["Fold"].nunique() == 10

            assert np.array_equal(
                predictions_df["Row"].to_numpy(),
                np.arange(len(y))
            )

            assert np.array_equal(
                predictions_df["Actual"].to_numpy(),
                y.to_numpy()
            )

            predictions_df.to_csv(
                PREDICTIONS_DIR /
                f"{model_filename(name)}_seed_{seed}_predictions.csv",
                index=False
            )

    fold_results = pd.DataFrame(results)

    assert len(fold_results) == 100

    fold_results.to_csv(
        TABLES_DIR / "robustness_fold_results.csv",
        index=False
    )

    # Compare performance separately for each seed
    seed_summary = summarize_results(
        fold_results,
        ["Model", "Seed"]
    )

    assert len(seed_summary) == 10

    seed_summary.to_csv(
        TABLES_DIR / "robustness_seed_comparison.csv",
        index=False
    )

    # Aggregate performance across the two additional seeds
    overall_summary = summarize_results(
        fold_results,
        ["Model"]
    )

    assert len(overall_summary) == 5

    overall_summary.to_csv(
        TABLES_DIR / "robustness_overall_comparison.csv",
        index=False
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
        "Average Precision_mean"
    ]

    print("\nROBUSTNESS COMPARISON BY SEED")

    print(
        seed_summary[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nOVERALL ROBUSTNESS COMPARISON")

    print(
        overall_summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print(f"\nModels evaluated: {len(models)}")
    print(f"Additional seeds: {len(SEEDS)}")
    print(f"Total model fits: {len(fold_results)}")
    print("Robustness analysis completed successfully.")


if __name__ == "__main__":
    main()
