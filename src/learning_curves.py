"""Experiment 25: Learning curves (underfitting vs overfitting).

Each final model, with its chosen settings and threshold, is trained on a growing
share of each cross-validation training fold. F1 is measured on the data it was
trained on (training F1) and on the held-out fold (validation F1).
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score, average_precision_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.evaluate_final_models import get_final_models, get_scores
from src.run_experiments import load_training_data
from src.experiment_utils import TABLES_DIR

FRACTIONS = [0.1, 0.25, 0.5, 0.75, 1.0]
N_SPLITS = 10


def main():
    X, y = load_training_data()
    models = [m for m in get_final_models() if m[0] != "Majority Baseline"]
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)

    rows = []
    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y), start=1):
        X_fold, y_fold = X.iloc[train_idx], y.iloc[train_idx]
        X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

        for fraction in FRACTIONS:
            if fraction < 1.0:
                # Stratified subsample keeps the 3.2% bankruptcy rate
                X_sub, _, y_sub, _ = train_test_split(
                    X_fold, y_fold, train_size=fraction,
                    stratify=y_fold, random_state=fold,
                )
            else:
                X_sub, y_sub = X_fold, y_fold

            for name, model, score_type, threshold in models:
                fitted = clone(model).fit(X_sub, y_sub)

                train_scores = get_scores(fitted, X_sub, score_type)
                val_scores = get_scores(fitted, X_val, score_type)

                rows.append({
                    "Model": name,
                    "Fraction": fraction,
                    "Training Companies": len(y_sub),
                    "Fold": fold,
                    "Train F1": f1_score(y_sub, train_scores >= threshold),
                    "Validation F1": f1_score(y_val, val_scores >= threshold),
                    "Train AP": average_precision_score(y_sub, train_scores),
                    "Validation AP": average_precision_score(y_val, val_scores),
                })

        print(f"Fold {fold} done")

    results = pd.DataFrame(rows)
    assert len(results) == N_SPLITS * len(FRACTIONS) * len(models)
    results.to_csv(TABLES_DIR / "learning_curve_results.csv", index=False)

    summary = (results.groupby(["Model", "Fraction"])
               [["Training Companies", "Train F1", "Validation F1",
                 "Train AP", "Validation AP"]]
               .agg(["mean", "std"]))
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(TABLES_DIR / "learning_curve_summary.csv", index=False)

    print("\nLEARNING CURVES (mean over 10 folds)")
    print(summary[["Model", "Fraction", "Training Companies_mean", "Train F1_mean",
                   "Validation F1_mean", "Validation F1_std"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    full = summary[summary["Fraction"] == 1.0].set_index("Model")
    print("\nGAP AT FULL TRAINING SIZE (train F1 minus validation F1)")
    print((full["Train F1_mean"] - full["Validation F1_mean"]).round(3).to_string())
    print("\nLearning curve experiment completed successfully.")


if __name__ == "__main__":
    main()
