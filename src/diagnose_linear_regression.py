
"""Investigate extreme prediction scores in scaled Linear Regression."""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold

from models.linear_regression import create_linear_regression


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
TABLES_DIR = ROOT_DIR / "results" / "tables"

SELECTED_FOLDS = [1, 6]


def diagnose_fold(X, y, train_idx, val_idx, fold):
    """Investigate the observation with the lowest prediction score."""
    X_tr = X.iloc[train_idx]
    X_val = X.iloc[val_idx]

    y_tr = y.iloc[train_idx]
    y_val = y.iloc[val_idx]

    model = create_linear_regression(scale=True)
    model.fit(X_tr, y_tr)

    scores = model.predict(X_val)

    extreme_idx = np.argmin(scores)
    extreme_row = X_val.iloc[[extreme_idx]]

    scaler = model.named_steps["scaler"]
    estimator = model.named_steps["model"]

    scaled_values = scaler.transform(extreme_row)[0]
    coefficients = estimator.coef_
    contributions = scaled_values * coefficients

    diagnostics = pd.DataFrame({
        "Feature": X.columns,
        "Original Value": extreme_row.iloc[0].to_numpy(),
        "Training Minimum": X_tr.min().to_numpy(),
        "Training Maximum": X_tr.max().to_numpy(),
        "Training Mean": scaler.mean_,
        "Training Std": np.sqrt(scaler.var_),
        "Scaling Factor": scaler.scale_,
        "Standardized Value": scaled_values,
        "Coefficient": coefficients,
        "Contribution": contributions,
    })

    diagnostics["Absolute Contribution"] = (
        diagnostics["Contribution"].abs()
    )

    diagnostics["Fold"] = fold
    diagnostics["Row"] = val_idx[extreme_idx]
    diagnostics["Actual Class"] = y_val.iloc[extreme_idx]
    diagnostics["Prediction Score"] = scores[extreme_idx]

    diagnostics = diagnostics.sort_values(
        "Absolute Contribution",
        ascending=False,
    )

    print(f"\nFOLD {fold}: EXTREME PREDICTION ANALYSIS")
    print("Dataset row:", val_idx[extreme_idx])
    print("Actual class:", y_val.iloc[extreme_idx])
    print("Prediction score:", scores[extreme_idx])
    print("Model rank:", estimator.rank_)
    print("Intercept:", estimator.intercept_)

    print(
        "Reconstructed prediction:",
        estimator.intercept_ + contributions.sum(),
    )

    print("\nTop 10 contributing features:")
    print(diagnostics.head(10).to_string(index=False))

    print("\nSmallest singular values:")
    print(estimator.singular_[-10:])

    return diagnostics


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    X = train_df.drop(columns=["Bankrupt?"])
    y = train_df["Bankrupt?"]

    cv = StratifiedKFold(
        n_splits=10,
        shuffle=True,
        random_state=42,
    )

    diagnostic_results = []

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X, y), start=1
    ):
        if fold not in SELECTED_FOLDS:
            continue

        diagnostics = diagnose_fold(
            X, y, train_idx, val_idx, fold
        )

        diagnostic_results.append(diagnostics)

    all_diagnostics = pd.concat(
        diagnostic_results, ignore_index=True
    )

    all_diagnostics.to_csv(
        TABLES_DIR / "linear_regression_extreme_scores.csv",
        index=False,
    )

    print("\nDiagnostic analysis completed.")


if __name__ == "__main__":
    main()
