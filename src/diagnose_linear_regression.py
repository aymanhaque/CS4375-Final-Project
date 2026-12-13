
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold

from models.linear_regression import create_linear_regression


# --------------------------------------------------
# 1. Project directories
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
TABLES_DIR = ROOT_DIR / "results" / "tables"

TABLES_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load training data
# --------------------------------------------------

train_df = pd.read_csv(DATA_DIR / "train.csv")

X = train_df.drop(columns=["Bankrupt?"])
y = train_df["Bankrupt?"]


# --------------------------------------------------
# 3. Recreate original cross-validation folds
# --------------------------------------------------

cv = StratifiedKFold(
    n_splits=10,
    shuffle=True,
    random_state=42
)

diagnostic_results = []


# --------------------------------------------------
# 4. Investigate extreme prediction scores
# --------------------------------------------------

for fold, (train_idx, val_idx) in enumerate(
    cv.split(X, y), start=1
):

    # Only investigate the problematic folds
    if fold not in [1, 6]:
        continue

    X_tr = X.iloc[train_idx]
    X_val = X.iloc[val_idx]

    y_tr = y.iloc[train_idx]
    y_val = y.iloc[val_idx]

    # Recreate standardized Linear Regression
    model = create_linear_regression(scale=True)

    model.fit(X_tr, y_tr)

    scores = model.predict(X_val)

    # Find the observation with the lowest score
    extreme_idx = np.argmin(scores)

    extreme_row = X_val.iloc[[extreme_idx]]

    scaler = model.named_steps["scaler"]
    estimator = model.named_steps["model"]

    # Standardized feature values
    scaled_values = scaler.transform(extreme_row)[0]

    # Regression coefficients
    coefficients = estimator.coef_

    # Individual feature contributions
    contributions = scaled_values * coefficients

    # Combine diagnostic information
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
        "Contribution": contributions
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
        ascending=False
    )

    diagnostic_results.append(diagnostics)

    print(f"\n{'=' * 60}")
    print(f"FOLD {fold}: EXTREME PREDICTION ANALYSIS")
    print(f"{'=' * 60}")

    print("Dataset row:", val_idx[extreme_idx])
    print("Actual class:", y_val.iloc[extreme_idx])
    print("Prediction score:", scores[extreme_idx])
    print("Model rank:", estimator.rank_)
    print("Intercept:", estimator.intercept_)

    print(
        "Reconstructed prediction:",
        estimator.intercept_ + contributions.sum()
    )

    print("\nTop 10 contributing features:")

    print(
        diagnostics.head(10).to_string(index=False)
    )

    print("\nSmallest singular values:")
    print(estimator.singular_[-10:])


# --------------------------------------------------
# 5. Save diagnostic results
# --------------------------------------------------

all_diagnostics = pd.concat(
    diagnostic_results,
    ignore_index=True
)

all_diagnostics.to_csv(
    TABLES_DIR / "linear_regression_extreme_scores.csv",
    index=False
)

print("\nDiagnostic analysis completed.")
