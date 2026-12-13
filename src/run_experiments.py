from pathlib import Path

import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.dummy import DummyClassifier   # DummyClassifier establishes a majority-class baseline
from sklearn.base import clone      # clone makes sure each fold starts with a new model
                                    #  rather than carrying over learned info from previous folds

from models.linear_regression import (
    create_linear_regression,
    classify_scores
)
from models.naive_bayes import create_naive_bayes
from models.random_forest import create_random_forest

from src.metrics import evaluate_model


# --------------------------------------------------
# 1. Project directories
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
TABLES_DIR = RESULTS_DIR / "tables"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"

TABLES_DIR.mkdir(parents=True, exist_ok=True)
PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load training dataset
# --------------------------------------------------

def load_training_data():

    train_df = pd.read_csv(DATA_DIR / "train.csv")

    target = "Bankrupt?"

    X_train = train_df.drop(columns=[target])
    y_train = train_df[target]

    print("\nTraining Dataset")
    print("Shape:", X_train.shape)

    print("\nClass distribution:")
    print(y_train.value_counts())

    print("\nClass percentages:")
    print(y_train.value_counts(normalize=True) * 100)

    return X_train, y_train


# --------------------------------------------------
# 3. Cross-validation
# --------------------------------------------------

def run_cross_validation(
    model,
    X,
    y,
    model_name,
    threshold=0.5,
    regression=False
):

    cv = StratifiedKFold(
        n_splits=10,
        shuffle=True,
        random_state=42
    )

    fold_results = []
    prediction_results = []

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X, y), start=1
    ):

        # Create training and validation partitions
        X_tr = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_tr = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        # Create a fresh model for each fold
        fold_model = clone(model)

        # Train model
        fold_model.fit(X_tr, y_tr)

        # Generate predictions
        if regression:

            y_scores = fold_model.predict(X_val)

            y_pred = classify_scores(
                y_scores,
                threshold=threshold
            )

        else:

            y_pred = fold_model.predict(X_val)

            if hasattr(fold_model, "predict_proba"):
                y_scores = fold_model.predict_proba(X_val)[:, 1]
            else:
                y_scores = fold_model.decision_function(X_val)

        # Evaluate validation predictions
        results = evaluate_model(
            y_val,
            y_pred,
            y_scores
        )

        results["Model"] = model_name
        results["Fold"] = fold

        # Save individual validation predictions
        fold_predictions = pd.DataFrame({
            "Row": val_idx,
            "Fold": fold,
            "Actual": y_val.to_numpy(),
            "Predicted": y_pred,
            "Score": y_scores
        })

        prediction_results.append(fold_predictions)

        # Print fold diagnostics
        print(f"\n{model_name} - Fold {fold}")
        print("Training size:", len(X_tr))
        print("Validation size:", len(X_val))
        print("Actual bankrupt:", y_val.sum())
        print("Predicted bankrupt:", y_pred.sum())
        print("Minimum score:", y_scores.min())
        print("Maximum score:", y_scores.max())

        # Linear regression diagnostics

        if regression:

            if hasattr(fold_model, "named_steps"):
                estimator = fold_model.named_steps["model"]
            else:
                estimator = fold_model

            # Save numerical diagnostics
            results["Rank"] = estimator.rank_
            results["Input Features"] = X_tr.shape[1]
            results["Fitted Features"] = estimator.n_features_in_

            # Save prediction score diagnostics
            results["Minimum Score"] = y_scores.min()
            results["Maximum Score"] = y_scores.max()
            results["Predicted Bankrupt"] = y_pred.sum()
            results["Actual Bankrupt"] = y_val.sum()

            # Display numerical diagnostics
            print("Model rank:", estimator.rank_)
            print("Number of input features:", X_tr.shape[1])
            print("Number of fitted features:", estimator.n_features_in_)

        print(f"Accuracy: {results['Accuracy']:.4f}")
        print(f"Recall: {results['Recall']:.4f}")
        print(f"F1: {results['F1']:.4f}")

        fold_results.append(results)


    # Combine results from all folds
    results_df = pd.DataFrame(fold_results)

    predictions_df = pd.concat(
        prediction_results,
        ignore_index=True
    ).sort_values("Row")

    # Save results
    filename = model_name.lower().replace(" ", "_")

    results_df.to_csv(
        TABLES_DIR / f"{filename}_cv.csv",
        index=False
    )

    predictions_df.to_csv(
        PREDICTIONS_DIR / f"{filename}_predictions.csv",
        index=False
    )

    return results_df, predictions_df


# --------------------------------------------------
# 4. Summarize cross-validation results
# --------------------------------------------------

def summarize_results(results_df):

    metric_columns = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "ROC-AUC",
        "Average Precision"
    ]

    summary = results_df.groupby("Model")[
        metric_columns
    ].agg(["mean", "std"])

    # Simplify column names
    summary.columns = [
        f"{metric}_{stat}"
        for metric, stat in summary.columns
    ]

    summary = summary.reset_index()

    print("\nCross-Validation Performance Summary:")
    print(summary.T.round(4).to_string())

    summary.to_csv(
    TABLES_DIR / "cv_experiment_comparison.csv",
    index=False
    )

    return summary



# --------------------------------------------------
# 5. Run experiments
# --------------------------------------------------

if __name__ == "__main__":

    X_train, y_train = load_training_data()


    # --------------------------------------------------
    # Experiment 0: Majority-Class Baseline
    # --------------------------------------------------

    dummy_model = DummyClassifier(
        strategy="most_frequent"
    )

    dummy_results, dummy_predictions = run_cross_validation(
        model=dummy_model,
        X=X_train,
        y=y_train,
        model_name="Majority Baseline",
        regression=False
    )


    # --------------------------------------------------
    # Experiment 1: Unscaled Linear Regression
    # --------------------------------------------------

    linear_model = create_linear_regression(
        scale=False
    )

    linear_results, linear_predictions = run_cross_validation(
        model=linear_model,
        X=X_train,
        y=y_train,
        model_name="Linear Regression Baseline",
        threshold=0.5,
        regression=True
    )


    # --------------------------------------------------
    # Experiment 2: Standardized Linear Regression
    # --------------------------------------------------

    scaled_model = create_linear_regression(
        scale=True
    )

    scaled_results, scaled_predictions = run_cross_validation(
        model=scaled_model,
        X=X_train,
        y=y_train,
        model_name="Linear Regression Scaled",
        threshold=0.5,
        regression=True
    )


    # --------------------------------------------------
    # Experiment 3A: Unscaled Gaussian Naive Bayes
    # --------------------------------------------------

    nb_model = create_naive_bayes(
        scale=False
    )

    nb_results, nb_predictions = run_cross_validation(
        model=nb_model,
        X=X_train,
        y=y_train,
        model_name="Naive Bayes Baseline",
        regression=False
    )


    # --------------------------------------------------
    # Experiment 3B: Standardized Gaussian Naive Bayes
    # --------------------------------------------------

    nb_scaled_model = create_naive_bayes(
        scale=True
    )

    nb_scaled_results, nb_scaled_predictions = run_cross_validation(
        model=nb_scaled_model,
        X=X_train,
        y=y_train,
        model_name="Naive Bayes Scaled",
        regression=False
    )


    # --------------------------------------------------
    # Experiment 4: Random Forest Baseline
    # --------------------------------------------------

    rf_model = create_random_forest()

    rf_results, rf_predictions = run_cross_validation(
        model=rf_model,
        X=X_train,
        y=y_train,
        model_name="Random Forest Baseline",
        regression=False
    )



    # --------------------------------------------------
    # Combine experimental results
    # --------------------------------------------------

    all_results = pd.concat(
        [
            dummy_results,
            linear_results,
            scaled_results,
            nb_results,
            nb_scaled_results,
            rf_results
        ],
        ignore_index=True
    )

    summarize_results(all_results)


    # --------------------------------------------------
    # Confusion matrix comparison
    # --------------------------------------------------

    print("\nTotal Confusion Matrix Counts:")

    print(
        all_results.groupby("Model")[
            ["TN", "FP", "FN", "TP"]
        ].sum()
    )


    # --------------------------------------------------
    # Numerical rank comparison
    # --------------------------------------------------

    print("\nNumerical Rank Comparison:")

    regression_results = all_results.dropna(
        subset=["Rank"]
    )

    print(
        regression_results.groupby("Model")["Rank"]
        .agg(["min", "max", "mean", "std"])
        .round(4)
    )


    print("\nAll experiments completed.")
