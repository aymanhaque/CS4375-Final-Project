import json
from pathlib import Path
import numpy as np
import pandas as pd

from src.metrics import evaluate_model


ROOT_DIR = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT_DIR / "results" / "tables"
PREDICTIONS_DIR = ROOT_DIR / "results" / "predictions"
SETTINGS_DIR = ROOT_DIR / "results" / "settings"

METRICS = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "ROC-AUC",
    "Average Precision"
]

CONFUSION_COLUMNS = ["TN", "FP", "FN", "TP"]

RANKING_COLUMNS = [
    "F1_mean",
    "Average Precision_mean",
    "Precision_mean"
]


def model_filename(model_name):
    return model_name.lower().replace(" ", "_")

def model_settings(model):
    """Return every setting of the model as plain text, so it can be saved and compared."""
    params = model.get_params(deep=True)
    return json.loads(json.dumps(params, default=str, sort_keys=True), parse_constant=str)


def load_saved_results(model_name):

    filename = model_filename(model_name)

    fold_results = pd.read_csv(
        TABLES_DIR / f"{filename}_cv.csv"
    )

    predictions = pd.read_csv(
        PREDICTIONS_DIR / f"{filename}_predictions.csv"
    )

    assert len(fold_results) == 10
    assert fold_results["Fold"].nunique() == 10

    return fold_results, predictions


def verify_predictions(predictions, y, probability=False):

    assert len(predictions) == len(y)
    assert predictions["Row"].is_unique
    assert predictions["Fold"].nunique() == 10
    assert set(predictions["Row"]) == set(range(len(y)))
    assert np.isfinite(predictions["Score"]).all()

    assert np.array_equal(
        predictions.sort_values("Row")["Actual"].to_numpy(),
        y.to_numpy()
    )

    if probability:
        assert predictions["Score"].between(0, 1).all()


def classify_threshold(scores, threshold, score_type):
    """Use the LinearSVC tie rule for decision scores."""
    if score_type == "Decision Score":
        return (scores > threshold).astype(int)
    return (scores >= threshold).astype(int)


def summarize_results(results, group_columns):
    """Summarize fold metrics and confusion matrix counts."""
    summary = results.groupby(group_columns)[METRICS].agg(
        ["mean", "std"]
    )

    summary.columns = [
        f"{metric}_{stat}"
        for metric, stat in summary.columns
    ]

    summary = summary.reset_index()

    confusion = results.groupby(group_columns)[CONFUSION_COLUMNS].sum()
    confusion = confusion.reset_index()

    summary = summary.merge(confusion, on=group_columns)
    summary = summary.sort_values(RANKING_COLUMNS, ascending=False)

    return summary.reset_index(drop=True)

def evaluate_thresholds(
    predictions,
    model_name,
    thresholds,
    score_type="Probability"
):

    results = []

    for fold, data in predictions.groupby("Fold"):

        actual = data["Actual"].to_numpy()
        scores = data["Score"].to_numpy()

        default_threshold = (
            0 if score_type in {"Log Odds", "Decision Score"} else 0.5
        )

        ranking = evaluate_model(
            actual,
            classify_threshold(scores, default_threshold, score_type),
            scores
        )

        for threshold in thresholds:

            predicted = classify_threshold(scores, threshold, score_type)

            tp = int(((actual == 1) & (predicted == 1)).sum())
            fp = int(((actual == 0) & (predicted == 1)).sum())
            fn = int(((actual == 1) & (predicted == 0)).sum())
            tn = int(((actual == 0) & (predicted == 0)).sum())

            precision = tp / (tp + fp) if tp + fp else 0
            recall = tp / (tp + fn) if tp + fn else 0

            f1 = (
                2 * precision * recall / (precision + recall)
                if precision + recall else 0
            )

            results.append({
                "Model": model_name,
                "Score Type": score_type,
                "Threshold": threshold,
                "Fold": fold,
                "Accuracy": (tp + tn) / len(actual),
                "Precision": precision,
                "Recall": recall,
                "F1": f1,
                "ROC-AUC": ranking["ROC-AUC"],
                "Average Precision": ranking["Average Precision"],
                "TN": tn,
                "FP": fp,
                "FN": fn,
                "TP": tp
            })

    return pd.DataFrame(results)


def score_diagnostics(predictions, model_name):

    scores = predictions["Score"]
    actual = predictions["Actual"]

    return {
        "Model": model_name,
        "Exact Zero": int((scores == 0).sum()),
        "Exact One": int((scores == 1).sum()),
        "Near Zero": int((scores <= 1e-6).sum()),
        "Near One": int((scores >= 1 - 1e-6).sum()),
        "False Positives at One": int(
            ((scores == 1) & (actual == 0)).sum()
        ),
        "Unique Scores": scores.nunique()
    }


def save_comparison(summary, filename, title, columns=None):

    summary.to_csv(TABLES_DIR / filename, index=False)

    print(f"\n{title}")

    display = summary if columns is None else summary[columns]

    print(
        display.to_string(
            index=False,
            float_format=lambda x: f"{x:.6g}"
        )
    )

    print("\nBEST OVERALL CONFIGURATION")
    print(summary.iloc[0].to_string())


def get_results(name, model, X, y, reuse=True,
                regression=False, *, trainer=None, cache_context=None,
                score_type=None):

    from src.run_experiments import run_cross_validation

    filename = model_filename(name)

    cv_path = TABLES_DIR / f"{filename}_cv.csv"
    prediction_path = (
        PREDICTIONS_DIR / f"{filename}_predictions.csv"
    )

    settings_path = SETTINGS_DIR / f"{filename}.json"
    current_settings = model_settings(model)
    if cache_context is not None:
        current_settings = {"estimator": current_settings, **cache_context}

    saved_settings = None
    if settings_path.exists():
        saved_settings = json.loads(settings_path.read_text())

    files_exist = cv_path.exists() and prediction_path.exists()

    if reuse and files_exist and saved_settings == current_settings:

        print(f"\nReusing: {name}")
        folds, predictions = load_saved_results(name)

    else:

        if files_exist:
            print(f"\nSettings changed or not recorded, rerunning: {name}")
        else:
            print(f"\nRunning: {name}")

        folds, predictions = run_cross_validation(
            model=model,
            X=X,
            y=y,
            model_name=name,
            regression=regression,
            trainer=trainer,
        )

        SETTINGS_DIR.mkdir(parents=True, exist_ok=True)
        settings_path.write_text(
            json.dumps(current_settings, indent=2, sort_keys=True)
        )
        
    verify_predictions(
        predictions, y,
        probability=(
            not regression and hasattr(model, "predict_proba")
            if score_type is None else score_type == "Probability"
        ),
    )

    assert len(folds) == 10
    assert folds["Fold"].nunique() == 10

    return folds, predictions
