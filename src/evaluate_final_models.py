"""Experiment 21: Evaluate selected models on held-out test data."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.linear_regression_optimized import (
    create_optimized_linear_regression
)
from models.logistic_regression import create_logistic_regression
from models.naive_bayes_optimized import create_optimized_naive_bayes
from models.random_forest import create_random_forest

from src.metrics import evaluate_model
from src.classifier_experiments import CLASSIFIERS, build_classifier, check_thresholds
from src.experiment_utils import (
    TABLES_DIR,
    PREDICTIONS_DIR,
    SETTINGS_DIR,
    classify_threshold,
    model_filename
)


def get_scores(model, X, score_type):
    """Return continuous scores for the specified model type."""
    if score_type == "Regression":
        scores = model.predict(X)

    else:
        assert np.array_equal(model.classes_, [0, 1])

        if score_type == "Log Odds":
            log_probs = model.predict_log_proba(X)
            scores = log_probs[:, 1] - log_probs[:, 0]

        elif score_type == "Probability":
            scores = model.predict_proba(X)[:, 1]

        elif score_type == "Decision Score":
            scores = model.decision_function(X)

        else:
            raise ValueError(f"Unknown score type: {score_type}")

    scores = np.asarray(scores)

    assert scores.shape == (len(X),)
    assert np.isfinite(scores).all()

    if score_type == "Probability":
        assert ((scores >= 0) & (scores <= 1)).all()

    return scores


def read_final_config(path):
    config = json.loads(path.read_text())
    if not isinstance(config, dict) or set(config) != set(CLASSIFIERS):
        raise ValueError("The approved configuration must specify mlp, svm, and xgb.")
    for family, choice in config.items():
        if not isinstance(choice, dict) or set(choice) != {"settings", "threshold"}:
            raise ValueError(f"{family} requires settings and threshold.")
        if not isinstance(choice["settings"], dict):
            raise ValueError(f"{family} settings must be an object.")
        check_thresholds([choice["threshold"]], CLASSIFIERS[family][2])
    return config


def final_config_parser(description):
    parser = ArgumentParser(description=description)
    parser.add_argument("--final-config", type=Path,
                        help="User-approved JSON settings and thresholds for mlp, svm, and xgb")
    return parser


def get_final_models(config=None):
 # Final configurations selected through cross-validation
    """Return configurations selected through cross-validation."""

    models = [
        (
            "Majority Baseline",
            DummyClassifier(strategy="most_frequent"),
            "Probability",
            0.5
        ),
        (
            "Linear Regression",
            create_optimized_linear_regression(
                scale=True,
                correlation_threshold=0.99,
                clipping=(0.01, 0.99)
            ),
            "Regression",
            0.22
        ),
        (
            "Logistic Regression",
            create_logistic_regression(
                scale=True,
                correlation_threshold=0.95,
                clipping=(0.01, 0.99),
                C=1.0,
                class_weight=None,
                max_iter=5000,
                random_state=42
            ),
            "Probability",
            0.21
        ),
        (
            "Gaussian Naive Bayes",
            create_optimized_naive_bayes(
                scale=True,
                correlation_threshold=0.95,
                clipping=(0.01, 0.99),
                var_smoothing=0.1,
                priors=None
            ),
            "Log Odds",
            17.0
        ),
        (
            "Random Forest",
            create_random_forest(
                n_estimators=100,
                max_depth=10,
                min_samples_split=2,
                min_samples_leaf=5,
                max_features="sqrt",
                class_weight={0: 1, 1: 10},
                random_state=42
            ),
            "Probability",
            0.5
        )
    ]

    if config is not None:
        for family, (name, _, score_type, _) in CLASSIFIERS.items():
            choice = config[family]
            models.append((name, build_classifier(family, choice["settings"]),
                           score_type, choice["threshold"]))
    return models


def main():
    """Train selected models and evaluate held-out test performance."""
    args = final_config_parser(__doc__).parse_args()
    config = read_final_config(args.final_config) if args.final_config else None
    models = get_final_models(config)
    prefix = "combined_" if config is not None else ""
    manifest = SETTINGS_DIR / "combined_final_test.json"
    if config is not None:
        # A partial rerun must never look like a completed held-out evaluation.
        manifest.unlink(missing_ok=True)

    # Load the shared training and testing datasets
    data_dir = PROJECT_ROOT / "data"

    X_train = pd.read_csv(data_dir / "train.csv")
    y_train = X_train.pop("Bankrupt?")

    X_test = pd.read_csv(data_dir / "test.csv")
    y_test = X_test.pop("Bankrupt?")

    assert X_train.shape == (4773, 94)
    assert X_test.shape == (2046, 94)
    assert X_train.columns.equals(X_test.columns)

    assert y_train.value_counts().to_dict() == {
        0: 4619, 1: 154
    }

    assert y_test.value_counts().to_dict() == {
        0: 1980, 1: 66
    }

    print("Training Dataset:", X_train.shape)
    print(y_train.value_counts().sort_index())

    print("\nTesting Dataset:", X_test.shape)
    print(y_test.value_counts().sort_index())

   
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    for name, model, score_type, threshold in models:
        print(f"\nEvaluating: {name}")
        print(f"Score Type: {score_type}")
        print(f"Threshold: {threshold}")

        # Train using the complete training dataset
        model.fit(X_train, y_train)

        # Generate training and testing predictions
        train_scores = get_scores(model, X_train, score_type)
        test_scores = get_scores(model, X_test, score_type)

        train_pred = classify_threshold(train_scores, threshold, score_type)
        test_pred = classify_threshold(test_scores, threshold, score_type)

        # Calculate evaluation metrics
        metrics = evaluate_model(
            y_test, test_pred, test_scores
        )
        assert metrics["TP"] + metrics["FN"] == 66
        assert metrics["TN"] + metrics["FP"] == 1980

        results.append({
            "Model": name,
            "Score Type": score_type,
            "Threshold": threshold,
            "Train Error": 1 - accuracy_score(
                y_train, train_pred
            ),
            "Test Error": 1 - metrics["Accuracy"],
            **metrics
        })

        # Save individual predictions for statistical analysis
        predictions = pd.DataFrame({
            "Row": np.arange(len(y_test)),
            "Actual": y_test.to_numpy(),
            "Predicted": test_pred,
            "Score": test_scores
        })

        assert len(predictions) == 2046
        assert predictions["Row"].is_unique

        predictions.to_csv(
            PREDICTIONS_DIR /
            f"{prefix}{model_filename(name)}_test_predictions.csv",
            index=False
        )

        print(f"F1: {metrics['F1']:.6f}")
        print(f"Bankruptcies detected: {metrics['TP']}/66")
        print(f"False alarms: {metrics['FP']}")

    # Save and display final comparison
    summary = pd.DataFrame(results).sort_values(
        ["F1", "Average Precision", "Precision"],
        ascending=False
    ).reset_index(drop=True)

    summary.to_csv(
        TABLES_DIR / ("combined_final_test_comparison.csv" if prefix else "nicole_final_test_comparison.csv"),
        index=False
    )
    if config is not None:
        SETTINGS_DIR.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")

    print("\nFINAL HELD-OUT TEST COMPARISON")

    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print(f"\nModels evaluated: {len(summary)}")
    print(f"Test observations per model: {len(y_test)}")
    print("\nFinal test evaluation completed successfully.")


if __name__ == "__main__":
    main()
