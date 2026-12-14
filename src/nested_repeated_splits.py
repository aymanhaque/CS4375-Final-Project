"""Experiment 23: Re-tune every model inside each train/test split (nested evaluation).

For each split, settings and thresholds are chosen with 5-fold cross-validation
on that split's training data only. The split's test set is used once, at the end.
"""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split

import src.analyze_linear_regression as lin
import src.analyze_logistic_regression as log
import src.analyze_naive_bayes as nb
import src.analyze_random_forest as rf
from models.naive_bayes import create_naive_bayes
from models.linear_regression_optimized import create_optimized_linear_regression
from src.evaluate_final_models import get_scores
from src.classifier_experiments import CLASSIFIERS, build_classifier, check_thresholds
from src.repeated_splits import SPLIT_SEEDS, load_full_dataset
from src.metrics import evaluate_model
from src.experiment_utils import (
    TABLES_DIR, RANKING_COLUMNS, classify_threshold, evaluate_thresholds, summarize_results
)

INNER_FOLDS = 5


# --------------------------------------------------
# 1. Candidate settings: the same ones tried in Experiments 5-19
# --------------------------------------------------

def linear_regression_candidates():
    candidates = [
        ("Baseline", create_optimized_linear_regression(scale=False)),
        ("Scaled", lin.create_model(None, None)),
    ]
    for corr in lin.CORRELATION_THRESHOLDS:
        candidates.append((f"Corr {corr:.2f}", lin.create_model(corr, None)))
    for clip in lin.CLIPPING_CONFIGURATIONS:
        candidates.append((f"Clip {clip[0]}", lin.create_model(None, clip)))
    for corr in lin.CORRELATION_THRESHOLDS:
        for clip in lin.CLIPPING_CONFIGURATIONS[:2]:
            candidates.append((f"Corr {corr:.2f} Clip {clip[0]}",
                               lin.create_model(corr, clip)))
    return candidates


def logistic_regression_candidates():
    candidates = []
    for name, scale, corr, clip in log.PREPROCESSING_CONFIGURATIONS:
        candidates.append((name, log.create_model(scale, corr, clip)))
    for name, scale, corr, clip in log.REGULARIZATION_CONFIGURATIONS:
        for C in log.C_VALUES:
            if C != 1.0:
                candidates.append((f"{name} C {C}",
                                   log.create_model(scale, corr, clip, C)))
    for C in log.WEIGHT_C_VALUES:
        for weight_name, class_weight in log.WEIGHT_CONFIGURATIONS:
            candidates.append((f"{log.PREPROCESSING_NAME} C {C} {weight_name}",
                               log.create_model(True, 0.99, (0.01, 0.99), C, class_weight)))
    return candidates


def naive_bayes_candidates():
    candidates = [
        ("Baseline", create_naive_bayes(scale=False)),
        ("Scaled", create_naive_bayes(scale=True)),
    ]
    for name, corr, clip in nb.PREPROCESSING_CONFIGURATIONS:
        candidates.append((name, nb.create_model(corr, clip)))
    for name, corr, clip in nb.SELECTED_CONFIGURATIONS:
        for smoothing in nb.SMOOTHING_VALUES:
            if smoothing != 1e-9:
                candidates.append((f"{name} Smoothing {smoothing:g}",
                                   nb.create_model(corr, clip, smoothing)))
    return candidates


def random_forest_candidates():
    candidates = []
    for name, trees, depth, leaf in rf.CONFIGURATIONS:
        candidates.append((name, rf.create_model(trees, depth, leaf)))
    for name, trees, depth, leaf in rf.SELECTED_CONFIGURATIONS:
        for weight_name, class_weight in rf.WEIGHT_CONFIGURATIONS:
            candidates.append((f"{name} {weight_name}",
                               rf.create_model(trees, depth, leaf, class_weight)))
    return candidates


# (model family, candidate list, score type, thresholds searched)
MODEL_FAMILIES = [
    ("Linear Regression", linear_regression_candidates(), "Regression", lin.THRESHOLDS),
    ("Logistic Regression", logistic_regression_candidates(), "Probability", log.THRESHOLDS),
    ("Gaussian Naive Bayes", naive_bayes_candidates(), "Log Odds", nb.LOG_ODDS_THRESHOLDS),
    ("Random Forest", random_forest_candidates(), "Probability", rf.PROBABILITY_THRESHOLDS),
]


def read_nested_families(path):
    config = json.loads(path.read_text())
    if not isinstance(config, dict) or set(config) != set(CLASSIFIERS):
        raise ValueError("Nested settings must specify mlp, svm, and xgb.")
    families = []
    for family, (name, _, score_type, default) in CLASSIFIERS.items():
        choice = config[family]
        if not isinstance(choice, dict) or set(choice) != {"candidates", "thresholds"}:
            raise ValueError(f"{family} requires candidates and thresholds.")
        check_thresholds(choice["thresholds"], score_type)
        if not isinstance(choice["candidates"], dict) or not choice["candidates"]:
            raise ValueError(f"{family} requires named candidate settings.")
        candidates = [(label, build_classifier(family, settings))
                      for label, settings in choice["candidates"].items()]
        thresholds = sorted({default, *choice["thresholds"]})
        families.append((name, candidates, score_type, thresholds))
    return families


# --------------------------------------------------
# 2. Inner cross-validation on one split's training data
# --------------------------------------------------

def out_of_fold_scores(model, X, y, score_type):
    """Score every training company with a model that never saw it."""
    cv = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=42)
    parts = []

    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y), start=1):
        fitted = clone(model).fit(X.iloc[train_idx], y.iloc[train_idx])
        parts.append(pd.DataFrame({
            "Fold": fold,
            "Actual": y.iloc[val_idx].to_numpy(),
            "Score": get_scores(fitted, X.iloc[val_idx], score_type),
        }))

    return pd.concat(parts, ignore_index=True)


def choose_settings(candidates, score_type, thresholds, X, y):
    """Return the candidate and threshold with the best inner-CV F1."""
    summaries = []

    for label, model in candidates:
        scores = out_of_fold_scores(model, X, y, score_type)
        folds = evaluate_thresholds(scores, label, thresholds, score_type)
        summaries.append(summarize_results(folds, ["Model", "Threshold"]))

    summary = pd.concat(summaries, ignore_index=True)
    best = summary.sort_values(RANKING_COLUMNS, ascending=False).iloc[0]

    chosen_model = dict(candidates)[best["Model"]]
    return best["Model"], best["Threshold"], best["F1_mean"], chosen_model


# --------------------------------------------------
# 3. Outer loop: one train/test split at a time
# --------------------------------------------------

def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--nested-config", type=Path, help="Approved candidate settings and cutoffs")
    args = parser.parse_args()
    families = MODEL_FAMILIES
    prefix = ""
    if args.nested_config:
        families = [*families, *read_nested_families(args.nested_config)]
        prefix = "combined_"
    X, y = load_full_dataset()
    results = []

    for seed in SPLIT_SEEDS:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.30, stratify=y, random_state=seed
        )
        X_train = X_train.reset_index(drop=True)
        y_train = y_train.reset_index(drop=True)

        print(f"\nSPLIT SEED {seed}")

        # The majority baseline has nothing to tune
        baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
        scores = baseline.predict_proba(X_test)[:, 1]
        metrics = evaluate_model(y_test, (scores >= 0.5).astype(int), scores)
        results.append({"Model": "Majority Baseline", "Split Seed": seed,
                        "Chosen Settings": "None", "Chosen Threshold": 0.5,
                        "Inner CV F1": np.nan, **metrics})

        for family, candidates, score_type, thresholds in families:
            label, threshold, inner_f1, model = choose_settings(
                candidates, score_type, thresholds, X_train, y_train
            )

            # Train once on the whole training split, test once
            fitted = clone(model).fit(X_train, y_train)
            scores = get_scores(fitted, X_test, score_type)
            metrics = evaluate_model(y_test, classify_threshold(scores, threshold, score_type), scores)

            results.append({"Model": family, "Split Seed": seed,
                            "Chosen Settings": label, "Chosen Threshold": threshold,
                            "Inner CV F1": inner_f1, **metrics})

            print(f"  {family:22s} chose: {label} @ {threshold:g}  "
                  f"inner F1: {inner_f1:.4f}  test F1: {metrics['F1']:.4f}")

    results = pd.DataFrame(results)
    assert len(results) == (len(families) + 1) * len(SPLIT_SEEDS)
    results.to_csv(TABLES_DIR / f"{prefix}nested_split_results.csv", index=False)

    summary = summarize_results(results, ["Model"])
    summary.to_csv(TABLES_DIR / f"{prefix}nested_split_summary.csv", index=False)

    columns = ["Model", "F1_mean", "F1_std", "Recall_mean", "Precision_mean",
               "ROC-AUC_mean", "Average Precision_mean", "Average Precision_std"]
    print(f"\nNESTED TEST PERFORMANCE OVER {len(SPLIT_SEEDS)} SPLITS")
    print(summary[columns].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # How often each setting was chosen: a measure of tuning stability
    choices = (results[results["Model"] != "Majority Baseline"]
               .groupby(["Model", "Chosen Settings"]).size()
               .rename("Times Chosen").reset_index()
               .sort_values(["Model", "Times Chosen"], ascending=[True, False]))
    choices.to_csv(TABLES_DIR / f"{prefix}nested_split_choices.csv", index=False)
    print("\nSETTINGS CHOSEN ACROSS SPLITS")
    print(choices.to_string(index=False))

    # Optimism: how much higher inner CV F1 is than the honest test F1
    tuned = results[results["Model"] != "Majority Baseline"]
    gap = (tuned["Inner CV F1"] - tuned["F1"]).groupby(tuned["Model"]).mean()
    print("\nAVERAGE OPTIMISM (inner CV F1 minus test F1)")
    print(gap.round(4).to_string())

    print("\nNested split experiment completed successfully.")


if __name__ == "__main__":
    main()
