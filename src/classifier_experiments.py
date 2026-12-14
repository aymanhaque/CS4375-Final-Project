"""User-configured cross-validation experiments for MLP, Linear SVM and XGBoost."""

from argparse import ArgumentParser
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from models.mlp import create_mlp
from models.svm import create_linear_svm
from models.xgb import create_xgb_classifier
from src.experiment_utils import (
    SETTINGS_DIR, TABLES_DIR, evaluate_thresholds, get_results,
    load_saved_results, model_filename, model_settings, summarize_results, verify_predictions,
)
from src.run_experiments import CV_SETTINGS, DATA_DIR, load_training_data

CLASSIFIERS = {
    "mlp": ("MLP", create_mlp, "Probability", 0.5),
    "svm": ("Linear SVM", create_linear_svm, "Decision Score", 0.0),
    "xgb": ("XGBoost", create_xgb_classifier, "Probability", 0.5),
}
CATEGORY_OPTIONS = {
    "preprocessing": {"scale", "correlation_threshold", "clipping"},
    "hyperparameters": {
        "mlp": {"hidden_layer_sizes", "activation", "alpha", "learning_rate_init"},
        "svm": {"C", "penalty", "loss"},
        "xgb": {"n_estimators", "max_depth", "learning_rate", "subsample",
                "colsample_bytree", "reg_alpha", "reg_lambda"},
    },
    "weights": {"mlp": {"balanced"}, "svm": {"class_weight"}, "xgb": {"scale_pos_weight"}},
}


def build_classifier(family, settings):
    settings = dict(settings)
    if isinstance(settings.get("class_weight"), dict):
        settings["class_weight"] = {int(label): weight for label, weight in settings["class_weight"].items()}
    return CLASSIFIERS[family][1](**settings)


def read_configurations(path):
    configurations = json.loads(path.read_text())
    if not isinstance(configurations, dict) or not configurations:
        raise ValueError("Provide a nonempty JSON object mapping names to model settings.")
    for label, settings in configurations.items():
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", label) or not isinstance(settings, dict):
            raise ValueError("Each configuration needs a filename-safe name and an object of settings.")
    if len({label.lower() for label in configurations}) != len(configurations):
        raise ValueError("Configuration names must differ after lowercasing.")
    return configurations


def check_thresholds(values, score_type):
    if not isinstance(values, (list, tuple)) or not values or any(
        not isinstance(value, (int, float)) or isinstance(value, bool) or not isfinite(value)
        or (score_type == "Probability" and not 0 <= value <= 1)
        for value in values
    ):
        raise ValueError(f"Provide finite {score_type} thresholds (probabilities must be in [0, 1]).")


def verify_cv_scores(predictions, X, y, score_type):
    verify_predictions(predictions, y, probability=(score_type == "Probability"))
    ordered = predictions.set_index("Row")
    cv = StratifiedKFold(**CV_SETTINGS)
    for fold, (_, rows) in enumerate(cv.split(X, y), start=1):
        if not ordered.loc[rows, "Fold"].eq(fold).all():
            raise ValueError(f"Saved predictions do not match cross-validation fold {fold}.")


def training_data_hash():
    return sha256((DATA_DIR / "train.csv").read_bytes()).hexdigest()


def estimator_class(model):
    estimator = model.steps[-1][1] if hasattr(model, "steps") else model
    return type(estimator).__name__


def run_configurations(family, category, configurations, X, y, base_settings):
    name, _, score_type, _ = CLASSIFIERS[family]
    keys = CATEGORY_OPTIONS[category]
    allowed = keys if isinstance(keys, set) else keys[family]
    for label, settings in configurations.items():
        unexpected = settings.keys() - allowed
        if unexpected:
            raise ValueError(f"{label}: unsupported {category} settings {sorted(unexpected)}.")
    candidates = {
        label: {**base_settings, **settings} for label, settings in configurations.items()
    }
    if base_settings:
        if "reference" in {label.lower() for label in candidates}:
            raise ValueError("The name 'reference' is reserved for --base-config.")
        candidates = {"reference": base_settings, **candidates}
    models = {label: build_classifier(family, settings) for label, settings in candidates.items()}
    baseline, predictions = load_saved_results(name)
    verify_cv_scores(predictions, X, y, score_type)
    results = [baseline]
    digest = training_data_hash()
    default = build_classifier(family, {})
    seen = [(estimator_class(default), model_settings(default))]

    for label, model in models.items():
        settings = candidates[label]
        model_class = estimator_class(model)
        signature = (model_class, model_settings(model))
        if signature in seen:
            print(f"Skipping {label}: identical to a configuration already included.")
            continue
        seen.append(signature)
        if family == "mlp" and settings == {"balanced": True}:
            saved_settings = json.loads((SETTINGS_DIR / "mlp_balanced.json").read_text())
            if saved_settings.get("train_csv_sha256") != digest or saved_settings.get("cv") != CV_SETTINGS:
                raise ValueError("The existing balanced MLP results do not match these data and folds.")
            folds, predictions = load_saved_results("MLP Balanced")
        else:
            model_name = f"{name} {category} {label}"
            folds, predictions = get_results(
                model_name, model, X, y, score_type=score_type,
                cache_context={
                    "settings": settings, "estimator_class": model_class,
                    "score_type": score_type, "train_csv_sha256": digest, "cv": CV_SETTINGS,
                },
            )
        verify_cv_scores(predictions, X, y, score_type)
        results.append(folds)
    return summarize_results(pd.concat(results), ["Model"])


def run_thresholds(family, source, thresholds, X, y):
    name, _, score_type, default = CLASSIFIERS[family]
    check_thresholds(thresholds, score_type)
    if source != name:
        if not source.startswith(f"{name} "):
            raise ValueError(f"Threshold source must be a saved {name} configuration.")
        settings = json.loads((SETTINGS_DIR / f"{model_filename(source)}.json").read_text())
        if settings.get("train_csv_sha256") != training_data_hash() or settings.get("cv") != CV_SETTINGS:
            raise ValueError("Saved scores do not match the current training data and folds.")
    _, predictions = load_saved_results(source)
    verify_cv_scores(predictions, X, y, score_type)
    thresholds = sorted({default, *thresholds})
    folds = evaluate_thresholds(predictions, source, thresholds, score_type)
    stem = f"{model_filename(source)}_threshold"
    folds.to_csv(TABLES_DIR / f"{stem}_fold_results.csv", index=False)
    summary = summarize_results(folds, ["Model", "Score Type", "Threshold"])
    # Keep every row tied under the existing ranking rule for user review.
    ranking = ["F1_mean", "Average Precision_mean", "Precision_mean"]
    best = summary[summary[ranking].eq(summary.iloc[0][ranking]).all(axis=1)]
    best.to_csv(TABLES_DIR / f"{model_filename(source)}_best_thresholds.csv", index=False)
    SETTINGS_DIR.mkdir(parents=True, exist_ok=True)
    (SETTINGS_DIR / f"{stem}.json").write_text(json.dumps({
        "source": source, "score_type": score_type, "thresholds": thresholds,
        "train_csv_sha256": training_data_hash(), "cv": CV_SETTINGS,
    }, indent=2) + "\n")
    return summary, stem


def analysis_parser(family):
    parser = ArgumentParser(description=f"Cross-validation experiments for {CLASSIFIERS[family][0]}")
    parser.add_argument("--category", choices=[*CATEGORY_OPTIONS, "threshold"])
    parser.add_argument("--config", type=Path, help="JSON object mapping names to model settings")
    parser.add_argument("--base-config", type=Path, help="Optional JSON settings used for every candidate")
    parser.add_argument("--thresholds", nargs="+", type=float)
    parser.add_argument("--source", help="Saved model name for threshold comparisons")
    return parser


def run_analysis(family, args):
    name = CLASSIFIERS[family][0]
    source = args.source or name
    if args.category == "threshold":
        if args.config is not None or args.base_config is not None:
            raise ValueError("Threshold comparisons use --source and --thresholds.")
        check_thresholds(args.thresholds, CLASSIFIERS[family][2])
        if source != name and not re.fullmatch(r"[a-zA-Z0-9 _-]+", source):
            raise ValueError("Invalid saved model name.")
        stem = f"{model_filename(source)}_threshold"
    else:
        if args.config is None or args.thresholds or args.source:
            raise ValueError("Provide --category and --config for a model comparison.")
        configurations = read_configurations(args.config)
        base_settings = json.loads(args.base_config.read_text()) if args.base_config else {}
        if not isinstance(base_settings, dict):
            raise ValueError("--base-config must contain a JSON settings object.")
        stem = f"{model_filename(name)}_{args.category}_experiment"

    log = TABLES_DIR.parent / "logs" / f"{stem}.txt"
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"Experiment output and warnings: {log}", flush=True)
    with log.open("w") as stream, redirect_stdout(stream), redirect_stderr(stream):
        X, y = load_training_data()
        if args.category == "threshold":
            summary, _ = run_thresholds(family, source, args.thresholds, X, y)
        else:
            summary = run_configurations(family, args.category, configurations, X, y, base_settings)
        summary.to_csv(TABLES_DIR / f"{stem}_comparison.csv", index=False)
    print(summary.to_string(index=False))
    for line in log.read_text().splitlines():
        if "Warning:" in line:
            print(line)
