"""Compare user-supplied SVM cutoffs using saved out-of-fold scores."""

from argparse import ArgumentParser
from math import isfinite

from src.experiment_utils import (
    TABLES_DIR,
    evaluate_thresholds,
    load_saved_results,
    summarize_results,
    verify_predictions,
)
from src.run_experiments import load_training_data


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--thresholds", nargs="+", type=float, default=[],
                        help="Additional cutoffs in decision-score units. Zero is always included.")
    args = parser.parse_args()
    if any(not isfinite(value) for value in args.thresholds):
        parser.error("Thresholds must be finite.")
    thresholds = sorted({0.0, *args.thresholds})

    _, y = load_training_data()
    _, predictions = load_saved_results("Linear SVM")
    verify_predictions(predictions, y)
    folds = evaluate_thresholds(predictions, "Linear SVM", thresholds, "Decision Score")
    summary = summarize_results(folds, ["Model", "Score Type", "Threshold"])
    summary = summary.sort_values("Threshold")

    if args.thresholds:
        folds.to_csv(TABLES_DIR / "linear_svm_threshold_fold_results.csv", index=False)
        summary.to_csv(TABLES_DIR / "linear_svm_threshold_comparison.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
