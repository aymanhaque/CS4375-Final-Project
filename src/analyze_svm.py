"""Compare user-supplied SVM cutoffs using saved out-of-fold scores."""

from src.classifier_experiments import analysis_parser, run_analysis, verify_cv_scores
from src.experiment_utils import (
    evaluate_thresholds,
    load_saved_results,
    summarize_results,
)
from src.run_experiments import load_training_data


def main():
    args = analysis_parser("svm").parse_args()
    if args.thresholds and args.category is None:
        args.category = "threshold"
    if args.category or args.config or args.base_config or args.source:
        run_analysis("svm", args)
        return

    X, y = load_training_data()
    _, predictions = load_saved_results("Linear SVM")
    verify_cv_scores(predictions, X, y, "Decision Score")
    folds = evaluate_thresholds(predictions, "Linear SVM", [0.0], "Decision Score")
    summary = summarize_results(folds, ["Model", "Score Type", "Threshold"])
    summary = summary.sort_values("Threshold")

    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
