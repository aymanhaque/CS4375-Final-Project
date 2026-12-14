"""Compare the original MLP with fold-local balanced sample weights."""

from functools import partial
from hashlib import sha256

import pandas as pd

from models.mlp import create_mlp, train_mlp_classifier
from src.classifier_experiments import analysis_parser, run_analysis
from src.experiment_utils import (
    TABLES_DIR,
    get_results,
    load_saved_results,
    summarize_results,
    verify_predictions,
)
from src.run_experiments import DATA_DIR, load_training_data


def main():
    args = analysis_parser("mlp").parse_args()
    if args.category or args.config or args.base_config or args.thresholds or args.source:
        run_analysis("mlp", args)
        return

    X, y = load_training_data()
    baseline, baseline_predictions = load_saved_results("MLP")
    verify_predictions(baseline_predictions, y, probability=True)

    balanced, balanced_predictions = get_results(
        "MLP Balanced",
        create_mlp(),
        X,
        y,
        trainer=partial(train_mlp_classifier, balanced=True),
        cache_context={
            "sample_weight": "balanced on each training fold",
            "train_csv_sha256": sha256((DATA_DIR / "train.csv").read_bytes()).hexdigest(),
            "cv": {"n_splits": 10, "shuffle": True, "random_state": 42},
        },
    )
    keys = ["Row", "Fold", "Actual"]
    pd.testing.assert_frame_equal(
        baseline_predictions[keys].sort_values("Row").reset_index(drop=True),
        balanced_predictions[keys].sort_values("Row").reset_index(drop=True),
    )
    summary = summarize_results(pd.concat([baseline, balanced]), ["Model"])
    summary = summary.sort_values("Model")
    summary.to_csv(TABLES_DIR / "mlp_weight_comparison.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
