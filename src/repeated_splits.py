"""Experiment 22: Repeat the held-out test evaluation on different train/test splits."""
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import train_test_split

from src.evaluate_final_models import (
    PROJECT_ROOT, final_config_parser, get_final_models, get_scores, read_final_config,
)
from src.metrics import evaluate_model
from src.experiment_utils import TABLES_DIR, classify_threshold, summarize_results


# 42 is the official split in data/train.csv and data/test.csv
SPLIT_SEEDS = [42, 0, 1, 2, 3, 4, 5, 6, 7, 8]


def load_full_dataset():
    """Load all 6,819 companies, cleaned the same way as data/dataSplit.py."""
    df = pd.read_csv(PROJECT_ROOT / "data" / "taiwanese_bankruptcy_data.csv")
    df.columns = df.columns.str.strip()

    y = df["Bankrupt?"]
    X = df.drop(columns=["Bankrupt?"])

    counts = X.nunique()
    X = X.drop(columns=counts[counts == 1].index)

    return X, y


def main():
    args = final_config_parser(__doc__).parse_args()
    config = read_final_config(args.final_config) if args.final_config else None
    prefix = "combined_" if config is not None else ""
    models = get_final_models(config)
    X, y = load_full_dataset()

    results = []

    for seed in SPLIT_SEEDS:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.30, stratify=y, random_state=seed
        )

        print(f"\nSPLIT SEED {seed}: "
              f"{y_test.sum()} bankrupt companies in the test set")

        for name, model, score_type, threshold in models:
            # Same settings and threshold as the final models; only the split changes
            fitted = clone(model).fit(X_train, y_train)

            scores = get_scores(fitted, X_test, score_type)
            predictions = classify_threshold(scores, threshold, score_type)

            metrics = evaluate_model(y_test, predictions, scores)

            results.append({"Model": name, "Split Seed": seed, **metrics})

            print(f"  {name:22s} F1: {metrics['F1']:.4f}  "
                  f"Recall: {metrics['Recall']:.4f}  "
                  f"Average Precision: {metrics['Average Precision']:.4f}")

    results = pd.DataFrame(results)
    assert len(results) == len(models) * len(SPLIT_SEEDS)

    results.to_csv(TABLES_DIR / f"{prefix}repeated_split_results.csv", index=False)

    summary = summarize_results(results, ["Model"])
    summary.to_csv(TABLES_DIR / f"{prefix}repeated_split_summary.csv", index=False)

    columns = ["Model", "F1_mean", "F1_std", "Recall_mean", "Precision_mean",
               "ROC-AUC_mean", "Average Precision_mean", "Average Precision_std"]

    print("\nTEST PERFORMANCE OVER", len(SPLIT_SEEDS), "TRAIN/TEST SPLITS")
    print(summary[columns].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Where does the official split (seed 42) rank among all splits?
    official = results[results["Split Seed"] == 42].set_index("Model")["F1"]
    print("\nOfficial split (seed 42) F1 compared with the average:")
    for name in summary["Model"]:
        mean = summary.set_index("Model").loc[name, "F1_mean"]
        print(f"  {name:22s} official: {official[name]:.4f}   average: {mean:.4f}")

    print("\nRepeated split experiment completed successfully.")


if __name__ == "__main__":
    main()
