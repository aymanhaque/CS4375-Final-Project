"""Experiment 24: McNemar's test on the held-out test predictions.

For every pair of models, McNemar's test asks: when the two models disagree
(one is right and the other is wrong), does one win much more often than
chance would explain?
"""
from itertools import combinations
import json

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from src.evaluate_final_models import final_config_parser, get_final_models, read_final_config
from src.experiment_utils import TABLES_DIR, PREDICTIONS_DIR, SETTINGS_DIR, model_filename

ALPHA = 0.05


def load_test_predictions(config=None):
    """Load each final model's saved test predictions, one column per model."""
    correct = {}
    actual = None

    prefix = "combined_" if config is not None else ""
    for name, *_ in get_final_models(config):
        predictions = pd.read_csv(
            PREDICTIONS_DIR / f"{prefix}{model_filename(name)}_test_predictions.csv"
        ).sort_values("Row")

        if not np.array_equal(predictions["Row"].to_numpy(), np.arange(len(predictions))):
            raise ValueError(f"Missing or duplicated test row IDs for {name}.")
        if not predictions["Actual"].isin([0, 1]).all() or not predictions["Predicted"].isin([0, 1]).all():
            raise ValueError(f"Invalid binary labels for {name}.")
        if actual is None:
            actual = predictions["Actual"].to_numpy()

        # Every model must be scored on the same companies in the same order
        if not np.array_equal(predictions["Actual"].to_numpy(), actual):
            raise ValueError(f"Test observations do not match for {name}.")

        correct[name] = (predictions["Predicted"] == predictions["Actual"]).to_numpy()

    return pd.DataFrame(correct), actual


def mcnemar(correct_a, correct_b):
    """Exact McNemar's test: a binomial test on the disagreements."""
    a_only = int((correct_a & ~correct_b).sum())   # A right, B wrong
    b_only = int((~correct_a & correct_b).sum())   # B right, A wrong

    disagreements = a_only + b_only

    if disagreements == 0:
        return a_only, b_only, 1.0

    # If the models were equally good, each disagreement is a coin flip
    p_value = binomtest(a_only, disagreements, p=0.5).pvalue
    return a_only, b_only, p_value


def holm_correction(p_values):
    """Holm's method: adjust p-values for running many tests at once."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [0.0] * len(p_values)
    running_max = 0.0

    for rank, i in enumerate(order):
        value = min(1.0, (len(p_values) - rank) * p_values[i])
        running_max = max(running_max, value)
        adjusted[i] = running_max

    return adjusted


def compare_all_pairs(correct, subset_name):
    """Run McNemar's test on every pair of models."""
    rows = []

    for model_a, model_b in combinations(correct.columns, 2):
        a_only, b_only, p_value = mcnemar(correct[model_a], correct[model_b])

        rows.append({
            "Companies": subset_name,
            "Model A": model_a,
            "Model B": model_b,
            "A Right B Wrong": a_only,
            "B Right A Wrong": b_only,
            "p-value": p_value,
        })

    results = pd.DataFrame(rows)
    results["Holm p-value"] = holm_correction(results["p-value"].tolist())
    results["Significant"] = results["Holm p-value"] < ALPHA

    return results


def main():
    args = final_config_parser(__doc__).parse_args()
    config = read_final_config(args.final_config) if args.final_config else None
    prefix = "combined_" if config is not None else ""
    if config is not None:
        manifest = SETTINGS_DIR / "combined_final_test.json"
        if not manifest.exists() or json.loads(manifest.read_text()) != config:
            raise ValueError("Run the held-out evaluation with this approved configuration first.")
    correct, actual = load_test_predictions(config)

    print("Test companies:", len(actual), "| bankrupt:", int(actual.sum()))
    print("\nCorrect predictions per model:")
    print(correct.sum().to_string())

    # 1. All 2,046 test companies (compares overall accuracy)
    # 2. Only the 66 bankrupt companies (compares how many bankruptcies are caught)
    # 3. Only the 1,980 healthy companies (compares false alarms)
    subsets = [
        ("All", correct),
        ("Bankrupt only", correct[actual == 1].reset_index(drop=True)),
        ("Healthy only", correct[actual == 0].reset_index(drop=True)),
    ]

    results = pd.concat(
        [compare_all_pairs(data, name) for name, data in subsets],
        ignore_index=True,
    )

    results.to_csv(TABLES_DIR / f"{prefix}mcnemar_results.csv", index=False)

    for name, _ in subsets:
        print(f"\nMCNEMAR'S TEST: {name.upper()} COMPANIES")
        print(results[results["Companies"] == name]
              .drop(columns="Companies")
              .to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\nMcNemar's test completed successfully.")


if __name__ == "__main__":
    main()
