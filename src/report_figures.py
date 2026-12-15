"""Make the new figures for the final report from saved results.

The report also reuses five figures made by src/visualizations.py
(class_distribution, feature_correlation_heatmap, target_correlations,
all_model_performance, numerical_rank_comparison). The figures here use the
same plotting style as that file.

Run from the project root:  python -m src.report_figures
Figures are written to results/figures/report/.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, precision_recall_curve

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
PREDICTIONS = ROOT / "results" / "predictions"
OUT = ROOT / "results" / "figures" / "report"

# Same color per model as visualizations.py (logistic regression added)
COLORS = {
    "Linear Regression": "steelblue",
    "Logistic Regression": "darkmagenta",
    "Gaussian Naive Bayes": "darkorange",
    "Random Forest": "seagreen",
    "XGBoost": "red",
    "MLP": "saddlebrown",
    "Linear SVM": "cyan",
    "Majority Baseline": "gray",
}
FINAL_MODELS = ["Linear Regression", "Logistic Regression",
                "Gaussian Naive Bayes", "Random Forest"]
# Muhd's models; their test predictions come from the combined evaluation
TEAM_MODELS = ["XGBoost", "MLP", "Linear SVM"]
ALL_MODELS = FINAL_MODELS + TEAM_MODELS


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def file_name(model):
    return model.lower().replace(" ", "_")


def load_test(model, combined=False):
    prefix = "combined_" if combined else ""
    return pd.read_csv(PREDICTIONS / f"{prefix}{file_name(model)}_test_predictions.csv")


def best_f1(table):
    return pd.read_csv(TABLES / table)["F1_mean"].max()


def cv_mean(table, column="F1"):
    return pd.read_csv(TABLES / table)[column].mean()


# --------------------------------------------------
# 1. What each tuning step bought
# --------------------------------------------------

def figure_tuning_progression():
    stages = {
        "Linear Regression": [
            ("Default (scaled)", cv_mean("linear_regression_scaled_cv.csv")),
            ("+ Correlation filter & clipping", best_f1("linear_regression_combined_comparison.csv")),
            ("+ Tuned threshold", best_f1("linear_regression_best_thresholds.csv")),
        ],
        "Logistic Regression": [
            ("Default (scaled)", cv_mean("logistic_regression_scaled_cv.csv")),
            ("+ Correlation filter & clipping", best_f1("logistic_regression_preprocessing_comparison.csv")),
            ("+ Regularization C", best_f1("logistic_regression_regularization_comparison.csv")),
            ("+ Class weights", best_f1("logistic_regression_weight_comparison.csv")),
            ("+ Tuned threshold", best_f1("logistic_regression_best_thresholds.csv")),
        ],
        "Gaussian Naive Bayes": [
            ("Default (scaled)", cv_mean("naive_bayes_scaled_cv.csv")),
            ("+ Correlation filter & clipping", best_f1("naive_bayes_preprocessing_comparison.csv")),
            ("+ Variance smoothing", best_f1("naive_bayes_smoothing_comparison.csv")),
            ("+ Tuned log-odds threshold", best_f1("naive_bayes_best_thresholds.csv")),
        ],
        "Random Forest": [
            ("Default", cv_mean("random_forest_baseline_cv.csv")),
            ("+ Depth / leaf size", best_f1("random_forest_hyperparameter_comparison.csv")),
            ("+ Class weights", best_f1("random_forest_weight_comparison.csv")),
            ("+ Tuned threshold", best_f1("random_forest_best_thresholds.csv")),
        ],
    }

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    for ax, (model, steps) in zip(axes.flat, stages.items()):
        labels = [s[0] for s in steps]
        values = [s[1] for s in steps]
        ax.barh(labels, values, color=COLORS[model])
        for i, v in enumerate(values):
            ax.text(v + 0.008, i, f"{v:.3f}", va="center", fontsize=9)
        ax.set_title(model)
        ax.set_xlim(0, 0.6)
        ax.set_xlabel("Mean Cross-Validation F1")
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle("Effect of Each Tuning Step\n"
                 "Stratified 10-Fold Cross-Validation (best configuration so far)",
                 fontsize=16)
    fig.tight_layout()
    save(fig, "tuning_progression.png")


# --------------------------------------------------
# 2. Threshold curves
# --------------------------------------------------

def figure_thresholds():
    panels = [
        ("Linear Regression", "linear_regression_threshold_comparison.csv",
         "Linear Regression Corr 0.99 Clip 0.01", None, 0.5, 0.22, "Regression Score Threshold"),
        ("Logistic Regression", "logistic_regression_threshold_comparison.csv",
         "Logistic Regression Corr 0.95 Clip 0.01", None, 0.5, 0.21, "Probability Threshold"),
        ("Gaussian Naive Bayes", "naive_bayes_threshold_comparison.csv",
         "Naive Bayes Corr 0.95 Clip 0.01 Smoothing 0.1", "Log Odds", 0, 17, "Log-Odds Threshold"),
        ("Random Forest", "random_forest_threshold_comparison.csv",
         "Random Forest Depth 10 Leaf 5 Weight 10", None, 0.5, 0.5, "Probability Threshold"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, (model, table, config, score_type, default, chosen, xlabel) in zip(axes.flat, panels):
        d = pd.read_csv(TABLES / table)
        d = d[d["Model"] == config]
        if score_type:
            d = d[d["Score Type"] == score_type]
        d = d.sort_values("Threshold")

        ax.plot(d["Threshold"], d["F1_mean"], color=COLORS[model], linewidth=2, label="F1")
        ax.plot(d["Threshold"], d["Recall_mean"], linestyle="--", color="gray", label="Recall")
        ax.plot(d["Threshold"], d["Precision_mean"], linestyle=":", color="black", label="Precision")
        ax.axvline(default, color="gray", linewidth=0.8, label=f"Default ({default:g})")

        best = d.loc[d["Threshold"] == chosen].iloc[0]
        ax.plot(chosen, best["F1_mean"], marker="o", markersize=8, color=COLORS[model])
        ax.annotate(f"Chosen {chosen:g}\nF1 = {best['F1_mean']:.3f}",
                    (chosen, best["F1_mean"]), xytext=(10, 10), textcoords="offset points")

        ax.set_title(model)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Mean Cross-Validation Score")
        ax.set_ylim(0, 1)
        ax.legend(loc="upper right")
        ax.grid(alpha=0.25)
    fig.suptitle("Decision Threshold Selection\nStratified 10-Fold Cross-Validation",
                 fontsize=16)
    fig.tight_layout()
    save(fig, "threshold_curves.png")


# --------------------------------------------------
# 3. Held-out test set: precision-recall curves and confusion matrices
# --------------------------------------------------

def figure_test_pr_curves():
    summary = pd.read_csv(TABLES / "combined_final_test_comparison.csv").set_index("Model")
    fig, ax = plt.subplots(figsize=(10, 7))
    for model in ALL_MODELS:
        d = load_test(model, combined=True)
        precision, recall, _ = precision_recall_curve(d["Actual"], d["Score"])
        r = summary.loc[model]
        ax.plot(recall, precision, color=COLORS[model],
                linestyle="--" if model in TEAM_MODELS else "-",
                label=f"{model} (AP={r['Average Precision']:.3f})")
        ax.plot(r["Recall"], r["Precision"], marker="o", markersize=8,
                color=COLORS[model])

    prevalence = load_test("Majority Baseline", combined=True)["Actual"].mean()
    ax.axhline(prevalence, linestyle="--", color="gray",
               label=f"Positive Class Prevalence ({prevalence:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Held-Out Test Set Precision-Recall Comparison\n"
                 "(dots mark the thresholds chosen by cross-validation)")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    save(fig, "test_pr_curves.png")


def figure_test_confusion():
    models = ["Majority Baseline"] + FINAL_MODELS
    fig, axes = plt.subplots(1, 5, figsize=(22, 5))
    for ax, model in zip(axes, models):
        d = load_test(model)
        matrix = confusion_matrix(d["Actual"], d["Predicted"], labels=[0, 1])
        ConfusionMatrixDisplay(
            confusion_matrix=matrix,
            display_labels=["Non-bankrupt", "Bankrupt"],
        ).plot(ax=ax, cmap="Blues", colorbar=False, values_format="d",
               im_kw={"vmin": 0, "vmax": 1980})
        ax.set_title(model)
    fig.suptitle("Held-Out Test Set Confusion Matrix Comparison", fontsize=16)
    fig.tight_layout()
    save(fig, "test_confusion_matrices.png")


# --------------------------------------------------
# 5. Learning curves (underfitting vs overfitting)
# --------------------------------------------------

def figure_learning_curves():
    d = pd.read_csv(TABLES / "learning_curve_summary.csv")
    fig, axes = plt.subplots(1, 4, figsize=(20, 5), sharey=True)
    for ax, model in zip(axes, ["Gaussian Naive Bayes", "Linear Regression",
                                "Logistic Regression", "Random Forest"]):
        m = d[d["Model"] == model].sort_values("Fraction")
        x = m["Training Companies_mean"]
        ax.plot(x, m["Train F1_mean"], marker="s", linestyle="--", color="gray",
                label="Training F1")
        ax.plot(x, m["Validation F1_mean"], marker="o", color=COLORS[model],
                label="Validation F1")
        ax.fill_between(x, m["Validation F1_mean"] - m["Validation F1_std"],
                        m["Validation F1_mean"] + m["Validation F1_std"],
                        color=COLORS[model], alpha=0.15)
        gap = round(m["Train F1_mean"].iloc[-1] - m["Validation F1_mean"].iloc[-1], 2) + 0.0
        ax.set_title(f"{model}\n(gap at full size: {gap:.2f})")
        ax.set_xlabel("Training Companies")
        ax.set_ylim(0, 1)
        ax.legend(loc="lower right")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("F1 at Chosen Threshold")
    fig.suptitle("Learning Curves\nStratified 10-Fold Cross-Validation", fontsize=16)
    fig.tight_layout()
    save(fig, "learning_curves.png")


# --------------------------------------------------
# 6. Failure cases: which bankruptcies does nobody catch?
# --------------------------------------------------

FAILURE_FEATURES = [
    "Debt ratio %",
    "Borrowing dependency",
    "ROA(A) before interest and % after tax",
    "Net Income to Total Assets",
    "Quick Assets/Total Assets",
    "Working Capital to Total Assets",
]


def figure_failure_cases():
    test = pd.read_csv(ROOT / "data" / "test.csv")
    caught = pd.DataFrame({m: load_test(m, combined=True).sort_values("Row")["Predicted"].to_numpy()
                           for m in ALL_MODELS})
    bankrupt = test["Bankrupt?"].to_numpy() == 1
    n_caught = caught[bankrupt].sum(axis=1).to_numpy()

    groups = {
        f"Missed by all {len(ALL_MODELS)} models": test[bankrupt][n_caught == 0],
        f"Caught by all {len(ALL_MODELS)} models": test[bankrupt][n_caught == len(ALL_MODELS)],
        "Healthy companies": test[~bankrupt],
    }

    fig, (left, right) = plt.subplots(1, 2, figsize=(16, 6),
                                      gridspec_kw={"width_ratios": [1, 1.6]})
    k = len(ALL_MODELS)
    counts = np.bincount(n_caught, minlength=k + 1)
    bars = left.bar(range(k + 1), counts, color="indianred")
    for bar, n in zip(bars, counts):
        left.text(bar.get_x() + bar.get_width() / 2, n + 0.4, str(n), ha="center")
    left.set_xticks(range(k + 1))
    left.set_xlabel("Number of Final Models That Caught It")
    left.set_ylabel("Bankrupt Test Companies")
    left.set_title("Bankrupt Test Companies by Number of Models Catching Them")
    left.grid(axis="y", alpha=0.25)

    healthy = groups["Healthy companies"]
    y = np.arange(len(FAILURE_FEATURES))
    for name, color, marker in [(f"Missed by all {k} models", "steelblue", "o"),
                                (f"Caught by all {k} models", "indianred", "s")]:
        pct = [(healthy[f] < groups[name][f].median()).mean() * 100
               for f in FAILURE_FEATURES]
        right.scatter(pct, y, color=color, marker=marker, s=70,
                      label=f"{name} (n={len(groups[name])})")
    right.axvline(50, linestyle="--", color="gray", label="Median healthy company")
    right.set_yticks(y, FAILURE_FEATURES)
    right.set_xlim(0, 100)
    right.set_xlabel("Group Median as a Percentile of Healthy Companies")
    right.set_title("Missed Bankruptcies Look Closer to Healthy Companies")
    right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3)
    right.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    save(fig, "failure_cases.png")

    table = pd.DataFrame({name: g[FAILURE_FEATURES].median()
                          for name, g in groups.items()})
    table.to_csv(TABLES / "failure_case_medians.csv")
    print(table.round(3).to_string())
    print("caught-by-k counts:", counts.tolist())


def main():
    figure_tuning_progression()
    figure_thresholds()
    figure_test_pr_curves()
    figure_learning_curves()
    figure_failure_cases()


if __name__ == "__main__":
    main()
