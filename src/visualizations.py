"""Generate dataset analysis and baseline performance visualizations."""
from argparse import ArgumentParser
from math import ceil
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Project directories
ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"

# Create output directories if needed
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# Load datasets
# --------------------------------------------------

df = pd.read_csv(DATA_DIR / "taiwanese_bankruptcy_data.csv")
df.columns = df.columns.str.strip()

target = "Bankrupt?"

train_df = pd.read_csv(DATA_DIR / "train.csv")

X_train = train_df.drop(columns=[target])
y_train = train_df[target]


# --------------------------------------------------
# Helper function: Save table as image
# --------------------------------------------------

def save_table_image(dataframe, filename, figsize=(12, 5)):

    fig, ax = plt.subplots(figsize=figsize)

    ax.axis("off")

    table = ax.table(
        cellText=dataframe.values,
        colLabels=dataframe.columns,
        cellLoc="center",
        loc="center"
    )

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.auto_set_column_width(
        col=list(range(len(dataframe.columns)))
    )

    table.scale(1, 1.8)

    # Format table cells
    for (row, col), cell in table.get_celld().items():

        cell.set_edgecolor("lightgray")

        if row == 0:
            cell.set_facecolor("steelblue")
            cell.set_text_props(
                color="white",
                weight="bold"
            )

        elif row % 2 == 0:
            cell.set_facecolor("#f0f4f8")

        else:
            cell.set_facecolor("white")

    plt.savefig(
        TABLES_DIR / filename,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.1
    )

    plt.close()

    print(f"Table image saved: {filename}")

# --------------------------------------------------
# Figure 1: Class distribution
# --------------------------------------------------

def plot_class_distribution():

    class_counts = df[target].value_counts().sort_index()
    class_percentages = class_counts / len(df) * 100

    plt.figure(figsize=(8, 5))

    bars = plt.bar(
        ["Non-Bankrupt", "Bankrupt"],
        class_counts.values,
        color=["steelblue", "indianred"]
    )

    labels = [
        f"{count:,} ({percentage:.2f}%)"
        for count, percentage in zip(
            class_counts, class_percentages
        )
    ]

    plt.bar_label(bars, labels=labels, padding=5)

    plt.title("Bankruptcy Dataset Class Distribution")
    plt.xlabel("Company Status")
    plt.ylabel("Number of Companies")

    plt.ylim(0, class_counts.max() * 1.15)

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "class_distribution.png",
        dpi=300
    )

    plt.close()

    print("Class distribution figure saved.")


# --------------------------------------------------
# Table 1: Dataset summary
# --------------------------------------------------

def create_dataset_summary():

    numeric_df = df.select_dtypes(include="number")

    dataset_summary = pd.DataFrame({
        "Dataset Characteristic": [
            "Total observations",
            "Original input features",
            "Constant features removed",
            "Remaining input features",
            "Missing values",
            "Infinite values",
            "Duplicate rows",
            "Target classes"
        ],

        "Value": [
            len(df),
            df.shape[1] - 1,
            (df.shape[1] - 1) - X_train.shape[1],
            X_train.shape[1],
            df.isnull().sum().sum(),
            np.isinf(numeric_df).sum().sum(),
            df.duplicated().sum(),
            df[target].nunique()
        ]
    })

    print("\nTable 1: Dataset Summary")
    print(dataset_summary.to_string(index=False))

    dataset_summary.to_csv(
        TABLES_DIR / "dataset_summary.csv",
        index=False
    )

    print("\nDataset summary table saved.")

    save_table_image(
        dataset_summary,
        "dataset_summary_table.png",
        figsize=(8, 4)
    )

    return dataset_summary


# --------------------------------------------------
# Figure 2: Potential outlier analysis
# --------------------------------------------------

def plot_outlier_analysis():

    # Calculate quartiles and IQR
    Q1 = X_train.quantile(0.25)
    Q3 = X_train.quantile(0.75)
    IQR = Q3 - Q1

    # Calculate outlier boundaries
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    # Count potential outliers
    outliers = (
        (X_train < lower_bound) |
        (X_train > upper_bound)
    ).sum()

    # Calculate percentages
    outlier_percentages = (outliers / len(X_train)) * 100

    # Exclude binary features and zero-IQR features
    valid_features = (X_train.nunique() > 2) & (IQR > 0)
    outlier_percentages = outlier_percentages[valid_features]

    # Select the top 10 features
    top_outliers = (
        outlier_percentages
        .sort_values(ascending=False)
        .head(10)
        .sort_values()
    )

    # Generate horizontal bar chart
    plt.figure(figsize=(12, 7))

    bars = plt.barh(
        top_outliers.index,
        top_outliers.values,
        color="steelblue"
    )

    plt.bar_label(bars, fmt="%.2f%%", padding=5)

    plt.title("Financial Features with Highest Potential Outlier Percentages")
    plt.xlabel("Percentage of Training Observations")
    plt.ylabel("Financial Features")

    plt.xlim(0, top_outliers.max() * 1.20)

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "outlier_analysis.png",
        dpi=300
    )

    plt.close()

    print("Outlier analysis figure saved.")


# --------------------------------------------------
# Figure 3: Feature-to-feature correlation heatmap
# --------------------------------------------------

def plot_correlation_heatmap():

    # Calculate Pearson correlation between features
    correlation_matrix = X_train.corr() # 94 x 94 correlation matrix comparing features

    # Identify unique, highly correlated feature pairs
    upper_triangle = correlation_matrix.abs().where(
        np.triu(
            np.ones(correlation_matrix.shape),
            k=1
        ).astype(bool)
    )

    high_corr = upper_triangle.stack()
    high_corr = high_corr[high_corr > 0.95]
    high_corr = high_corr.sort_values(ascending=False)

    # Select features from the strongest correlated pairs
    selected_features = []

    for feature1, feature2 in high_corr.index:
        for feature in [feature1, feature2]:
            if feature not in selected_features:
                selected_features.append(feature)

    # Limit heatmap to 10 features for readability
    selected_features = selected_features[:10]

    if not selected_features:
        print("No highly correlated features found.")
        return

    # Create correlation matrix for selected features
    heatmap_corr = correlation_matrix.loc[
        selected_features, selected_features
    ]

    # Generate heatmap
    plt.figure(figsize=(12, 10))

    plt.imshow(
        heatmap_corr,
        cmap="coolwarm",
        vmin=-1,
        vmax=1
    )

    plt.colorbar(label="Pearson Correlation")

    plt.xticks(
        range(len(selected_features)),
        selected_features,
        rotation=90
    )

    plt.yticks(
        range(len(selected_features)),
        selected_features
    )

    # Display correlation values inside each cell
    for i in range(len(selected_features)):
        for j in range(len(selected_features)):
            value = heatmap_corr.iloc[i, j]

            plt.text(
                j, i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if abs(value) > 0.7 else "black"
            )

    plt.title("Correlation Between Selected Financial Features")
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "feature_correlation_heatmap.png",
        dpi=300
    )

    plt.close()

    print("Feature correlation heatmap saved.")


# --------------------------------------------------
# Table 2: Highly correlated feature pairs
# --------------------------------------------------

def create_correlation_table():

    correlation_matrix = X_train.corr()

    upper_triangle = correlation_matrix.where(
        np.triu(
            np.ones(correlation_matrix.shape),
            k=1
        ).astype(bool)
    )

    high_corr = upper_triangle.stack()

    # Identify strong positive and negative correlations
    high_corr = high_corr[high_corr.abs() > 0.95]

    high_corr = high_corr.sort_values(
        key=lambda x: x.abs(),
        ascending=False
    )

    # Convert correlation results into a table
    correlation_table = high_corr.reset_index()

    correlation_table.columns = [
        "Feature 1",
        "Feature 2",
        "Correlation"
    ]

    correlation_table["Absolute Correlation"] = (
        correlation_table["Correlation"].abs()
    )

    print("\nTable 2: Highly Correlated Feature Pairs")
    print(correlation_table.head(10).to_string(index=False))

    print("\nTotal highly correlated pairs:")
    print(len(correlation_table))

    # Save all highly correlated pairs
    correlation_table.to_csv(
        TABLES_DIR / "high_correlations.csv",
        index=False
    )

    print("Feature correlation table saved.")

    report_table = correlation_table.head(10).round(4)

    save_table_image(
        report_table,
        "high_correlations_table.png",
        figsize=(16, 5)
    )
    return correlation_table

# --------------------------------------------------
# Figure 4: Feature-to-target correlation
# --------------------------------------------------

def plot_target_correlations():

    # Calculate correlation with bankruptcy target
    target_corr = X_train.corrwith(y_train)

    # Rank features by absolute correlation
    target_corr = target_corr.sort_values(
        key=lambda x: x.abs(),
        ascending=False
    )

    # Select the top 10 features for visualization
    top_features = target_corr.head(10).sort_values()

    # Red = positive, blue = negative
    colors = [
        "indianred" if value > 0 else "steelblue"
        for value in top_features
    ]

    plt.figure(figsize=(12, 7))

    plt.barh(
        top_features.index,
        top_features.values,
        color=colors
    )

    # Reference line for zero correlation
    plt.axvline(0, color="black", linewidth=0.8)

    plt.title("Financial Features Most Correlated with Bankruptcy")
    plt.xlabel("Pearson Correlation with Bankruptcy")
    plt.ylabel("Financial Features")

    plt.xlim(-0.4, 0.4)

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "target_correlations.png",
        dpi=300
    )

    plt.close()

    print("Feature-to-target correlation figure saved.")


# --------------------------------------------------
# Table 3: Feature-to-target correlations
# --------------------------------------------------

def create_target_correlation_table():

    target_corr = X_train.corrwith(y_train)

    target_corr = target_corr.sort_values(
        key=lambda x: x.abs(),
        ascending=False
    )

    # Convert results into a DataFrame
    target_table = target_corr.reset_index()

    target_table.columns = [
        "Financial Feature",
        "Correlation with Bankruptcy"
    ]

    target_table["Absolute Correlation"] = (
        target_table["Correlation with Bankruptcy"].abs()
    )

    # Print top 10
    print("\nTable 3: Feature-to-Target Correlations")
    print(target_table.head(10).to_string(index=False))

    # Save complete results
    target_table.to_csv(
        TABLES_DIR / "target_correlations.csv",
        index=False
    )

    # Create smaller report table
    report_table = target_table.head(10).round(4)

    report_table.to_csv(
        TABLES_DIR / "target_correlations_report.csv",
        index=False
    )

    # Save formatted table image
    save_table_image(
        report_table,
        "target_correlations_table.png",
        figsize=(12, 5)
    )

    return target_table


def plot_baseline_performance():

    summary = pd.read_csv(
        TABLES_DIR / "cv_experiment_comparison.csv"
    )

    model_order = [
        "Majority Baseline",
        "Linear Regression Baseline",
        "Linear Regression Scaled"
    ]

    summary = summary.set_index("Model").loc[model_order]

    metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "ROC-AUC",
        "Average Precision"
    ]

    labels = [
        "Majority Baseline",
        "Unscaled Regression",
        "Scaled Regression"
    ]

    x = np.arange(len(metrics))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, model in enumerate(model_order):

        means = [
            summary.loc[model, f"{metric}_mean"]
            for metric in metrics
        ]

        stds = [
            summary.loc[model, f"{metric}_std"]
            for metric in metrics
        ]

        ax.bar(
            x + (i - 1) * width,
            means,
            width,
            yerr=stds,
            capsize=3,
            label=labels[i]
        )

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, rotation=15)

    ax.set_ylabel("Mean Cross-Validation Score")
    ax.set_title("Effect of Feature Standardization")
    ax.set_ylim(0, 1.05)

    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "baseline_performance_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)



def plot_numerical_rank_comparison():

    unscaled = pd.read_csv(
        TABLES_DIR / "linear_regression_baseline_cv.csv"
    )

    scaled = pd.read_csv(
        TABLES_DIR / "linear_regression_scaled_cv.csv"
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        unscaled["Fold"],
        unscaled["Rank"],
        marker="o",
        label="Unscaled Regression"
    )

    ax.plot(
        scaled["Fold"],
        scaled["Rank"],
        marker="s",
        label="Scaled Regression"
    )

    ax.axhline(
        y=94,
        linestyle="--",
        color="gray",
        label="Maximum Possible Rank"
    )

    ax.set_xlabel("Cross-Validation Fold")
    ax.set_ylabel("Numerical Rank")
    ax.set_title("Numerical Rank Before and After Standardization")

    ax.set_xticks(range(1, 11))
    ax.set_ylim(0, 100)

    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "numerical_rank_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)



def plot_baseline_confusion_matrices():

    from sklearn.metrics import ConfusionMatrixDisplay

    models = [
        (
            "majority_baseline_cv.csv",
            "Majority Baseline"
        ),
        (
            "linear_regression_baseline_cv.csv",
            "Unscaled Regression"
        ),
        (
            "linear_regression_scaled_cv.csv",
            "Scaled Regression"
        )
    ]

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 5)
    )

    for ax, (filename, title) in zip(axes, models):

        results = pd.read_csv(
            TABLES_DIR / filename
        )

        counts = results[
            ["TN", "FP", "FN", "TP"]
        ].sum()

        matrix = np.array([
            [counts["TN"], counts["FP"]],
            [counts["FN"], counts["TP"]]
        ])

        display = ConfusionMatrixDisplay(
            confusion_matrix=matrix,
            display_labels=["Non-bankrupt", "Bankrupt"]
        )

        display.plot(
            ax=ax,
            cmap="Blues",
            colorbar=False,
            values_format="d",
            im_kw={"vmin": 0, "vmax": int((y_train == 0).sum())}
        )

        ax.set_title(title)

    fig.suptitle(
        "Out-of-Fold Confusion Matrix Comparison"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "baseline_confusion_matrices.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)



def comparison_summary(held_out, selected_cv=False):
    if selected_cv:
        filename = "combined_selected_cv_comparison.csv"
    else:
        filename = "combined_final_test_comparison.csv" if held_out else "cv_experiment_comparison.csv"
    return pd.read_csv(TABLES_DIR / filename).set_index("Model")


def plot_all_model_performance(held_out=False, *, selected_cv=False):
    method = "Held-Out Test Set" if held_out else "Stratified 10-Fold Cross-Validation"
    filename = "held_out_model_performance.png" if held_out else "all_model_performance.png"
    if selected_cv:
        method += ", Selected Configurations"
        filename = "selected_cv_model_performance.png"
    plot_metric_comparison(comparison_summary(held_out, selected_cv), method, filename, show_sd=not held_out)


def plot_metric_comparison(summary, method, filename, *, show_sd):
    metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "ROC-AUC",
        "Average Precision"
    ]

    fig, axes = plt.subplots(
        2, 3,
        figsize=(17, 10)
    )

    for ax, metric in zip(axes.flat, metrics):

        means = summary[f"{metric}_mean" if show_sd else metric]
        stds = summary[f"{metric}_std"] if show_sd else None

        ax.barh(
            summary.index,
            means,
            xerr=stds,
            color=plt.get_cmap("tab10").colors[:len(summary)],
            capsize=3
        )

        ax.set_title(metric)
        ax.set_xlim(0, 1.05 if stds is None else max(1.05, (means + stds).max() + 0.02))
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.25)

    fig.suptitle(
        "Model Performance Comparison\n" + method,
        fontsize=16
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_resampling_comparisons():
    studies = [
        ("robustness_overall_comparison", "Stratified 10-Fold Cross-Validation, Seeds 123 and 456"),
        ("repeated_split_summary", "Ten Stratified 70/30 Splits, Fixed Configurations\n"
         "Later test splits can contain rows used for original configuration selection"),
        ("nested_split_summary", "Ten Stratified 70/30 Splits, Selection Within Five Inner Folds"),
    ]
    for filename, method in studies:
        summary = pd.read_csv(TABLES_DIR / f"combined_{filename}.csv").set_index("Model")
        plot_metric_comparison(summary, method + "\nMean ± Standard Deviation",
                               f"combined_{filename}.png", show_sd=True)



def plot_all_model_confusion_matrices(held_out=False, *, selected_cv=False):

    from sklearn.metrics import ConfusionMatrixDisplay

    summary = comparison_summary(held_out, selected_cv)
    rows = ceil(len(summary) / 3)
    fig, axes = plt.subplots(rows, 3, figsize=(16, 4.5 * rows), squeeze=False)
    for ax, (title, row) in zip(axes.flat, summary.iterrows()):
        if held_out or selected_cv:
            counts = row
        else:
            filename = title.lower().replace(" ", "_")
            results = pd.read_csv(TABLES_DIR / f"{filename}_cv.csv")
            counts = results[["TN", "FP", "FN", "TP"]].sum()

        matrix = np.array([
            [counts["TN"], counts["FP"]],
            [counts["FN"], counts["TP"]]
        ])

        display = ConfusionMatrixDisplay(
            confusion_matrix=matrix,
            display_labels=[
                "Non-bankrupt",
                "Bankrupt"
            ]
        )

        display.plot(
            ax=ax,
            cmap="Blues",
            colorbar=False,
            values_format="d",
            im_kw={"vmin": 0, "vmax": int(counts["TN"] + counts["FP"])}
        )

        ax.set_title(title)

    for ax in list(axes.flat)[len(summary):]:
        ax.set_visible(False)
    title = "Held-Out Confusion Matrices" if held_out else "Out-of-Fold Confusion Matrices"
    filename = "held_out_model_confusion_matrices.png" if held_out else "all_model_confusion_matrices.png"
    if selected_cv:
        title += ", Selected Configurations"
        filename = "selected_cv_model_confusion_matrices.png"
    fig.suptitle(title, fontsize=16)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_all_model_curves(held_out=False, *, selected_cv=False):

    from sklearn.metrics import (
        roc_curve,
        precision_recall_curve,
        roc_auc_score,
        average_precision_score
    )

    predictions_dir = RESULTS_DIR / "predictions"

    summary = comparison_summary(held_out, selected_cv)
    comparison = "Held-Out" if held_out else "Out-of-Fold"
    figure_prefix = "held_out_model" if held_out else "all_model"
    title_suffix = ", Selected Configurations" if selected_cv else ""
    if selected_cv:
        figure_prefix = "selected_cv_model"
        comparison = "Pooled Out-of-Fold"

    fig_roc, ax_roc = plt.subplots(figsize=(10, 7))
    fig_pr, ax_pr = plt.subplots(figsize=(10, 7))

    expected = None
    for label, row in summary.iterrows():
        filename = label.lower().replace(" ", "_")
        if held_out:
            filename = f"combined_{filename}_test"
        elif selected_cv:
            filename = row["Prediction Source"]
        predictions = pd.read_csv(
            predictions_dir / f"{filename}_predictions.csv"
        ).sort_values("Row").reset_index(drop=True)
        keys = ["Row", "Actual"] if held_out else ["Row", "Fold", "Actual"]
        if expected is None:
            expected = predictions[keys]
        else:
            pd.testing.assert_frame_equal(expected, predictions[keys])

        y_true = predictions["Actual"]
        y_scores = predictions["Score"]

        fpr, tpr, _ = roc_curve(
            y_true, y_scores
        )

        auc = roc_auc_score(
            y_true, y_scores
        )

        precision, recall, _ = precision_recall_curve(
            y_true, y_scores
        )

        ap = average_precision_score(
            y_true, y_scores
        )

        ax_roc.plot(
            fpr,
            tpr,
            label=f"{label} (AUC={auc:.3f})"
        )

        ax_pr.plot(
            recall,
            precision,
            label=f"{label} (AP={ap:.3f})"
        )

    ax_roc.plot(
        [0, 1], [0, 1],
        linestyle="--",
        color="gray"
    )

    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title(f"{comparison} ROC Curve Comparison{title_suffix}")
    ax_roc.legend()
    ax_roc.grid(alpha=0.25)

    ax_pr.axhline(
        y=y_true.mean(),
        linestyle="--",
        color="gray",
        label="Positive Class Prevalence"
    )

    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title(f"{comparison} Precision-Recall Comparison{title_suffix}")
    ax_pr.legend()
    ax_pr.grid(alpha=0.25)

    fig_roc.tight_layout()
    fig_pr.tight_layout()

    fig_roc.savefig(
        FIGURES_DIR / f"{figure_prefix}_roc_curves.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig_pr.savefig(
        FIGURES_DIR / f"{figure_prefix}_pr_curves.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig_roc)
    plt.close(fig_pr)

# --------------------------------------------------
# Main
# --------------------------------------------------

def main():
    """Generate all dataset and baseline figures and tables."""
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--model-comparisons", action="store_true", help="Only regenerate cross-validation comparison figures")
    mode.add_argument("--held-out", action="store_true", help="Plot the completed combined held-out evaluation")
    mode.add_argument("--selected-cv", action="store_true",
                      help="Plot cross-validation results for the selected configurations")
    mode.add_argument("--resampling-comparisons", action="store_true",
                      help="Plot combined robustness, repeated split, and nested split summaries")
    args = parser.parse_args()
    if args.resampling_comparisons:
        plot_resampling_comparisons()
        return
    if args.model_comparisons or args.held_out or args.selected_cv:
        if args.held_out and not (RESULTS_DIR / "settings" / "combined_final_test.json").exists():
            parser.error("Complete the approved combined held-out evaluation first.")
        plot_all_model_performance(args.held_out, selected_cv=args.selected_cv)
        plot_all_model_confusion_matrices(args.held_out, selected_cv=args.selected_cv)
        plot_all_model_curves(args.held_out, selected_cv=args.selected_cv)
        return
    plot_class_distribution()
    plot_outlier_analysis()
    plot_correlation_heatmap()
    plot_target_correlations()
    plot_baseline_performance()
    plot_numerical_rank_comparison()
    plot_baseline_confusion_matrices()
    plot_all_model_performance()
    plot_all_model_confusion_matrices()
    plot_all_model_curves()

    create_dataset_summary()
    create_correlation_table()
    create_target_correlation_table()

    print("\nAll visualizations completed.")


if __name__ == "__main__":
    main()
