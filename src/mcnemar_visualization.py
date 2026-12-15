"""Plot the saved pairwise McNemar results for the seven trained models."""

from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/tables/combined_mcnemar_results.csv"
OUTPUT = ROOT / "results/figures/combined_mcnemar_significance_heatmap.png"
ALPHA = 0.05
BASELINE = "Majority Baseline"
MODELS = (
    "Linear Regression", "Logistic Regression", "Gaussian Naive Bayes",
    "Random Forest", "MLP", "Linear SVM", "XGBoost",
)
LABELS = ("Linear reg.", "Logistic reg.", "Gaussian NB", "Random forest", "MLP", "Linear SVM", "XGBoost")
PANELS = (
    ("All", "All companies"),
    ("Bankrupt only", "Bankrupt companies only"),
    ("Healthy only", "Healthy companies only"),
)
PAIR_COLUMNS = ["Model A", "Model B"]
COUNT_COLUMNS = ["A Right B Wrong", "B Right A Wrong"]
P_COLUMNS = ["p-value", "Holm p-value"]


def load_comparisons():
    results = pd.read_csv(SOURCE, skipinitialspace=True)
    results.columns = results.columns.str.strip()
    required = {"Companies", "Significant", *PAIR_COLUMNS, *COUNT_COLUMNS, *P_COLUMNS}
    if missing := required - set(results.columns):
        raise ValueError(f"Missing CSV columns: {sorted(missing)}")
    for column in ["Companies", *PAIR_COLUMNS]:
        results[column] = results[column].str.strip()
    if set(results["Companies"]) != {subset for subset, _ in PANELS}:
        raise ValueError("Expected exactly the all, bankrupt-only and healthy-only subsets.")

    p_values = results[P_COLUMNS].to_numpy(dtype=float)
    counts = results[COUNT_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(p_values).all() or not ((0 <= p_values) & (p_values <= 1)).all():
        raise ValueError("P-values must be finite and in [0, 1].")
    if not np.isfinite(counts).all() or not ((counts >= 0) & (counts == np.floor(counts))).all():
        raise ValueError("Disagreement counts must be nonnegative integers.")
    significant = results["Significant"].astype(str).str.strip().str.lower().map({"true": True, "false": False})
    if significant.isna().any() or not np.array_equal(significant, results["Holm p-value"] < ALPHA):
        raise ValueError("Significant flags disagree with the saved Holm-adjusted p-values.")
    results["Significant"] = significant

    roster = set(results["Model A"]) | set(results["Model B"])
    if roster - {BASELINE} != set(MODELS):
        raise ValueError(f"Unexpected model coverage. Missing: {sorted(set(MODELS) - roster)}. "
                         f"Unexpected: {sorted(roster - {*MODELS, BASELINE})}.")
    expected = {frozenset(pair) for pair in combinations(roster, 2)}
    for subset, group in results.groupby("Companies"):
        observed = [frozenset(pair) for pair in group[PAIR_COLUMNS].itertuples(index=False, name=None)]
        if set(observed) != expected or len(observed) != len(expected):
            raise ValueError(f"Missing, duplicate, or self comparisons in {subset}.")
        # Check the original correction family before excluding any display rows.
        ordered = group.sort_values("p-value")
        adjusted = np.minimum(1, np.maximum.accumulate(
            ordered["p-value"].to_numpy() * np.arange(len(group), 0, -1)
        ))
        if not np.allclose(ordered["Holm p-value"], adjusted, rtol=1e-10, atol=1e-15):
            raise ValueError(f"Saved Holm-adjusted p-values do not match the full {subset} family.")

    shown = results.loc[~results[PAIR_COLUMNS].eq(BASELINE).any(axis=1)]
    return shown, len(expected), BASELINE in roster


def comparison_matrix(group):
    matrix = np.full((len(MODELS), len(MODELS)), np.nan)
    for model_a, model_b, adjusted in group[[*PAIR_COLUMNS, "Holm p-value"]].itertuples(index=False, name=None):
        a, b = MODELS.index(model_a), MODELS.index(model_b)
        matrix[a, b] = matrix[b, a] = adjusted
    if (not np.array_equal(matrix, matrix.T, equal_nan=True)
            or not np.array_equal(np.isnan(matrix), np.eye(len(MODELS), dtype=bool))):
        raise ValueError("Comparison matrix must be complete and symmetric with a blank diagonal.")
    return matrix


def plot_comparisons(results, family_size, includes_baseline):
    bounds = [0, 0.001, 0.01, ALPHA, 0.10, 0.25, 0.50, 1]
    palette = ListedColormap([
        "#0b4265", "#116785", "#187788", "#b8cbd6", "#d1dfe7", "#e3ebf0", "#f1f5f8",
    ]).with_extremes(bad="#ffffff")
    norm = BoundaryNorm(bounds, palette.N, clip=True)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.2), sharey=True, facecolor="white")
    fig.subplots_adjust(left=0.13, right=0.986, bottom=0.34, top=0.80, wspace=0.16)
    fig.suptitle("McNemar Test", y=0.96, fontsize=20, weight="bold", color="#153248")
    total = int(results["Significant"].sum())
    fig.text(0.5, 0.895, f"{len(MODELS)} trained models  •  {len(results)} pairwise tests across three subsets"
             f"  •  {total} significant", ha="center", fontsize=11, color="#435565")
    for panel, (ax, (subset, title)) in enumerate(zip(axes, PANELS)):
        group = results[results["Companies"] == subset]
        matrix = comparison_matrix(group)
        image = ax.imshow(matrix, cmap=palette, norm=norm, interpolation="nearest")
        ax.set_title(f"{'ABC'[panel]}   {title}\n{group['Significant'].sum()} of {len(group)} significant",
                     loc="left", pad=10, fontsize=11, weight="bold", color="#153248")
        ax.set_xticks(range(len(MODELS)), LABELS, rotation=43, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(len(MODELS)), LABELS)
        ax.tick_params(axis="both", which="both", length=0, labelsize=9, pad=5)
        ax.tick_params(axis="y", labelleft=True)
        for spine in ax.spines.values():
            spine.set_visible(False)
        edges = np.arange(len(MODELS) + 1) - 0.5
        ax.set_xticks(edges, minor=True)
        ax.set_yticks(edges, minor=True)
        ax.grid(which="minor", color="white", linewidth=1)
        for (row, col), value in np.ndenumerate(matrix):
            if row != col:
                marked = value < ALPHA
                label = f"{value:.1e}".replace("e-0", "e-") if value < 0.001 else f"{value:.3f}"
                if label == "0.050" and value != ALPHA:
                    label = f"{value:.5f}"
                ax.text(col, row, label + ("*" if marked else ""), ha="center", va="center",
                        fontsize=7 if value < 0.001 else 8, color="white" if marked else "#18374b",
                        weight="bold" if marked else "normal")

    axes[0].set_ylabel("Row model", fontsize=10, labelpad=8)
    fig.text(0.56, 0.172, "Column model", ha="center", fontsize=10, color="#18374b")
    bar_ax = fig.add_axes([0.30, 0.115, 0.40, 0.022])
    bar = fig.colorbar(image, cax=bar_ax, orientation="horizontal", ticks=bounds)
    bar.set_ticklabels(["0", ".001", ".01", ".05", ".10", ".25", ".50", "1"])
    bar.ax.tick_params(labelsize=8, length=3)
    bar.outline.set_visible(False)
    bar.set_label("Holm-adjusted p-value", fontsize=9)
    family_note = f"Corrections use the original {family_size}-pair family per subset"
    if includes_baseline:
        family_note += " (including the majority baseline, omitted from the display)"
    fig.text(0.5, 0.021, f"* Holm-adjusted p < {ALPHA:.2f}  •  {family_note}.",
             ha="center", fontsize=9, color="#435565")
    fig.savefig(OUTPUT, dpi=300, facecolor="white")
    plt.close(fig)


def main():
    results, family_size, includes_baseline = load_comparisons()
    plot_comparisons(results, family_size, includes_baseline)
    print(f"Saved {OUTPUT}")
    print(f"Models: {', '.join(MODELS)}")
    print(f"Displayed: {len(results)} comparisons, {results['Significant'].sum()} significant "
          f"at Holm-adjusted p < {ALPHA:.2f}.")
    print(f"Original Holm correction: {family_size} pairs per subset"
          f"{', including the majority baseline' if includes_baseline else ''}.")
    for subset, title in PANELS:
        group = results[results["Companies"] == subset]
        significant = group[group["Significant"]]
        print(f"{title}: {len(significant)} of {len(group)} significant.")
        for a, b, a_count, b_count in significant[[*PAIR_COLUMNS, *COUNT_COLUMNS]].itertuples(index=False, name=None):
            direction = f"favors {a if a_count > b_count else b}" if a_count != b_count else "even"
            print(f"  {a} vs {b}: {direction} ({a_count} vs {b_count} uniquely correct, A vs B).")


if __name__ == "__main__":
    main()
