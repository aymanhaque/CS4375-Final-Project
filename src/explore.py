import pandas as pd
import os
import matplotlib.pyplot as plt

# load the csv
df = pd.read_csv("data/taiwanese_bankruptcy_data.csv")

# how biug is the table? (rows, cols)
print(df.shape)

# show first 5 rows
#print(df.head())

# look at exact names for first 5 cols
df.columns = df.columns.str.strip()
print(list(df.columns[:5]))

# the target: what we want to predict (1 = bankrupt, 0 = healthy)
y = df["Bankrupt?"]

# the features: every column except the target
X = df.drop(columns=["Bankrupt?"])

print(X.shape)

# how many companies are in each class?
print(y.value_counts())

# same thing, as fractions instead of counts
print(y.value_counts(normalize=True))
# missing values: count empty cells in the whole feature table
print(X.isna().sum().sum())

# duplicates: count rows that are exact copies of another row
print(df.duplicated().sum())

# how many different values does each column have?
counts = X.nunique()

# keep only the columns with exactly 1 distinct value (same in every row)
constant_cols = counts[counts == 1]
print(constant_cols)

# drop them from the features
X = X.drop(columns=constant_cols.index)
print(X.shape)

# summary stats (min, max, average, etc.) for every feature
# .T flips the table so each feature is a ROW (easier to read with 94 features)
summary = X.describe().T
print(summary)

# how many features have values bigger than 1?
print((summary["max"] > 1).sum())

# the 10 features with the largest maximum value
print(summary.sort_values("max").tail(24)[["min", "50%", "max"]])

# how many companies have a huge value in each of the 24 big features?
big_cols = summary[summary["max"] > 1].index
print((X[big_cols] > 1).sum().sort_values())

# names of the 70 features that are on the 0-1 scale
scaled_cols = summary[summary["max"] <= 1].index
print(len(scaled_cols))

# typical (median) value of each feature, separately for healthy (0) and bankrupt (1)
medians = df.groupby("Bankrupt?")[scaled_cols].median()

# for each feature: bankrupt median minus healthy median
diff = medians.loc[1] - medians.loc[0]

# the 10 features with the biggest difference (ignoring whether it's + or -)
top = diff.abs().sort_values(ascending=False).head(10).index
print(diff[top])

# make a folder to save figures in (no error if it already exists)
os.makedirs("results/figures", exist_ok=True)

# ---------- Figure 1: class balance ----------
counts = y.value_counts()

fig, ax = plt.subplots(figsize=(5, 4))
bars = ax.bar(["Healthy", "Bankrupt"], counts.values, color=["#257de0", "#f47230"])
ax.bar_label(bars)
ax.set_title("Class balance: only 3.2% of companies went bankrupt")
ax.set_ylabel("Number of companies")
fig.savefig("results/figures/class_balance.png", dpi=150, bbox_inches="tight")

# ---------- Figure 2: top features, bankrupt vs healthy ----------
features = [
    "Quick Assets/Total Assets",
    "Debt ratio %",
    "ROA(A) before interest and % after tax",
    "Working Capital to Total Assets",
]

fig, axes = plt.subplots(1, 4, figsize=(16, 4))

for ax, col in zip(axes, features):
    healthy = df[df["Bankrupt?"] == 0][col]
    bankrupt = df[df["Bankrupt?"] == 1][col]
    ax.boxplot([healthy, bankrupt], tick_labels=["Healthy", "Bankrupt"], showfliers=False)
    ax.set_title(col, fontsize=10)

fig.tight_layout()
fig.savefig("results/figures/feature_boxplots.png", dpi=150, bbox_inches="tight")