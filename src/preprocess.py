from pathlib import Path
import pandas as pd
import numpy as np

# Project directories
ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"


# --------------------------------------------------
# 1. Load original dataset
# --------------------------------------------------

df = pd.read_csv(DATA_DIR / "taiwanese_bankruptcy_data.csv")
df.columns = df.columns.str.strip()

target = "Bankrupt?"

# --------------------------------------------------
# 2. Inspect dataset
# --------------------------------------------------

print("\nDataset dimensions:")
print(df.shape)

print("\nNumber of examples:", df.shape[0])
print("Number of columns:", df.shape[1])
print("Number of input features:", df.shape[1] - 1)

print("\nFirst five examples:")
print(df.head())

print("\nColumn names:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes.value_counts())

# --------------------------------------------------
# 3. Check data quality
# --------------------------------------------------

print("\nTotal missing values:")
print(df.isnull().sum().sum())

print("\nColumns with missing values:")
missing = df.isnull().sum()
print(missing[missing > 0])

numeric_df = df.select_dtypes(include="number")

print("\nTotal infinite values:")
print(np.isinf(numeric_df).sum().sum())

print("\nDuplicate rows:")
print(df.duplicated().sum())

print("\nSummary statistics:")
print(df.describe().T)

# --------------------------------------------------
# 4. Inspect target variable
# --------------------------------------------------

print("\nUnique target values:")
print(df[target].unique())

print("\nClass distribution:")
print(df[target].value_counts())

print("\nClass percentages:")
print(df[target].value_counts(normalize=True) * 100)

# --------------------------------------------------
# 5. Load training dataset
# --------------------------------------------------

train_df = pd.read_csv(DATA_DIR / "train.csv")

X_train = train_df.drop(columns=[target])
y_train = train_df[target]

print("\nTraining dataset dimensions:")
print(train_df.shape)

print("\nTraining feature dimensions:")
print(X_train.shape)

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nTraining class percentages:")
print(y_train.value_counts(normalize=True) * 100)

# --------------------------------------------------
# 6. Verify constant feature removal (Net Income Flag)
# --------------------------------------------------

constant_features = X_train.columns[
    X_train.nunique() <= 1
].tolist()

print("\nRemaining constant features:")
print(constant_features)

# --------------------------------------------------
# 7. Analyze feature ranges
# --------------------------------------------------

feature_stats = X_train.describe().T

feature_stats["range"] = (
    feature_stats["max"] - feature_stats["min"]
)

print("\nTop 15 features with largest ranges:")

print(
    feature_stats[
        ["min", "max", "mean", "std", "range"]
    ].sort_values(
        by="range",
        ascending=False
    ).head(15).to_string()
)

# --------------------------------------------------
# 8. Analyze feature correlations (feature vs feature)
# --------------------------------------------------

correlation_matrix = X_train.corr().abs()

upper_triangle = correlation_matrix.where(
    np.triu(
        np.ones(correlation_matrix.shape),
        k=1
    ).astype(bool)
)

high_corr = upper_triangle.stack()
high_corr = high_corr[high_corr > 0.95]
high_corr = high_corr.sort_values(ascending=False)

print("\nTop 20 highly correlated feature pairs:")
print(high_corr.head(20).to_string())

print("\nTotal highly correlated feature pairs:")
print(len(high_corr))

# --------------------------------------------------
# 9. Analyze potential outliers
# --------------------------------------------------

Q1 = X_train.quantile(0.25)
Q3 = X_train.quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

outliers = (
    (X_train < lower_bound) |
    (X_train > upper_bound)
).sum()

outlier_percentages = (outliers / len(X_train)) * 100

# Exclude binary features and features with zero IQR
valid_features = (X_train.nunique() > 2) & (IQR > 0)
outlier_percentages = outlier_percentages[valid_features]

print("\nTop 15 features with highest outlier percentages:")

print(
    outlier_percentages.sort_values(
        ascending=False
    ).head(15).to_string()
)

# --------------------------------------------------
# 10. Analyze feature-to-target correlation (feature vs target)
# --------------------------------------------------

target_corr = X_train.corrwith(y_train)

# Sort by absolute correlation strength
target_corr = target_corr.sort_values(
    key=lambda x: x.abs(),
    ascending=False
)

print("\nTop 20 features correlated with bankruptcy:")
print(target_corr.head(20).to_string())

