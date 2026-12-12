"""
Preprocessing for the Taiwanese bankruptcy dataset.

How other scripts in src/ use this file:
    from preprocessing import load_data, split_data, make_scaler
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer, StandardScaler

DATA_PATH = "data/taiwanese_bankruptcy_data.csv"
TARGET = "Bankrupt?"
RANDOM_STATE = 42   # fixed seed so everyone gets the same split every time


def load_data(path=DATA_PATH):
    """Load the Taiwanese bankruptcy CSV and clean it.

    Cleaning steps:
    1. strip spaces from column names
    2. separate the target column from the features
    3. drop constant columns (Net Income Flag)

    Returns
    -------
    X : DataFrame, shape (6819, 94)
        Financial-ratio features.
    y : Series, shape (6819,)
        Labels: 1 = bankrupt, 0 = healthy.
    """    
    df = pd.read_csv(path)

    # 1. remove the spaces around every column name
    df.columns = df.columns.str.strip()

    # check: the target column must exist
    if TARGET not in df.columns:
        raise ValueError(f"Column {TARGET!r} not found in {path}")

    # check: labels must be only 0 and 1
    labels = set(df[TARGET].unique())
    if not labels.issubset({0, 1}):
        raise ValueError(f"Expected labels 0/1 in {TARGET!r}, found {sorted(labels)}")

    # 2. separate the target (what we predict) from the features (the clues)
    y = df[TARGET]
    X = df.drop(columns=[TARGET])

    # 3. drop columns that have the same value for every company (Net Income Flag)
    counts = X.nunique()
    constant_cols = counts[counts == 1].index
    X = X.drop(columns=constant_cols)

    return X, y


def split_data(X, y, test_size=0.3):
    """Split into train/test sets, keeping 3.2% bankrupt in both parts.

    Uses a stratified 70/30 split with a fixed seed (RANDOM_STATE), so it
    matches data/train.csv and data/test.csv.

    Stratified splits each class separately (takes 30% of healthy and 30% of bankrupt companies for test set)
    to guarantee both sets are around 3.2% bankrupt

    Returns
    -------
    X_train : DataFrame, shape (4773, 94)
    X_test  : DataFrame, shape (2046, 94)
    y_train : Series, shape (4773,)  -- 154 bankrupt
    y_test  : Series, shape (2046,)  -- 66 bankrupt
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
    )
    return X_train, X_test, y_train, y_test


def make_scaler(kind="quantile"):
    """Scaler for linear models (Logistic Regression, SVM, Naive Bayes).

    "quantile" replaces each value with its rank, so the 10-billion outliers
    can't dominate. "standard" is the usual scaler, kept for comparison.
    Tree models (Random Forest, XGBoost) don't need a scaler.
    """
    if kind == "quantile":
        return QuantileTransformer(output_distribution="normal", random_state=RANDOM_STATE)
    return StandardScaler()


# This part only runs when you run this file directly (python src/preprocessing.py),
# not when another file imports it. It's a quick self-test.
if __name__ == "__main__":
    X, y = load_data()
    print("X:", X.shape, " y:", y.shape)

    X_train, X_test, y_train, y_test = split_data(X, y)
    print("train:", X_train.shape, " test:", X_test.shape)
    print("bankrupt in train:", y_train.sum(), f"({y_train.mean():.1%})")
    print("bankrupt in test: ", y_test.sum(), f"({y_test.mean():.1%})")

    # fit the scaler on TRAINING data only, then apply it to both
    scaler = make_scaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("max before scaling:", X_train.values.max(), " after:", round(X_train_scaled.max(), 2))
