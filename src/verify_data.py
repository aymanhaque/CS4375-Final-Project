
"""Verify that the saved datasets match the original train/test split."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"


def verify_dataset(name, expected, actual):
    """Compare the reconstructed dataset with the saved dataset."""
    print(f"\n{name} Dataset Verification")
    print("Expected shape:", expected.shape)
    print("Actual shape:", actual.shape)

    pd.testing.assert_frame_equal(
        expected,
        actual,
        check_dtype=False,
        check_exact=False,
        rtol=1e-12,
        atol=1e-15,
    )

    print("PASS: Dataset matches original split.")


def main():
    df = pd.read_csv(DATA_DIR / "taiwanese_bankruptcy_data.csv")
    df.columns = df.columns.str.strip()

    X = df.drop(columns=["Bankrupt?"])
    y = df["Bankrupt?"]

    constant_features = X.columns[X.nunique() == 1]
    X = X.drop(columns=constant_features)

    print("Constant features removed:")
    print(constant_features.tolist())

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.30,
        stratify=y,
        random_state=42,
    )

    expected_train = pd.concat(
        [y_train, X_train], axis=1
    ).reset_index(drop=True)

    expected_test = pd.concat(
        [y_test, X_test], axis=1
    ).reset_index(drop=True)

    actual_train = pd.read_csv(DATA_DIR / "train.csv")
    actual_test = pd.read_csv(DATA_DIR / "test.csv")

    verify_dataset("Training", expected_train, actual_train)
    verify_dataset("Testing", expected_test, actual_test)


if __name__ == "__main__":
    main()
