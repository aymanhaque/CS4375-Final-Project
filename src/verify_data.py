from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"


# --------------------------------------------------
# 1. Load original dataset
# --------------------------------------------------

df = pd.read_csv(
    DATA_DIR / "taiwanese_bankruptcy_data.csv"
)

df.columns = df.columns.str.strip()

target = "Bankrupt?"

X = df.drop(columns=[target])
y = df[target]


# --------------------------------------------------
# 2. Reproduce original constant feature removal
# --------------------------------------------------

constant_features = X.columns[
    X.nunique() == 1
]

X = X.drop(columns=constant_features)

print("Constant features removed:")
print(constant_features.tolist())


# --------------------------------------------------
# 3. Reproduce original train/test split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    stratify=y,
    random_state=42
)

expected_train = pd.concat(
    [y_train, X_train], axis=1
).reset_index(drop=True)

expected_test = pd.concat(
    [y_test, X_test], axis=1
).reset_index(drop=True)


# --------------------------------------------------
# 4. Load existing datasets
# --------------------------------------------------

actual_train = pd.read_csv(DATA_DIR / "train.csv")
actual_test = pd.read_csv(DATA_DIR / "test.csv")


# --------------------------------------------------
# 5. Verify dataset integrity
# --------------------------------------------------

def verify_dataset(name, expected, actual):

    print(f"\n{name} Dataset Verification")

    print("Expected shape:", expected.shape)
    print("Actual shape:", actual.shape)

    try:
        pd.testing.assert_frame_equal(
            expected,
            actual,
            check_dtype=False,
            check_exact=False,
            rtol=1e-12,
            atol=1e-15
        )

        print("PASS: Dataset matches original split.")

    except AssertionError as error:

        print("FAIL: Dataset differs from original split.")
        print(error)


verify_dataset(
    "Training",
    expected_train,
    actual_train
)

verify_dataset(
    "Testing",
    expected_test,
    actual_test
)