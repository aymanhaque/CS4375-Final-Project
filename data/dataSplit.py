from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# folder this script lives in (data/), so it runs from any working directory
DATA_DIR = Path(__file__).parent

df = pd.read_csv(DATA_DIR / "taiwanese_bankruptcy_data.csv")
df.columns = df.columns.str.strip()             # remove leading spaces from column names
y = df["Bankrupt?"]
X = df.drop(columns=["Bankrupt?"])
counts = X.nunique()
X = X.drop(columns=counts[counts == 1].index)   # drop constant columns (Net Income)
X_train: pd.DataFrame
X_test: pd.DataFrame
y_train: pd.Series
y_test: pd.Series

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42
)

for name, labels in [("Train", y_train), ("Test", y_test)]:
    print(f"{name}: {len(labels):,} rows, {labels.eq(1).sum()} bankrupt ({labels.eq(1).mean():.2%})")

pd.concat([y_train, X_train], axis=1).to_csv(DATA_DIR / "train.csv", index=False)
pd.concat([y_test, X_test], axis=1).to_csv(DATA_DIR / "test.csv", index=False)
