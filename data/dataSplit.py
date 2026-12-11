import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("taiwanese_bankruptcy_data.csv")
y = df["Bankrupt?"]
X = df.drop(columns=["Bankrupt?"])

X_train: pd.DataFrame
X_test: pd.DataFrame
y_train: pd.Series
y_test: pd.Series

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42
)

for name, labels in [("Train", y_train), ("Test", y_test)]:
    print(f"{name}: {len(labels):,} rows, {labels.eq(1).sum()} bankrupt ({labels.eq(1).mean():.2%})")

pd.concat([y_train, X_train], axis=1).to_csv("train.csv", index=False)
pd.concat([y_test, X_test], axis=1).to_csv("test.csv", index=False)
