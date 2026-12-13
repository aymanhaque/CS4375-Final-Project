from xgboost import XGBClassifier
import pandas as pd
from pathlib import Path

def train_xgb_classifier(X_train: pd.DataFrame, y_train: pd.Series) -> XGBClassifier:
    """Fit an XGBoost classifier using the training labels to weight bankrupt cases."""
    model = XGBClassifier(
        objective="binary:logistic",
        tree_method="hist",
        n_estimators=300,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
        random_state=42,
    )
    return model.fit(X_train, y_train)


if __name__ == "__main__":
    train_path = Path(__file__).resolve().parents[1] / "data" / "train.csv"
    train = pd.read_csv(train_path)
    y_train = train.pop("Bankrupt?")
    train_xgb_classifier(train, y_train)
