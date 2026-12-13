from pathlib import Path

import pandas as pd
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


def train_svm_classifier(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """Fit a linear SVM with feature scaling"""
    model = make_pipeline(
        StandardScaler(),
        LinearSVC(
            penalty='l2',
            loss='squared_hinge',
            class_weight=None,
            random_state=42,
            C=1.0,
            max_iter=1000,
            tol=0.0001
            ),
    )
    return model.fit(X_train, y_train)


if __name__ == "__main__":
    train_path = Path(__file__).resolve().parents[1] / "data" / "train.csv"
    train = pd.read_csv(train_path)
    y_train = train.pop("Bankrupt?")
    train_svm_classifier(train, y_train)

