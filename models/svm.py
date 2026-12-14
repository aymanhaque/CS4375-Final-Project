from pathlib import Path
import sys

import pandas as pd
from sklearn.svm import LinearSVC

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.transformers import classifier_pipeline


def create_linear_svm(
    *, C=1.0, penalty="l2", loss="squared_hinge", class_weight=None,
    scale=True, correlation_threshold=None, clipping=None,
):
    """Create an unfitted LinearSVC with the original settings by default."""
    model = LinearSVC(
        C=C, penalty=penalty, loss=loss, class_weight=class_weight,
        random_state=42, max_iter=1000, tol=0.0001,
    )
    return classifier_pipeline(
        model, scale=scale, correlation_threshold=correlation_threshold,
        clipping=clipping,
    )


def train_svm_classifier(X_train: pd.DataFrame, y_train: pd.Series, **settings):
    return create_linear_svm(**settings).fit(X_train, y_train)


if __name__ == "__main__":
    train_path = Path(__file__).resolve().parents[1] / "data" / "train.csv"
    train = pd.read_csv(train_path)
    y_train = train.pop("Bankrupt?")
    train_svm_classifier(train, y_train)

