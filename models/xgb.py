from pathlib import Path
import sys

import pandas as pd
from xgboost import XGBClassifier

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.transformers import classifier_pipeline


class FoldWeightedXGBClassifier(XGBClassifier):
    """Derive the positive weight from the labels supplied to each fit."""

    def fit(self, X, y, **kwargs):
        labels = pd.Series(y)
        positives = int(labels.eq(1).sum())
        negatives = int(labels.eq(0).sum())
        if not positives or not negatives or positives + negatives != len(labels):
            raise ValueError("Fold weighting requires both binary classes.")
        configured_weight = self.scale_pos_weight
        self.scale_pos_weight = negatives / positives
        try:
            return super().fit(X, y, **kwargs)
        finally:
            self.scale_pos_weight = configured_weight


def create_xgb_classifier(
    *, n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
    colsample_bytree=0.8, reg_alpha=None, reg_lambda=None,
    scale_pos_weight="fold_ratio", scale=False, correlation_threshold=None,
    clipping=None,
):
    """Create an unfitted XGBoost model with the original training policy."""
    dynamic = scale_pos_weight == "fold_ratio"
    estimator = FoldWeightedXGBClassifier if dynamic else XGBClassifier
    model = estimator(
        objective="binary:logistic", tree_method="hist",
        n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate,
        subsample=subsample, colsample_bytree=colsample_bytree, reg_alpha=reg_alpha,
        reg_lambda=reg_lambda, scale_pos_weight=None if dynamic else scale_pos_weight,
        random_state=42,
    )
    return classifier_pipeline(
        model, scale=scale, correlation_threshold=correlation_threshold,
        clipping=clipping,
    )


def train_xgb_classifier(X_train: pd.DataFrame, y_train: pd.Series, **settings):
    return create_xgb_classifier(**settings).fit(X_train, y_train)


if __name__ == "__main__":
    train_path = Path(__file__).resolve().parents[1] / "data" / "train.csv"
    train = pd.read_csv(train_path)
    y_train = train.pop("Bankrupt?")
    train_xgb_classifier(train, y_train)
