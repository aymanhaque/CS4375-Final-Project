from pathlib import Path
import sys

import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.transformers import classifier_pipeline


class BalancedMLPClassifier(MLPClassifier):
    """Compute sample weights anew on each training partition."""

    def fit(self, X, y, sample_weight=None):
        if sample_weight is not None:
            raise ValueError("Supply either balanced weighting or explicit sample weights.")
        return super().fit(X, y, sample_weight=compute_sample_weight("balanced", y))


def create_mlp(
    *, hidden_layer_sizes=(16,), activation="relu", alpha=0.1,
    learning_rate_init=0.001, balanced=False, scale=True,
    correlation_threshold=None, clipping=None,
):
    """Create an unfitted MLP with the original settings by default."""
    estimator = BalancedMLPClassifier if balanced else MLPClassifier
    model = estimator(
        hidden_layer_sizes=tuple(hidden_layer_sizes),
        activation=activation,
        solver="adam",
        alpha=alpha,
        learning_rate_init=learning_rate_init,
        max_iter=500,
        tol=0.0005,
        random_state=42,
    )
    return classifier_pipeline(
        model, scale=scale, correlation_threshold=correlation_threshold,
        clipping=clipping,
    )


def train_mlp_classifier(
    X_train: pd.DataFrame, y_train: pd.Series, **settings
):
    """Fit the MLP, with optional weights computed from training labels."""
    return create_mlp(**settings).fit(X_train, y_train)


if __name__ == "__main__":
    train_path = Path(__file__).resolve().parents[1] / "data" / "train.csv"
    train = pd.read_csv(train_path)
    y_train = train.pop("Bankrupt?")
    train_mlp_classifier(train, y_train)

    
