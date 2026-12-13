from pathlib import Path

import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


def train_mlp_classifier(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """Fit a one-hidden-layer MLP with standard feature scaling."""
    model = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(16,),
            activation="relu",
            solver="adam",
            alpha=0.1,
            max_iter=500,
            tol=0.0005,
            random_state=42,
        ),
    )
    return model.fit(X_train, y_train)


if __name__ == "__main__":
    train_path = Path(__file__).resolve().parents[1] / "data" / "train.csv"
    train = pd.read_csv(train_path)
    y_train = train.pop("Bankrupt?")
    train_mlp_classifier(train, y_train)

    
