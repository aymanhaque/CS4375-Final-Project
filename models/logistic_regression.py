
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from src.transformers import (
    CorrelationFilter,
    OutlierClipper
)


# --------------------------------------------------
# 1. Create Logistic Regression model
# --------------------------------------------------

def create_logistic_regression(
    scale=False,
    correlation_threshold=None,
    clipping=None,
    C=1.0,
    class_weight=None,
    max_iter=5000,
    random_state=42
):

    steps = []

    # Optional correlation-based feature reduction
    if correlation_threshold is not None:

        steps.append((
            "correlation",
            CorrelationFilter(
                threshold=correlation_threshold
            )
        ))

    # Optional outlier clipping
    if clipping is not None:

        steps.append((
            "clipper",
            OutlierClipper(
                lower_quantile=clipping[0],
                upper_quantile=clipping[1]
            )
        ))

    # Optional feature standardization
    if scale:

        steps.append((
            "scaler",
            StandardScaler()
        ))

    # Logistic Regression classifier
    steps.append((
        "model",
        LogisticRegression(
            C=C,
            class_weight=class_weight,
            solver="lbfgs",
            max_iter=max_iter,
            random_state=random_state
        )
    ))

    return Pipeline(steps)
