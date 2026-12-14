
"""Linear Regression models for bankruptcy prediction."""

import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from src.transformers import CorrelationFilter, OutlierClipper


def create_linear_regression(
    scale=False,
    correlation_threshold=None,
    clipping=None,
):
    """Create a Linear Regression model with optional preprocessing."""
    steps = []

    if correlation_threshold is not None:
        steps.append(("correlation", CorrelationFilter(
            threshold=correlation_threshold
        )))

    if clipping is not None:
        steps.append(("clipper", OutlierClipper(
            lower_quantile=clipping[0],
            upper_quantile=clipping[1],
        )))

    if scale:
        steps.append(("scaler", StandardScaler()))

    if not steps:
        return LinearRegression()

    steps.append(("model", LinearRegression()))

    return Pipeline(steps)


def classify_scores(scores, threshold=0.5):
    """Convert regression scores into binary predictions."""
    return (np.asarray(scores) >= threshold).astype(int)
