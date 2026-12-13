
"""Optimized Gaussian Naive Bayes models."""

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from models.naive_bayes import create_naive_bayes
from src.transformers import CorrelationFilter, OutlierClipper


def create_optimized_naive_bayes(
    scale=True,
    correlation_threshold=None,
    clipping=None,
    var_smoothing=1e-9,
    priors=None,
):
    """Create Gaussian Naive Bayes with optional preprocessing."""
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

    model = create_naive_bayes(
        scale=False,
        var_smoothing=var_smoothing,
        priors=priors,
    )

    steps.append(("model", model))

    return Pipeline(steps)
