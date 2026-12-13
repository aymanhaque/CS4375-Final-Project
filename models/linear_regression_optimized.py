
"""Optimized Linear Regression model."""

from sklearn.pipeline import Pipeline

from models.linear_regression import create_linear_regression


def create_optimized_linear_regression(
    scale=True,
    correlation_threshold=None,
    clipping=None,
):
    """Create Linear Regression with optional preprocessing."""
    model = create_linear_regression(
        scale=scale,
        correlation_threshold=correlation_threshold,
        clipping=clipping,
    )

    if not isinstance(model, Pipeline):
        return Pipeline([("model", model)])

    return model
