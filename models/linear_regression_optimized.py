
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from src.transformers import CorrelationFilter, OutlierClipper


def create_optimized_linear_regression(
    scale=True,
    correlation_threshold=None,
    clipping=None
):

    steps = []

    # 1. Optional correlation-based feature reduction
    if correlation_threshold is not None:
        steps.append((
            "correlation",
            CorrelationFilter(
                threshold=correlation_threshold
            )
        ))

    # 2. Optional outlier clipping
    if clipping is not None:
        steps.append((
            "clipper",
            OutlierClipper(
                lower_quantile=clipping[0],
                upper_quantile=clipping[1]
            )
        ))

    # 3. Optional feature standardization
    if scale:
        steps.append((
            "scaler",
            StandardScaler()
        ))

    # 4. Linear Regression estimator
    steps.append((
        "model",
        LinearRegression()
    ))

    return Pipeline(steps)
