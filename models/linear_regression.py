
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from src.transformers import CorrelationFilter, OutlierClipper


def create_linear_regression(
    scale=False,
    correlation_threshold=None,
    clipping=None
):

    steps = []

    # Optional correlation-based feature reduction
    if correlation_threshold is not None:

        steps.append((
            "correlation",
            CorrelationFilter(threshold=correlation_threshold)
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

    # Optional standardization
    if scale:

        steps.append(("scaler", StandardScaler()))

    # Preserve original unprocessed baseline
    if not steps:
        return LinearRegression()

    # Final estimator
    steps.append(("model", LinearRegression()))

    return Pipeline(steps)


def classify_scores(scores, threshold=0.5):

    return (np.asarray(scores) >= threshold).astype(int)

import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from src.transformers import CorrelationFilter, OutlierClipper


def create_linear_regression(
    scale=False,
    correlation_threshold=None,
    clipping=None
):

    steps = []

    # Optional correlation-based feature reduction
    if correlation_threshold is not None:

        steps.append((
            "correlation",
            CorrelationFilter(threshold=correlation_threshold)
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

    # Optional standardization
    if scale:

        steps.append(("scaler", StandardScaler()))

    # Preserve original unprocessed baseline
    if not steps:
        return LinearRegression()

    # Final estimator
    steps.append(("model", LinearRegression()))

    return Pipeline(steps)


def classify_scores(scores, threshold=0.5):

    return (np.asarray(scores) >= threshold).astype(int)

import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from src.transformers import CorrelationFilter, OutlierClipper


def create_linear_regression(
    scale=False,
    correlation_threshold=None,
    clipping=None
):

    steps = []

    # Optional correlation-based feature reduction
    if correlation_threshold is not None:

        steps.append((
            "correlation",
            CorrelationFilter(threshold=correlation_threshold)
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

    # Optional standardization
    if scale:

        steps.append(("scaler", StandardScaler()))

    # Preserve original unprocessed baseline
    if not steps:
        return LinearRegression()

    # Final estimator
    steps.append(("model", LinearRegression()))

    return Pipeline(steps)


def classify_scores(scores, threshold=0.5):

    return (np.asarray(scores) >= threshold).astype(int)
