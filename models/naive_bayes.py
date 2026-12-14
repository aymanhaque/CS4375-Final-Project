
"""Gaussian Naive Bayes baseline models."""

from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


def create_naive_bayes(
    scale=False,
    var_smoothing=1e-9,
    priors=None,
):
    """Create Gaussian Naive Bayes with optional standardization."""
    model = GaussianNB(
        var_smoothing=var_smoothing,
        priors=priors,
    )

    if scale:
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", model),
        ])

    return model
