
"""Preprocessing transformers for financial features."""

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def classifier_pipeline(model, *, scale, correlation_threshold, clipping):
    """Apply optional preprocessing in the order used by the existing models."""
    steps = []
    if correlation_threshold is not None:
        steps.append(CorrelationFilter(threshold=correlation_threshold))
    if clipping is not None:
        steps.append(OutlierClipper(*clipping))
    if scale:
        steps.append(StandardScaler())
    return make_pipeline(*steps, model) if steps else model


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Remove features that are highly correlated with retained features."""

    def __init__(self, threshold=0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        correlation_matrix = X.corr().abs()

        self.features_to_keep_ = []
        self.features_to_drop_ = []

        for feature in X.columns:
            correlated = False

            for kept_feature in self.features_to_keep_:
                if correlation_matrix.loc[feature, kept_feature] > self.threshold:
                    correlated = True
                    break

            if correlated:
                self.features_to_drop_.append(feature)
            else:
                self.features_to_keep_.append(feature)

        return self

    def transform(self, X):
        return X.loc[:, self.features_to_keep_].copy()


class OutlierClipper(BaseEstimator, TransformerMixin):
    """Clip continuous features using training-data quantiles."""

    def __init__(self, lower_quantile=0.01, upper_quantile=0.99):
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def fit(self, X, y=None):
        # Exclude binary and constant features.
        self.continuous_features_ = X.columns[X.nunique() > 2].tolist()

        continuous = X[self.continuous_features_]

        self.lower_bounds_ = continuous.quantile(self.lower_quantile)
        self.upper_bounds_ = continuous.quantile(self.upper_quantile)

        return self

    def transform(self, X):
        X_clipped = X.copy()

        X_clipped[self.continuous_features_] = (
            X_clipped[self.continuous_features_].clip(
                lower=self.lower_bounds_,
                upper=self.upper_bounds_,
                axis=1,
            )
        )

        return X_clipped
