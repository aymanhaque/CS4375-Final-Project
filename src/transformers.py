
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin


# --------------------------------------------------
# 1. Correlation-based feature reduction
# --------------------------------------------------

class CorrelationFilter(BaseEstimator, TransformerMixin):

    def __init__(self, threshold=0.95):

        self.threshold = threshold


    def fit(self, X, y=None):

        correlation_matrix = X.corr().abs()

        self.features_to_keep_ = []
        self.features_to_drop_ = []

        for feature in X.columns:

            if any(
                correlation_matrix.loc[feature, kept_feature]
                > self.threshold
                for kept_feature in self.features_to_keep_
            ):

                self.features_to_drop_.append(feature)

            else:

                self.features_to_keep_.append(feature)

        return self


    def transform(self, X):

        return X.loc[:, self.features_to_keep_].copy()



# --------------------------------------------------
# 2. Quantile-based outlier clipping
# --------------------------------------------------

class OutlierClipper(BaseEstimator, TransformerMixin):

    def __init__(
        self,
        lower_quantile=0.01,
        upper_quantile=0.99
    ):

        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile


    def fit(self, X, y=None):

        # Exclude binary features
        self.continuous_features_ = X.columns[
            X.nunique() > 2
        ].tolist()

        self.lower_bounds_ = X[
            self.continuous_features_
        ].quantile(self.lower_quantile)

        self.upper_bounds_ = X[
            self.continuous_features_
        ].quantile(self.upper_quantile)

        return self


    def transform(self, X):

        X_clipped = X.copy()

        X_clipped[self.continuous_features_] = (
            X_clipped[self.continuous_features_].clip(
                lower=self.lower_bounds_,
                upper=self.upper_bounds_,
                axis=1
            )
        )

        return X_clipped
