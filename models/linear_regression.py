import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


# --------------------------------------------------
# 1. Create linear regression model
# --------------------------------------------------

def create_linear_regression(scale=False):

    if scale:
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression())
        ])

    return LinearRegression()


# --------------------------------------------------
# 2. Convert regression scores to binary predictions
# --------------------------------------------------

def classify_scores(scores, threshold=0.5):

    return (np.asarray(scores) >= threshold).astype(int)