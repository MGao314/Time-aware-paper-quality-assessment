"""Regularized prediction of a future field-and-year percentile."""

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import Ridge


class EarlyPredictor:
    def __init__(self) -> None:
        self.model = Ridge(alpha=4.0, solver="lsqr")

    def fit(self, features: csr_matrix, targets: np.ndarray, weights: np.ndarray) -> None:
        self.model.fit(features, targets, sample_weight=weights)

    def predict(self, features: csr_matrix) -> np.ndarray:
        return np.clip(self.model.predict(features), 0.0, 1.0)
