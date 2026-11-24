"""Held-out split-conformal percentile intervals."""

from dataclasses import dataclass
from math import ceil

import numpy as np


@dataclass(frozen=True)
class ResidualInterval:
    radius: float | None
    coverage: float
    calibration_count: int

    @classmethod
    def fit(
        cls, actual: np.ndarray, predicted: np.ndarray, coverage: float,
    ) -> "ResidualInterval":
        residuals = np.sort(np.abs(actual - predicted))
        rank = ceil((len(residuals) + 1) * coverage)
        radius = float(residuals[rank - 1]) if 1 <= rank <= len(residuals) else None
        return cls(radius, coverage, len(residuals))

    def bounds(self, predicted: float) -> tuple[float, float] | None:
        if self.radius is None:
            return None
        return max(0.0, predicted - self.radius), min(1.0, predicted + self.radius)
