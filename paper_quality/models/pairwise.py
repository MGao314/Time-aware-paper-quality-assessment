"""Within-cohort pairwise logistic preference baseline."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit
from scipy.sparse import csr_matrix, vstack
from sklearn.linear_model import LogisticRegression

from paper_quality.errors import LeakageError
from paper_quality.temporal.splits import Cohort


@dataclass(frozen=True)
class Pairs:
    left: np.ndarray
    right: np.ndarray
    left_wins: np.ndarray


def sample_pairs(targets: np.ndarray, cap: int, rng: np.random.Generator) -> Pairs:
    """Sample from the upper triangle without allocating its full Cartesian product."""
    n = len(targets)
    offsets = np.concatenate(([0], np.cumsum(np.arange(n - 1, 0, -1, dtype=np.int64))))
    total = offsets[-1]
    positions = np.arange(total) if total <= cap else np.sort(rng.choice(total, cap, replace=False))
    left = np.searchsorted(offsets, positions, side="right") - 1
    right = left + 1 + positions - offsets[left]
    differences = targets[left] - targets[right]
    distinct = differences != 0
    return Pairs(left[distinct], right[distinct], differences[distinct] > 0)


class PairwiseRanker:
    def __init__(self) -> None:
        self.model: LogisticRegression | None = None

    def fit(
        self, features: csr_matrix, cohorts: tuple[Cohort, ...], row_weights: np.ndarray,
        cap: int, seed: int,
    ) -> None:
        rng = np.random.default_rng(seed)
        left, right, labels, weights = [], [], [], []
        offset = 0
        for cohort in cohorts:
            # Each publication year belongs to one split, so pairs must stay within this cohort.
            for paper in cohort.papers:
                if paper.published_on.year != cohort.year:
                    raise LeakageError(
                        "Paper.published_on", paper.published_on,
                        f"paper {paper.id!r} is outside preference cohort year {cohort.year}",
                    )
            pairs = sample_pairs(cohort.percentiles, cap, rng)
            count = len(pairs.left)
            if count:
                left.extend(pairs.left + offset)
                right.extend(pairs.right + offset)
                labels.extend(pairs.left_wins)
                weights.extend(np.full(count, row_weights[offset] / count))
            offset += len(cohort.papers)
        self.model = None
        if not labels:
            return
        differences = features[left] - features[right]
        labels = np.asarray(labels)
        weights = np.asarray(weights) / np.mean(weights)
        self.model = LogisticRegression(fit_intercept=False, solver="lbfgs", max_iter=500)
        self.model.fit(vstack((differences, -differences)),
                       np.concatenate((labels, ~labels)), sample_weight=np.tile(weights, 2))

    def margins(self, features: csr_matrix) -> np.ndarray:
        if self.model is None:
            return np.zeros(features.shape[0])
        return np.asarray(features @ self.model.coef_.ravel())

    @staticmethod
    def preference_probability(left: np.ndarray, right: np.ndarray) -> np.ndarray:
        return expit(left - right)
