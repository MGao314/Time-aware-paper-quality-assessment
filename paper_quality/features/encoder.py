"""Fit a shared sparse representation on training snapshots only."""

from collections.abc import Sequence

from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer

from paper_quality.features.snapshots import Snapshot


class FeatureEncoder:
    def __init__(self) -> None:
        self.text = TfidfVectorizer(
            token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 2), sublinear_tf=True, max_features=12_000,
        )
        self.structured = DictVectorizer()

    def fit_transform(self, snapshots: Sequence[Snapshot]) -> csr_matrix:
        text = self.text.fit_transform([snapshot.text for snapshot in snapshots])
        structured = self.structured.fit_transform([snapshot.structured for snapshot in snapshots])
        return hstack((text, structured), format="csr")

    def transform(self, snapshots: Sequence[Snapshot]) -> csr_matrix:
        text = self.text.transform([snapshot.text for snapshot in snapshots])
        structured = self.structured.transform([snapshot.structured for snapshot in snapshots])
        return hstack((text, structured), format="csr")
