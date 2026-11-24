"""Recency weighting and observable feature drift."""

from collections.abc import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from paper_quality.features.snapshots import Snapshot


def recency_weights(years: np.ndarray, half_life_years: float) -> np.ndarray:
    # Bound the exponent to keep a positive weight for every observed cohort.
    relative_years = np.minimum(years.max() - years, half_life_years * 50)
    weights = np.exp2(-relative_years / half_life_years)
    return weights / weights.mean()


def out_of_vocabulary_rate(
    vectorizer: TfidfVectorizer, snapshots: Sequence[Snapshot],
) -> float | None:
    preprocess = vectorizer.build_preprocessor()
    tokenize = vectorizer.build_tokenizer()
    total, unknown = 0, 0
    for snapshot in snapshots:
        tokens = tokenize(preprocess(snapshot.text))
        total += len(tokens)
        unknown += sum(token not in vectorizer.vocabulary_ for token in tokens)
    return unknown / total if total else None
