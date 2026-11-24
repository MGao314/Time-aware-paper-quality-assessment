"""Metrics for point predictions, preferences, and selective interval coverage."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata

from paper_quality.models.pairwise import Pairs, PairwiseRanker


@dataclass(frozen=True)
class EvaluationRows:
    targets: np.ndarray
    predictions: np.ndarray
    margins: np.ndarray
    pairs: Pairs
    bounds: tuple[tuple[float, float] | None, ...]
    reasons: tuple[tuple[str, ...], ...]


def _mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if len(values) else None


def summarize_metrics(groups: list[EvaluationRows]) -> dict:
    errors, scored_errors, correlations = [], [], []
    pair_accuracies, pair_briers = [], []
    covered, widths, scored_covered = [], [], []
    reasons: Counter[str] = Counter()
    scored_count, pair_count = 0, 0
    for group in groups:
        errors.extend(np.abs(group.predictions - group.targets))
        for actual, predicted, bounds, row_reasons in zip(
            group.targets, group.predictions, group.bounds, group.reasons, strict=True,
        ):
            reasons.update(row_reasons)
            if bounds is not None:
                inside = bounds[0] <= actual <= bounds[1]
                covered.append(inside)
                widths.append(bounds[1] - bounds[0])
                if not row_reasons:
                    scored_covered.append(inside)
            if not row_reasons:
                scored_count += 1
                scored_errors.append(abs(actual - predicted))

        if np.ptp(group.targets) > 0 and np.ptp(group.predictions) > 0:
            corr = np.corrcoef(rankdata(group.targets), rankdata(group.predictions))[0, 1]
            correlations.append(corr)
        pairs = group.pairs
        pair_count += len(pairs.left)
        if len(pairs.left):
            probabilities = PairwiseRanker.preference_probability(
                group.margins[pairs.left], group.margins[pairs.right],
            )
            credit = np.where(probabilities == 0.5, 0.5, (probabilities > 0.5) == pairs.left_wins)
            pair_accuracies.append(float(np.mean(credit)))
            pair_briers.append(float(np.mean((probabilities - pairs.left_wins) ** 2)))

    return {
        "papers": len(errors),
        "cohorts": len(groups),
        "percentile_mae": _mean(errors),
        "cohort_macro_spearman": _mean(correlations),
        "spearman_cohorts": len(correlations),
        "preference_pairs": pair_count,
        "cohort_macro_pair_accuracy": _mean(pair_accuracies),
        "cohort_macro_pair_brier": _mean(pair_briers),
        "intervals": len(covered),
        "interval_coverage": _mean(covered),
        "interval_mean_width": _mean(widths),
        "released_scores": scored_count,
        "released_percentile_mae": _mean(scored_errors),
        "released_interval_coverage": _mean(scored_covered),
        "abstention_rate": 1 - scored_count / len(errors) if errors else None,
        "abstention_reasons": dict(sorted(reasons.items())),
    }
