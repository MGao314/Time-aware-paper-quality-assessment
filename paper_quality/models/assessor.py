"""Train and serve age-specific percentile and preference baselines."""

from collections import Counter
from dataclasses import dataclass
from datetime import date
from typing import Sequence

import numpy as np

from paper_quality.aggregation.contributions import ContributionSignal, check_contribution_reconciliation
from paper_quality.config import Config, UncertaintyConfig
from paper_quality.data.schema import Citation, Dataset, Paper
from paper_quality.features.encoder import FeatureEncoder
from paper_quality.features.leakage import check_no_leakage
from paper_quality.features.snapshots import Snapshot, index_citations, make_snapshot
from paper_quality.models.early import EarlyPredictor
from paper_quality.models.pairwise import PairwiseRanker
from paper_quality.temporal.calibration import ResidualInterval
from paper_quality.temporal.drift import recency_weights
from paper_quality.temporal.splits import CohortSelection, fitting_cohorts


@dataclass(frozen=True)
class Assessment:
    paper_id: str
    field: str
    cohort_year: int
    requested_as_of: date
    model_available_on: date
    checkpoint_days: int
    evidence_through: date
    status: str
    score: float | None
    interval: tuple[float, float] | None
    nominal_coverage: float
    abstention_reasons: tuple[str, ...]
    citation_function_counts: dict[str, int]
    weighted_citations: float
    contributions: tuple[ContributionSignal, ...]
    max_attributed_weight: float
    mean_attributed_weight: float
    unattributed_weight: float


@dataclass(frozen=True)
class CheckpointModel:
    encoder: FeatureEncoder
    predictor: EarlyPredictor
    ranker: PairwiseRanker
    interval: ResidualInterval
    training_fields: frozenset[str]
    calibration_fields: Counter[str]
    uncertainty: UncertaintyConfig

    def _support_reasons(self, snapshot: Snapshot) -> tuple[str, ...]:
        field = snapshot.paper.field
        reasons = []
        if snapshot.abstract_word_count < self.uncertainty.minimum_abstract_words:
            reasons.append("short_or_missing_abstract")
        if field not in self.training_fields:
            reasons.append("field_absent_from_training")
        if self.calibration_fields[field] < self.uncertainty.minimum_calibration_per_field:
            reasons.append("insufficient_field_calibration")
        return tuple(reasons)

    def uncertainty_for(
        self, snapshot: Snapshot, predicted: float,
    ) -> tuple[tuple[float, float] | None, tuple[str, ...]]:
        reasons = self._support_reasons(snapshot)
        if reasons:
            return None, reasons
        bounds = self.interval.bounds(predicted)
        if bounds is None:
            return None, ("insufficient_interval_calibration",)
        if bounds[1] - bounds[0] > self.uncertainty.max_interval_width:
            return bounds, ("interval_too_wide",)
        return bounds, ()


@dataclass(frozen=True)
class Assessor:
    config: Config
    available_on: date
    checkpoints: dict[int, CheckpointModel]
    training: CohortSelection
    calibration: CohortSelection
    fitted_paper_ids: frozenset[str]

    def assess(self, paper: Paper, citations: Sequence[Citation], as_of: date) -> Assessment:
        if as_of < paper.published_on:
            raise ValueError("Assessment date precedes publication")
        if paper.id in self.fitted_paper_ids:
            raise ValueError(f"{paper.id} was used to fit or calibrate this model")
        age = (as_of - paper.published_on).days
        checkpoint = max(day for day in self.checkpoints if day <= age)
        model = self.checkpoints[checkpoint]
        snapshot = make_snapshot(paper, citations, checkpoint, self.config.citation_weights)
        model_available_on = self.available_on
        if model_available_on > snapshot.through:
            raise ValueError(f"Model is available from {model_available_on.isoformat()}")
        check_no_leakage(snapshot, None)
        predicted = float(model.predictor.predict(model.encoder.transform([snapshot]))[0])
        bounds, reasons = model.uncertainty_for(snapshot, predicted)
        contributions = snapshot.contributions
        total_selected_weight = snapshot.evidence.total_weight
        assessment = Assessment(
            paper_id=paper.id,
            field=paper.field,
            cohort_year=paper.published_on.year,
            requested_as_of=as_of,
            model_available_on=model_available_on,
            checkpoint_days=checkpoint,
            evidence_through=snapshot.through,
            status="insufficient_evidence" if reasons else "scored",
            score=None if reasons else predicted,
            interval=bounds,
            nominal_coverage=model.interval.coverage,
            abstention_reasons=reasons,
            citation_function_counts=snapshot.evidence.function_counts,
            weighted_citations=total_selected_weight,
            contributions=contributions.items,
            max_attributed_weight=contributions.max_attributed_weight,
            mean_attributed_weight=contributions.mean_attributed_weight,
            unattributed_weight=contributions.unattributed_weight,
        )
        check_contribution_reconciliation(
            assessment.contributions, assessment.unattributed_weight, total_selected_weight,
        )
        return assessment


def fit_assessor(dataset: Dataset, config: Config) -> Assessor:
    training, calibration = fitting_cohorts(dataset, config.protocol)
    training_papers = [paper for cohort in training.cohorts for paper in cohort.papers]
    training_targets = np.concatenate([cohort.percentiles for cohort in training.cohorts])
    training_fields = frozenset(paper.field for paper in training_papers)
    weights = recency_weights(
        np.array([paper.published_on.year for paper in training_papers]),
        config.model.recency_half_life_years,
    )
    calibration_papers = [paper for cohort in calibration.cohorts for paper in cohort.papers]
    calibration_targets = np.concatenate([cohort.percentiles for cohort in calibration.cohorts])
    citations = index_citations(dataset)
    checkpoints = {}
    for age in config.model.checkpoints_days:
        train = [make_snapshot(paper, citations.get(paper.id, ()), age, config.citation_weights)
                 for paper in training_papers]
        calibrate = [make_snapshot(paper, citations.get(paper.id, ()), age, config.citation_weights)
                     for paper in calibration_papers]
        encoder, predictor, ranker = FeatureEncoder(), EarlyPredictor(), PairwiseRanker()
        train_features = encoder.fit_transform(train)
        predictor.fit(train_features, training_targets, weights)
        ranker.fit(train_features, training.cohorts, weights, config.model.max_pairs_per_cohort,
                   config.model.seed)
        calibration_fields = Counter(
            item.paper.field for item in calibrate
            if item.paper.field in training_fields
            and item.abstract_word_count >= config.uncertainty.minimum_abstract_words
        )
        eligible = np.array([
            calibration_fields[item.paper.field] >= config.uncertainty.minimum_calibration_per_field
            and item.abstract_word_count >= config.uncertainty.minimum_abstract_words
            for item in calibrate
        ])
        predicted = predictor.predict(encoder.transform(calibrate))
        interval = ResidualInterval.fit(
            calibration_targets[eligible], predicted[eligible], config.uncertainty.interval_coverage,
        )
        checkpoints[age] = CheckpointModel(
            encoder, predictor, ranker, interval, training_fields, calibration_fields,
            config.uncertainty,
        )
    fitted_ids = frozenset(paper.id for paper in (*training_papers, *calibration_papers))
    return Assessor(config, calibration.labels_before, checkpoints, training, calibration, fitted_ids)
