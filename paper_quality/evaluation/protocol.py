"""Evaluate frozen models on unpublished-at-fit field/year cohorts."""

from collections import defaultdict
from dataclasses import asdict
from decimal import Decimal

import numpy as np

from paper_quality.config import Config
from paper_quality.data.schema import Dataset
from paper_quality.evaluation.metrics import EvaluationRows, summarize_metrics
from paper_quality.features.snapshots import Snapshot, index_citations, make_snapshot
from paper_quality.models.assessor import Assessor, fit_assessor
from paper_quality.models.pairwise import sample_pairs
from paper_quality.temporal.drift import out_of_vocabulary_rate
from paper_quality.temporal.splits import CohortSelection, held_out_cohorts


def _describe(selection: CohortSelection) -> dict:
    return {
        "publication_years": selection.years,
        "labels_before": selection.labels_before,
        "cohorts": len(selection.cohorts),
        "papers": sum(len(cohort.papers) for cohort in selection.cohorts),
        "excluded_cohorts": selection.excluded,
    }


def _compare(value: float | None, reference: float | None) -> float | None:
    return None if value is None or reference is None else value - reference


def _checkpoint_report(
    assessor: Assessor, dataset: Dataset, test: CohortSelection, age: int,
) -> dict:
    """Score available snapshots and omit years with no eligible papers at this checkpoint."""
    config, model = assessor.config, assessor.checkpoints[age]
    available_on = assessor.available_on
    citations = index_citations(dataset)
    by_year: dict[int, list[EvaluationRows]] = defaultdict(list)
    snapshots_by_year: dict[int, list[Snapshot]] = defaultdict(list)
    cohort_reports = []
    for index, cohort in enumerate(test.cohorts):
        snapshots = [make_snapshot(paper, citations.get(paper.id, ()), age, config.citation_weights)
                     for paper in cohort.papers]
        eligible = [i for i, snapshot in enumerate(snapshots) if snapshot.through >= available_on]
        if not eligible:
            continue
        snapshots = [snapshots[i] for i in eligible]
        targets = cohort.percentiles[eligible]
        features = model.encoder.transform(snapshots)
        predicted = model.predictor.predict(features)
        margins = model.ranker.margins(features)
        uncertainty = [
            model.uncertainty_for(snapshot, float(score))
            for snapshot, score in zip(snapshots, predicted, strict=True)
        ]
        bounds, reasons = zip(*uncertainty, strict=True)
        rng = np.random.default_rng([config.model.seed, index])
        pairs = sample_pairs(targets, config.model.max_pairs_per_cohort, rng)
        rows = EvaluationRows(targets, predicted, margins, pairs, bounds, reasons)
        by_year[cohort.year].append(rows)
        snapshots_by_year[cohort.year].extend(snapshots)
        cohort_reports.append({
            "year": cohort.year,
            "field": cohort.field,
            **summarize_metrics([rows]),
        })

    training_weights = [
        make_snapshot(paper, citations.get(paper.id, ()), age, config.citation_weights)
        .evidence.total_weight
        for cohort in assessor.training.cohorts for paper in cohort.papers
    ]
    training_citation_mean = float(np.mean(training_weights))
    nominal_coverage = model.interval.coverage
    warning_cutoff = Decimal(str(nominal_coverage)) - Decimal("0.10")
    by_year_reports = []
    for year, rows in sorted(by_year.items()):
        metrics = summarize_metrics(rows)
        snapshots = snapshots_by_year[year]
        weight_mean = float(np.mean([snapshot.evidence.total_weight for snapshot in snapshots]))
        year_report = {
            "year": year,
            **metrics,
            "nominal_coverage": nominal_coverage,
            "out_of_vocabulary_rate": out_of_vocabulary_rate(model.encoder.text, snapshots),
            "mean_weighted_citations": weight_mean,
            "mean_weighted_citations_change_from_training": weight_mean - training_citation_mean,
        }
        observed_coverage = metrics["interval_coverage"]
        if observed_coverage is not None and Decimal(str(observed_coverage)) < warning_cutoff:
            year_report["UNDERCOVERAGE_WARNING"] = True
        by_year_reports.append(year_report)
    if by_year_reports:
        reference = by_year_reports[0]
        tracked = ("percentile_mae", "cohort_macro_spearman", "cohort_macro_pair_accuracy",
                   "interval_coverage", "abstention_rate")
        for metrics in by_year_reports:
            metrics["change_from_first_test_year"] = {
                key: _compare(metrics[key], reference[key]) for key in tracked
            }
    return {
        "checkpoint_days": age,
        "interval_calibration": asdict(model.interval),
        "calibration_papers_by_field": dict(sorted(model.calibration_fields.items())),
        "training_mean_weighted_citations": training_citation_mean,
        "overall": summarize_metrics([rows for groups in by_year.values() for rows in groups]),
        "by_year": by_year_reports,
        "by_field_and_year": cohort_reports,
    }


def evaluate(dataset: Dataset, config: Config) -> dict:
    assessor = fit_assessor(dataset, config)
    test = held_out_cohorts(dataset, config.protocol)
    return {
        "config": asdict(config),
        "model_available_on": assessor.available_on,
        "training": _describe(assessor.training),
        "calibration": _describe(assessor.calibration),
        "test": _describe(test),
        "checkpoints": [
            _checkpoint_report(assessor, dataset, test, age) for age in config.model.checkpoints_days
        ],
    }


def backtest(dataset: Dataset, configs: list[Config]) -> dict:
    """Refit separate vintages using explicit, independently validated protocols."""
    ordered = sorted(configs, key=lambda config: config.protocol.test_years[0])
    test_starts = {config.protocol.test_years[0] for config in ordered}
    if len(ordered) < 2 or len(test_starts) != len(ordered):
        raise ValueError("Backtesting requires at least two distinct test start years")
    return {"vintages": [evaluate(dataset, config) for config in ordered]}
