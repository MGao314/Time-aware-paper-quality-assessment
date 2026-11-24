"""Whole-cohort temporal splits and fixed-horizon label eligibility."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
from scipy.stats import rankdata

from paper_quality.config import ProtocolConfig
from paper_quality.data.schema import Dataset, Paper


@dataclass(frozen=True)
class Cohort:
    field: str
    year: int
    papers: tuple[Paper, ...]
    percentiles: np.ndarray


@dataclass(frozen=True)
class CohortSelection:
    years: tuple[int, int]
    labels_before: date
    cohorts: tuple[Cohort, ...]
    excluded: tuple[dict, ...]

    def require_cohorts(self, role: str) -> "CohortSelection":
        if not self.cohorts:
            raise ValueError(
                f"No eligible {role} cohorts in {self.years} with labels before "
                f"{self.labels_before.isoformat()} ({self.excluded})"
            )
        return self


def select_cohorts(
    dataset: Dataset, years: tuple[int, int], labels_before: date, protocol: ProtocolConfig,
) -> CohortSelection:
    papers_by_cohort: dict[tuple[int, str], list[Paper]] = defaultdict(list)
    for paper in dataset.papers:
        year = paper.published_on.year
        if years[0] <= year <= years[1]:
            papers_by_cohort[year, paper.field].append(paper)
    outcomes = {outcome.paper_id: outcome for outcome in dataset.outcomes}
    horizon = timedelta(days=protocol.outcome_horizon_days)
    cohorts, excluded = [], []
    for (year, field), members in sorted(papers_by_cohort.items()):
        papers = tuple(sorted(members, key=lambda paper: paper.id))
        values = []
        for paper in papers:
            outcome = outcomes.get(paper.id)
            if outcome is None or outcome.observed_on >= labels_before:
                continue
            if outcome.observed_on - paper.published_on < horizon:
                raise ValueError(f"Outcome for {paper.id} was recorded before the configured horizon")
            values.append(outcome.value)
        if len(values) != len(papers) or len(papers) < protocol.minimum_cohort_size:
            excluded.append({
                "year": year,
                "field": field,
                "papers": len(papers),
                "unavailable_outcomes": len(papers) - len(values),
                "below_minimum_size": len(papers) < protocol.minimum_cohort_size,
            })
            continue
        percentiles = (rankdata(values, method="average") - 1) / (len(values) - 1)
        cohorts.append(Cohort(field, year, papers, percentiles))
    return CohortSelection(years, labels_before, tuple(cohorts), tuple(excluded))


def fitting_cohorts(dataset: Dataset, protocol: ProtocolConfig) -> tuple[CohortSelection, CohortSelection]:
    calibration_start = date(protocol.calibration_years[0], 1, 1)
    test_start = date(protocol.test_years[0], 1, 1)
    training = select_cohorts(dataset, protocol.training_years, calibration_start, protocol)
    calibration = select_cohorts(dataset, protocol.calibration_years, test_start, protocol)
    return training.require_cohorts("training"), calibration.require_cohorts("calibration")


def held_out_cohorts(dataset: Dataset, protocol: ProtocolConfig) -> CohortSelection:
    return select_cohorts(
        dataset, protocol.test_years, protocol.evaluation_as_of, protocol,
    ).require_cohorts("test")
