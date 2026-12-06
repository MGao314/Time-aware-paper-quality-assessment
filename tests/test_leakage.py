"""Leakage definition for time-aware paper assessment.

1. FIELD-SIDE leakage

An early feature leaks when it uses a field outside the whitelist or depends
on a value unavailable by the checkpoint's evidence cutoff,
``Paper.published_on + age_days``. Real inputs need a timestamp or version
reference that establishes when the specific value became available.

The publication whitelist includes ``Paper.title``, ``Paper.abstract``,
``Paper.field``, ``Paper.id``, ``Paper.published_on``, ``Paper.context.as_of``,
``Paper.context.author_prior_publications``,
``Paper.context.venue_prior_field_share``, ``Paper.contributions[].id``,
``Paper.contributions[].kind`` and ``Paper.contributions[].description``.
Use publication versions of text and contributions, and derive fallback cues
from the eligible abstract. Context statistics must use records available by
``Paper.context.as_of``, which must be on or before ``Paper.published_on``.
Use identifiers for joins and attribution. Eligible derived features include
text TF-IDF and ``field``, ``abstract_length``, ``prior_publications``,
``prior_publications_missing``, ``venue_field_share``,
``venue_field_share_missing``, ``contribution_count`` and ``contribution:<kind>``.
Allowed kinds are ``conceptual``, ``proof``, ``method``, ``empirical``,
``resource`` and ``other``.

Day 0 admits publication records available through ``Paper.published_on``
and excludes every citation, including ``Citation.observed_on >=
Paper.published_on``. Citations before publication are invalid.

Boundary note: at Day 0 the excluded boundary is `Paper.published_on`
itself (`observed_on >= published_on` is excluded); at a citation update
the included boundary is the cutoff itself (`observed_on == cutoff` is
included). These two boundaries are different by design and must not be
unified.

At citation updates, allow ``Citation.paper_id``, ``Citation.citing_paper_id``,
``Citation.observed_on``, ``Citation.context``, ``Citation.function`` and
``Citation.contribution_id``. The observation date must fall within the
inclusive publication-to-cutoff window and cover the context, annotation and
attribution used. The update can derive ``weighted_citations``,
``citation:<function>``, ``max_attributed_weight``, ``mean_attributed_weight``
and ``unattributed_weight`` from those eligible citations.

Prohibited early inputs include ``Outcome.value``, ``Outcome.observed_on``
and joins to outcome records through ``Outcome.paper_id``. Future citations
(``Citation.observed_on > cutoff``), later citation annotations or
attributions, later versions of ``Paper.title``, ``Paper.abstract`` or
``Paper.contributions[]``, and ``author_prior_*`` or venue statistics that
incorporate records after ``Paper.context.as_of`` also leak. This includes any
feature derived from those inputs, such as ``citation_count_at_3y`` when the
three-year window extends past the checkpoint.

2. LABEL-SIDE leakage

Using an outcome before it has matured or been observed leaks. This applies
to citation counts, peer-review scores and derived signals such as
percentiles and preference labels.
A preference pair must be constructed from two papers assigned to the same
split. Constructing a pair with one paper in training and the other in
calibration or test leaks the held-out paper's outcome into the pair label.

For the paper linked by ``Outcome.paper_id`` and ``Paper.id``,
``Paper.published_on + outcome_horizon_days`` and
``Outcome.observed_on`` must both be strictly before the split's label cutoff.
The observation must be on or after the horizon. The cutoffs are the start of
calibration for training, the start of testing for calibration and
``evaluation_as_of`` for testing. Use ``Outcome.value`` in its assigned split
only. It is prohibited in early features even after the label matures.
For citation-derived endpoints, compute the outcome from citations whose
``Citation.observed_on`` is strictly after the prediction's evidence cutoff.

3. SPLIT leakage

Use ``Paper.published_on`` to assign publication years and ``Paper.field``
to form field-year cohorts. The latest training year must precede the earliest
calibration year, and the latest calibration year must precede the earliest
test year. Overlapping or reversed year ranges leak. An author, paper or
contribution assigned to more than one split also leaks. Track papers by
``Paper.id`` and contribution records by the pair ``Paper.id`` and
``Paper.contributions[].id``. Identifying the same contribution across papers
would require a cross-paper identifier. Checking author overlap requires
stable author IDs. The current schema stores only the historical author count
``Paper.context.author_prior_publications``.

Held-out inputs or labels influencing the fitted encoder, models or calibration
constitute split leakage. Fit preprocessing and models on training data and use
the designated calibration split for calibration. A model can serve a
checkpoint only when ``model_available_on <= evidence_through <= requested_as_of``.

In a backtest, each model vintage must be fitted only with data available
at its own cutoff. A vintage whose training window extends past its own
`model_available_on` leaks future information into its backtest results.
"""

from dataclasses import replace
from datetime import date
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock

from paper_quality.config import load_config
from paper_quality.data.schema import Paper
from paper_quality.data.synthetic import generate_dataset
from paper_quality.errors import LeakageError
from paper_quality.features.leakage import check_no_leakage
from paper_quality.features.snapshots import make_snapshot
from paper_quality.models import assessor as assessor_module


class SnapshotLeakageTests(TestCase):
    def test_snapshot_with_outcome_field_raises(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs/default.toml")
        paper = Paper("p", "A method", "An abstract.", "methods", date(2021, 1, 1))
        snapshot = make_snapshot(paper, (), 0, config.citation_weights)
        contaminated = replace(
            snapshot,
            structured={**snapshot.structured, "Outcome.value": 1.0},
            field_availability={"Outcome.value": date(2023, 1, 1)},
        )

        with self.assertRaisesRegex(LeakageError, r"Outcome\.value \(available on 2023-01-01\)"):
            check_no_leakage(contaminated, None)


def test_assessor_calls_check_no_leakage(monkeypatch):
    config = load_config(Path(__file__).resolve().parents[1] / "configs/default.toml")
    dataset = generate_dataset(seed=42, papers_per_field_year=10)
    assessor = assessor_module.fit_assessor(dataset, config)
    paper = next(
        paper for paper in dataset.papers
        if paper.published_on >= assessor.available_on and paper.id not in assessor.fitted_paper_ids
    )

    leakage_check = Mock(name="check_no_leakage")
    monkeypatch.setattr(assessor_module, "check_no_leakage", leakage_check)

    assessor.assess(paper, citations=(), as_of=paper.published_on)

    leakage_check.assert_called_once()
