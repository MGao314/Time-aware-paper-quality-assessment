from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
from datetime import date, timedelta
from json import dumps
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix

from paper_quality.config import ProtocolConfig, load_config
from paper_quality.data.schema import Dataset, Outcome, Paper
from paper_quality.data.synthetic import generate_dataset
from paper_quality.errors import LeakageError
from paper_quality.evaluation import protocol as evaluation
from paper_quality.models.assessor import fit_assessor
from paper_quality.models.pairwise import PairwiseRanker
from paper_quality.temporal.splits import Cohort, CohortSelection, fitting_cohorts, held_out_cohorts


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


class TemporalBoundaryTests(TestCase):
    def test_legal_splits_are_accepted(self):
        protocol = ProtocolConfig(
            training_years=(2009, 2010), calibration_years=(2013, 2014), test_years=(2017, 2018),
            evaluation_as_of=date(2022, 1, 1), outcome_horizon_days=730, minimum_cohort_size=2,
        )
        dataset = generate_dataset(
            seed=42, first_year=2009, last_year=2018, papers_per_field_year=2,
            horizon_days=protocol.outcome_horizon_days,
        )

        train, calibration = fitting_cohorts(dataset, protocol)
        test = held_out_cohorts(dataset, protocol)

        for selection in (train, calibration, test):
            self.assertIsInstance(selection, CohortSelection)
        train_years = {cohort.year for cohort in train.cohorts}
        calibration_years = {cohort.year for cohort in calibration.cohorts}
        test_years = {cohort.year for cohort in test.cohorts}
        self.assertEqual(train_years, {2009, 2010})
        self.assertEqual(calibration_years, {2013, 2014})
        self.assertEqual(test_years, {2017, 2018})
        self.assertLess(max(train_years), min(calibration_years))
        self.assertLess(max(calibration_years), min(test_years))

    def test_label_horizon_cutoff_is_exclusive(self):
        cutoff = date(2021, 7, 1)
        protocol = ProtocolConfig(
            training_years=(2015, 2015), calibration_years=(2017, 2017), test_years=(2020, 2020),
            evaluation_as_of=cutoff, outcome_horizon_days=365, minimum_cohort_size=2,
        )
        horizon = timedelta(days=protocol.outcome_horizon_days)
        at_cutoff = Paper("at-cutoff", "Title", "", "cutoff", cutoff - horizon)
        before_cutoff = Paper("before-cutoff", "Title", "", "before", cutoff - horizon - timedelta(days=1))
        # Separate field-year cohorts isolate label eligibility from whole-cohort exclusion.
        before_peer = replace(before_cutoff, id="before-peer")
        cutoff_peer = replace(before_cutoff, id="cutoff-peer", field=at_cutoff.field)
        papers = (at_cutoff, before_cutoff, before_peer, cutoff_peer)
        outcomes = tuple(Outcome(paper.id, float(index), paper.published_on + horizon)
                         for index, paper in enumerate(papers))

        selection = held_out_cohorts(Dataset(papers, outcomes=outcomes), protocol)

        self.assertEqual(selection.labels_before, cutoff)
        selected = {paper.id for cohort in selection.cohorts for paper in cohort.papers}
        self.assertEqual(selected, {before_cutoff.id, before_peer.id})
        self.assertEqual([(row["field"], row["unavailable_outcomes"]) for row in selection.excluded],
                         [(at_cutoff.field, 1)])

    def test_backtest_training_windows_precede_each_vintage(self):
        earlier = load_config(CONFIG_DIR / "earlier.toml")
        later = load_config(CONFIG_DIR / "default.toml")
        dataset = generate_dataset(seed=42, papers_per_field_year=10)

        vintages = evaluation.backtest(dataset, [later, earlier])["vintages"]

        self.assertEqual(len(vintages), 2)
        for vintage, config in zip(vintages, (earlier, later), strict=True):
            with self.subTest(test_years=config.protocol.test_years):
                report_window = vintage["training"]["publication_years"]
                available_on = vintage["model_available_on"]
                self.assertEqual(report_window, config.protocol.training_years)
                self.assertEqual(vintage["test"]["publication_years"], config.protocol.test_years)
                self.assertEqual(available_on, date(config.protocol.test_years[0], 1, 1))
                self.assertLessEqual(date(report_window[1], 12, 31), available_on)
                self.assertLessEqual(vintage["training"]["labels_before"], available_on)

    def test_evaluation_excludes_checkpoints_before_model_availability(self):
        earlier = load_config(CONFIG_DIR / "earlier.toml")
        later = load_config(CONFIG_DIR / "default.toml")
        dataset = generate_dataset(seed=42, papers_per_field_year=10)
        later_vintage = fit_assessor(dataset, later)
        test_cohorts = held_out_cohorts(dataset, earlier.protocol).cohorts
        first_year = earlier.protocol.test_years[0]
        first_dates = [paper.published_on for cohort in test_cohorts if cohort.year == first_year
                       for paper in cohort.papers]
        later_years = {cohort.year for cohort in test_cohorts if cohort.year > first_year}
        self.assertLess(max(first_dates), later_vintage.available_on)
        self.assertTrue(later_years)

        # A single protocol aligns its model and test start. Use a real later vintage
        # at the fitting boundary to exercise evaluation's handling of a mismatch.
        with patch.object(evaluation, "fit_assessor", return_value=later_vintage):
            report = evaluation.evaluate(dataset, earlier)

        self.assertEqual(report["model_available_on"], later_vintage.available_on)
        publication = next(part for part in report["checkpoints"] if part["checkpoint_days"] == 0)
        rows = {row["year"]: row for row in publication["by_year"]}
        for year in sorted(later_years):
            self.assertGreater(rows[year]["released_scores"], 0)
        if first_year in rows:
            row = rows[first_year]
            self.assertIn(
                row.get("status"), {"rejected", "insufficient_evidence"},
                f"Year {first_year} has {row['papers']} evaluated papers and "
                f"{row['released_scores']} released scores at Day 0, before model availability "
                f"on {later_vintage.available_on}",
            )
            self.assertEqual(row.get("released_scores", 0), 0)

    def test_evaluation_model_availability_boundaries(self):
        config = load_config(CONFIG_DIR / "earlier.toml")
        dataset = generate_dataset(seed=42, papers_per_field_year=10)
        vintage = fit_assessor(dataset, load_config(CONFIG_DIR / "default.toml"))
        cohorts = held_out_cohorts(dataset, config.protocol).cohorts
        first_year, last_year = config.protocol.test_years
        first_publication = min(paper.published_on for cohort in cohorts for paper in cohort.papers)

        def evaluate_at(available_on):
            assessor = replace(vintage, available_on=available_on)
            score_batches = {age: [] for age in config.model.checkpoints_days}
            with ExitStack() as stack:
                stack.enter_context(patch.object(evaluation, "fit_assessor", return_value=assessor))
                for age, batches in score_batches.items():
                    predictor = assessor.checkpoints[age].predictor

                    def record_scores(features, predict=predictor.predict, batches=batches):
                        scores = predict(features)
                        batches.append(scores.copy())
                        return scores

                    stack.enter_context(patch.object(predictor, "predict", side_effect=record_scores))
                report = evaluation.evaluate(dataset, config)
            return report, score_batches

        # An available model supplies the unfiltered report and score reference.
        baseline, baseline_scores = evaluate_at(date(first_year - 1, 1, 1))
        cases = (
            ("all test cutoffs before availability", date(last_year + 2, 1, 1)),
            ("availability during the test window", vintage.available_on),
            ("all test cutoffs after availability", date(first_year, 1, 1)),
            ("first cutoff equals availability", first_publication),
        )
        for name, available_on in cases:
            with self.subTest(case=name):
                report, score_batches = evaluate_at(available_on)
                self.assertEqual(report["model_available_on"], available_on)
                for checkpoint in report["checkpoints"]:
                    age = checkpoint["checkpoint_days"]
                    expected_by_year = Counter()
                    expected_by_cohort = {}
                    expected_batches = []
                    for cohort, scores in zip(cohorts, baseline_scores[age], strict=True):
                        kept = [i for i, paper in enumerate(cohort.papers)
                                if paper.published_on + timedelta(days=age) >= available_on]
                        if kept:
                            expected_by_year[cohort.year] += len(kept)
                            expected_by_cohort[cohort.year, cohort.field] = len(kept)
                            expected_batches.append(scores[kept])

                    self.assertEqual({row["year"]: row["papers"] for row in checkpoint["by_year"]},
                                     expected_by_year)
                    self.assertEqual({(row["year"], row["field"]): row["papers"]
                                      for row in checkpoint["by_field_and_year"]}, expected_by_cohort)
                    self.assertEqual(checkpoint["overall"]["papers"], sum(expected_by_year.values()))
                    if not expected_batches:
                        self.assertEqual(checkpoint["overall"]["released_scores"], 0)
                    self.assertEqual(len(score_batches[age]), len(expected_batches))
                    for actual, expected in zip(score_batches[age], expected_batches, strict=True):
                        np.testing.assert_array_equal(actual, expected)

                if available_on <= first_publication:
                    expected_report = {**baseline, "model_available_on": available_on}
                    self.assertEqual(dumps(report, default=str).encode(),
                                     dumps(expected_report, default=str).encode())

    def test_pairwise_fit_requires_papers_in_the_cohort_year(self):
        first = Paper("first", "Title", "", "theory", date(2020, 1, 1))
        other_year = Paper("other-year", "Title", "", "theory", date(2021, 1, 1))
        bad_cohort = Cohort("theory", 2020, (first, other_year), np.array([0.0, 1.0]))
        good_cohort = replace(bad_cohort, papers=(first, replace(other_year, published_on=date(2020, 2, 1))))
        features = csr_matrix([[0.0], [1.0]])
        weights = np.ones(2)

        with self.assertRaisesRegex(LeakageError, "paper 'other-year' is outside preference cohort year 2020"):
            PairwiseRanker().fit(features, (bad_cohort,), weights, cap=1, seed=42)

        ranker = PairwiseRanker()
        ranker.fit(features, (good_cohort,), weights, cap=1, seed=42)
        self.assertIsNotNone(ranker.model)
