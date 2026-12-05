from dataclasses import replace
from datetime import timedelta
from pathlib import Path
import unittest
from unittest.mock import patch

from paper_quality.config import load_config
from paper_quality.data.schema import Citation
from paper_quality.data.synthetic import generate_dataset
from paper_quality.evaluation.metrics import summarize_metrics
from paper_quality.evaluation.protocol import backtest, evaluate
from paper_quality.models.assessor import fit_assessor


ROOT = Path(__file__).resolve().parents[1]


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config(ROOT / "configs/default.toml")
        cls.dataset = generate_dataset(papers_per_field_year=10)
        cls.assessor = fit_assessor(cls.dataset, cls.config)
        cls.paper = next(paper for paper in cls.dataset.papers
                         if paper.published_on.year == 2021 and paper.abstract and paper.contributions)

    def test_scores_update_at_checkpoints_and_allow_abstention(self):
        paper, assessor = self.paper, self.assessor
        later = paper.published_on + timedelta(days=180)
        citation = Citation(paper.id, "citing-paper", later, "We extend their method.",
                            contribution_id=paper.contributions[0].id)
        original = assessor.assess(paper, [citation], paper.published_on)
        before = assessor.assess(paper, [citation], later - timedelta(days=1))
        updated = assessor.assess(paper, [citation], later)
        self.assertEqual(original.checkpoint_days, 0)
        self.assertEqual(before.checkpoint_days, 0)
        self.assertEqual(before.weighted_citations, 0)
        self.assertEqual(updated.checkpoint_days, 180)
        self.assertEqual(updated.evidence_through, later)
        self.assertAlmostEqual(updated.contributions[0].weighted_citations, 1.6)
        self.assertAlmostEqual(updated.weighted_citations, 1.6)

        short = assessor.assess(replace(paper, abstract=""), [citation], later)
        self.assertEqual(short.status, "insufficient_evidence")
        self.assertIsNone(short.score)
        self.assertIn("short_or_missing_abstract", short.abstention_reasons)
        unseen = assessor.assess(replace(paper, field="unseen"), [citation], later)
        self.assertIn("field_absent_from_training", unseen.abstention_reasons)

        model = assessor.checkpoints[180]
        strict_model = replace(model, uncertainty=replace(model.uncertainty, max_interval_width=0.01))
        strict = replace(assessor, checkpoints={**assessor.checkpoints, 180: strict_model})
        abstained = strict.assess(paper, [citation], later)
        self.assertIn("interval_too_wide", abstained.abstention_reasons)
        self.assertIsNone(abstained.score)
        self.assertIsNotNone(abstained.interval)

    def test_training_and_calibration_ignore_test_inputs(self):
        paper = self.paper
        token = "holdoutexclusiveunik"
        dataset = replace(
            self.dataset,
            papers=tuple(replace(item, abstract=f"{item.abstract} {token}") if item == paper else item
                         for item in self.dataset.papers),
            outcomes=tuple(outcome for outcome in self.dataset.outcomes if outcome.paper_id != paper.id),
        )
        other = fit_assessor(dataset, self.config)
        original = self.assessor.assess(paper, (), paper.published_on)
        self.assertEqual(other.assess(paper, (), paper.published_on), original)
        for model in other.checkpoints.values():
            self.assertNotIn(token, model.encoder.text.vocabulary_)

        with self.assertRaisesRegex(ValueError, "precedes publication"):
            self.assessor.assess(paper, (), paper.published_on - timedelta(days=1))
        trained = self.assessor.training.cohorts[0].papers[0]
        with self.assertRaisesRegex(ValueError, "used to fit"):
            self.assessor.assess(trained, (), self.assessor.available_on)

    def test_backtest_and_year_drift_report(self):
        earlier = load_config(ROOT / "configs/earlier.toml")
        result = backtest(self.dataset, [self.config, earlier])
        self.assertEqual([report["model_available_on"].year for report in result["vintages"]],
                         [2020, 2021])
        report = result["vintages"][1]
        self.assertEqual(report, evaluate(self.dataset, self.config))
        self.assertEqual(report["test"]["cohorts"], 6)
        self.assertEqual([part["checkpoint_days"] for part in report["checkpoints"]], [0, 180, 365])
        for checkpoint in report["checkpoints"]:
            years = checkpoint["by_year"]
            self.assertEqual([row["year"] for row in years], [2021, 2022, 2023])
            self.assertEqual(years[0]["change_from_first_test_year"]["percentile_mae"], 0)
            self.assertAlmostEqual(
                years[-1]["change_from_first_test_year"]["percentile_mae"],
                years[-1]["percentile_mae"] - years[0]["percentile_mae"],
            )

    def test_scoring_requires_model_available_at_evidence_cutoff(self):
        paper = self.paper
        cutoff = paper.published_on
        later = replace(self.assessor, available_on=cutoff + timedelta(days=1))
        with self.assertRaisesRegex(ValueError, "Model is available from"):
            later.assess(paper, (), later.available_on)

        available = replace(self.assessor, available_on=cutoff)
        scored = available.assess(paper, (), cutoff)
        self.assertEqual(scored.model_available_on, scored.evidence_through)
        self.assertEqual(scored.status, "scored")

    def test_year_report_warns_when_coverage_is_over_ten_points_below_nominal(self):
        for coverage, expected in ((0.55, True), (0.75, False), (0.70, False)):
            with self.subTest(coverage=coverage):
                metrics = {**summarize_metrics([]), "interval_coverage": coverage}
                with patch("paper_quality.evaluation.protocol.summarize_metrics", return_value=metrics):
                    report = evaluate(self.dataset, self.config)
                for checkpoint in report["checkpoints"]:
                    for row in checkpoint["by_year"]:
                        self.assertEqual(row["nominal_coverage"], 0.80)
                        self.assertEqual(row["interval_coverage"], coverage)
                        if expected:
                            self.assertIs(row["UNDERCOVERAGE_WARNING"], True)
                        else:
                            self.assertNotIn("UNDERCOVERAGE_WARNING", row)

    def test_direct_scoring_citation_checkpoint_boundaries(self):
        paper = self.paper
        published = paper.published_on
        citations = [
            Citation(paper.id, f"citing-{age}", published + timedelta(days=age),
                     function="method", contribution_id=paper.contributions[0].id)
            for age in (0, 1, 180)
        ]
        baseline = self.assessor.assess(paper, (), published)
        for citation in citations[:2]:
            with self.subTest(observed_on=citation.observed_on):
                self.assertEqual(self.assessor.assess(paper, [citation], published), baseline)

        updated = self.assessor.assess(paper, citations[-1:], published + timedelta(days=180))
        self.assertEqual(updated.checkpoint_days, 180)
        self.assertEqual(updated.citation_function_counts, {"method": 1})
        self.assertAlmostEqual(updated.weighted_citations, 1.1)
