from datetime import timedelta
from pathlib import Path
import unittest

from paper_quality.config import load_config
from paper_quality.data.synthetic import generate_dataset
from paper_quality.models.assessor import fit_assessor


ROOT = Path(__file__).resolve().parents[1]


class ModelAvailabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = load_config(ROOT / "configs/default.toml")
        dataset = generate_dataset(seed=42)
        cls.assessor = fit_assessor(dataset, config)
        available_on = cls.assessor.available_on
        unfitted_papers = [
            paper for paper in dataset.papers if paper.id not in cls.assessor.fitted_paper_ids
        ]
        cls.first_checkpoint_on, _, cls.earlier_paper = min(
            (paper.published_on + timedelta(days=age), paper.id, paper)
            for paper in unfitted_papers
            if paper.published_on < available_on
            for age in config.model.checkpoints_days
            if age >= (available_on - paper.published_on).days
        )
        cls.boundary_paper = next(
            paper for paper in unfitted_papers if paper.published_on == available_on
        )

    def test_rejects_request_before_model_available(self):
        paper = self.earlier_paper
        late = self.assessor.assess(paper, citations=[], as_of=self.first_checkpoint_on)
        model_available_on = late.model_available_on
        early_as_of = model_available_on - timedelta(days=1)
        self.assertLessEqual(paper.published_on, early_as_of)
        self.assertLess(model_available_on, late.evidence_through)

        # Even on availability day the selected checkpoint can still predate the model.
        rejection = f"^Model is available from {model_available_on.isoformat()}$"
        for as_of in (early_as_of, model_available_on):
            with self.subTest(as_of=as_of):
                with self.assertRaisesRegex(ValueError, rejection):
                    self.assessor.assess(paper, citations=[], as_of=as_of)

    def test_accepts_request_at_or_after_model_available(self):
        model_available_on = self.assessor.available_on
        requests = (
            (self.earlier_paper, self.first_checkpoint_on),
            (self.boundary_paper, model_available_on),
        )
        for paper, as_of in requests:
            with self.subTest(paper=paper.id, as_of=as_of):
                assessment = self.assessor.assess(paper, citations=[], as_of=as_of)
                self.assertEqual(assessment.model_available_on, model_available_on)
                self.assertEqual(assessment.evidence_through, as_of)
                self.assertGreaterEqual(assessment.evidence_through, model_available_on)
                self.assertIn(assessment.status, ("scored", "insufficient_evidence"))
                for reason in assessment.abstention_reasons:
                    self.assertFalse("model" in reason.lower() and "availab" in reason.lower())
                if assessment.status == "scored":
                    self.assertIsNotNone(assessment.score)
                else:
                    self.assertIsNone(assessment.score)
                    self.assertTrue(assessment.abstention_reasons)
