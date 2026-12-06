from datetime import date
import json
from math import fsum
from pathlib import Path
import subprocess
import sys
import unittest

from paper_quality.aggregation.contributions import summarize_contributions
from paper_quality.citation_quality.weighting import CitationEvidence, WeightedCitation
from paper_quality.data.schema import Contribution, Paper


ROOT = Path(__file__).resolve().parents[1]


class ContractTests(unittest.TestCase):
    def test_aggregation_reconciliation_fires(self):
        paper = Paper(
            "p", "A method", "An abstract.", "methods", date(2021, 1, 1),
            contributions=(Contribution("known", "method", "A method."),),
        )
        evidence = CitationEvidence((
            WeightedCitation("citing-paper", date(2021, 2, 1), "method", 1.1, "missing"),
        ))

        with self.assertRaisesRegex(ValueError, r"expected 1\.1, actual 0\.0"):
            summarize_contributions(paper, evidence)

    def test_demo_serializes_scored_and_abstained_assessments(self):
        report = json.loads(subprocess.check_output(
            [sys.executable, "-m", "paper_quality", "demo", "--papers-per-field-year", "10"],
            cwd=ROOT,
            text=True,
        ))
        required = {
            "paper_id", "field", "cohort_year", "requested_as_of", "model_available_on",
            "checkpoint_days", "evidence_through", "status", "score", "interval",
            "coverage", "abstain_reasons", "contributions", "weighted_citations",
            "unattributed_weight", "aggregation_method",
        }
        assessments = report["assessments"]
        self.assertEqual({item["status"] for item in assessments}, {"scored", "insufficient_evidence"})
        for item in assessments:
            with self.subTest(status=item["status"]):
                self.assertTrue(required <= item.keys(), f"Missing keys: {required - item.keys()}")
                scored = item["status"] == "scored"
                for key in ("score", "interval", "coverage"):
                    self.assertEqual(item[key] is not None, scored, key)
                self.assertEqual(bool(item["abstain_reasons"]), not scored)
                self.assertAlmostEqual(
                    fsum(row["weighted_citations"] for row in item["contributions"])
                    + item["unattributed_weight"],
                    item["weighted_citations"],
                    delta=1e-9,
                )
                self.assertIsInstance(item["aggregation_method"], str)
                self.assertTrue(item["aggregation_method"].strip())
