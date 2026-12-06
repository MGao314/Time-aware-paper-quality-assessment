import json
from math import fsum
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]


class ContractTests(unittest.TestCase):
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
