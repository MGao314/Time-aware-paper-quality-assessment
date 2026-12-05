from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from paper_quality.citation_quality.classifier import classify_context
from paper_quality.config import load_config
from paper_quality.data.io import load_dataset, save_dataset
from paper_quality.data.schema import Citation, Contribution, Dataset, Paper, PublicationContext
from paper_quality.data.synthetic import generate_dataset
from paper_quality.features.snapshots import index_citations, make_snapshot


ROOT = Path(__file__).resolve().parents[1]


class FeatureTests(unittest.TestCase):
    def test_classifier_order_and_unknown(self):
        cases = {
            "We extend the method discussed in this survey.": "deep_use",
            "We used their protocol for processing.": "method",
            "Our study confirms the main results.": "result",
            "Our survey lists other relevant sources.": "review_mention",
            "See also this prior work.": "background",
            "A few papers address the issue.": "unknown",
            "": "unknown",
        }
        for context, expected in cases.items():
            with self.subTest(context=context):
                self.assertEqual(classify_context(context), expected)

    def test_snapshot_cuts_off_future_and_aggregates_unique_citing_papers(self):
        published = date(2021, 4, 1)
        paper = Paper(
            "p", "A theorem", "A simple proof.", "theory", published, contributions=(
                Contribution("proof", "proof", "A simple proof."),
                Contribution("concept", "conceptual", "A unifying perspective."),
            ),
        )
        later = published + timedelta(days=190)
        citations = (
            Citation("p", "cite-a", published + timedelta(days=25), "Our survey includes this paper."),
            Citation("p", "cite-a", published + timedelta(days=27),
                     "We extend the proof.", contribution_id="proof"),
            Citation("p", "cite-b", published + timedelta(days=27),
                     "We extend the proof.", function="background"),
            Citation("p", "cite-c", later, function="method", contribution_id="concept"),
        )
        weights = load_config(ROOT / "configs/default.toml").citation_weights
        early = make_snapshot(paper, citations, 180, weights)
        late = make_snapshot(paper, citations, 365, weights)
        self.assertEqual(early.evidence.function_counts, {"background": 1, "deep_use": 1})
        self.assertEqual(late.evidence.function_counts, {"background": 1, "deep_use": 1, "method": 1})
        self.assertAlmostEqual(early.evidence.total_weight, 1.9)
        self.assertAlmostEqual(early.contributions.max_attributed_weight, 1.6)
        self.assertAlmostEqual(early.contributions.mean_attributed_weight, 0.8)
        self.assertAlmostEqual(early.contributions.unattributed_weight, 0.3)
        self.assertAlmostEqual(late.contributions.mean_attributed_weight, 1.35)

        day_zero = make_snapshot(paper, citations, 0, weights)
        for age in (0, 1):
            with self.subTest(age=age):
                added = Citation("p", f"new-{age}", published + timedelta(days=age),
                                 function="deep_use", contribution_id="proof")
                dataset = Dataset((paper,), (*citations, added))
                indexed = index_citations(dataset)[paper.id]
                self.assertEqual(make_snapshot(paper, indexed, 0, weights), day_zero)

    def test_abstract_surfaces_conceptual_and_proof_cues(self):
        paper = Paper(
            "p", "A theorem", "We provide a new perspective and a simpler proof.",
            "theory", date(2021, 2, 1),
        )
        weights = load_config(ROOT / "configs/default.toml").citation_weights
        snapshot = make_snapshot(paper, (), 0, weights)
        self.assertEqual(
            [(item.kind, item.source) for item in snapshot.contributions.items],
            [("conceptual", "abstract"), ("proof", "abstract")],
        )

    def test_schema_rejects_future_context_and_unknown_contribution(self):
        published = date(2021, 2, 1)
        with self.assertRaisesRegex(ValueError, "dated by publication"):
            Paper("p", "Title", "", "test", published,
                  context=PublicationContext(published + timedelta(days=1)))
        paper = Paper("p", "Title", "", "test", published)
        with self.assertRaisesRegex(ValueError, "Unknown contribution"):
            Dataset((paper,), (Citation("p", "other", published, contribution_id="missing"),))

    def test_deterministic_json_round_trip(self):
        dataset = generate_dataset(seed=4, first_year=2014, last_year=2015, papers_per_field_year=3)
        self.assertEqual(dataset, generate_dataset(4, 2014, 2015, 3))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "data.json"
            save_dataset(dataset, path)
            self.assertEqual(load_dataset(path), dataset)
