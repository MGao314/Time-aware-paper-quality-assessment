from datetime import date, timedelta
import unittest

import numpy as np

from paper_quality.config import ProtocolConfig
from paper_quality.data.schema import Dataset, Outcome, Paper
from paper_quality.models.pairwise import PairwiseRanker, sample_pairs
from paper_quality.temporal.calibration import ResidualInterval
from paper_quality.temporal.drift import recency_weights
from paper_quality.temporal.splits import select_cohorts


class TemporalTests(unittest.TestCase):
    def setUp(self):
        self.protocol = ProtocolConfig((2010, 2010), (2013, 2013), (2016, 2016),
                                       date(2019, 1, 1), 365, 2)

    def test_cutoff_excludes_entire_unmatured_cohort_and_keeps_midrank_ties(self):
        published = date(2010, 6, 1)
        cutoff = date(2013, 1, 1)
        papers = tuple(Paper(f"{field}-{index}", "Title", "", field, published)
                       for field in ("complete", "incomplete") for index in range(3))
        outcomes = tuple(Outcome(
            paper.id, float(index % 3 == 2),
            cutoff if index == 5 else published + timedelta(days=365),
        ) for index, paper in enumerate(papers))
        result = select_cohorts(Dataset(papers, outcomes=outcomes), (2010, 2010), cutoff,
                                self.protocol)
        self.assertEqual([cohort.field for cohort in result.cohorts], ["complete"])
        np.testing.assert_array_equal(result.cohorts[0].percentiles, [0.25, 0.25, 1.0])
        self.assertEqual(result.excluded[0]["unavailable_outcomes"], 1)

    def test_outcome_before_horizon_is_invalid(self):
        published = date(2010, 2, 1)
        paper = Paper("p", "Title", "", "test", published)
        dataset = Dataset((paper,), outcomes=(Outcome(paper.id, 1, published),))
        with self.assertRaisesRegex(ValueError, "before the configured horizon"):
            select_cohorts(dataset, (2010, 2010), date(2013, 1, 1), self.protocol)

    def test_recency_weights_have_configured_half_life(self):
        weights = recency_weights(np.array([2008, 2012, 2016]), 4.0)
        self.assertAlmostEqual(weights.mean(), 1.0)
        self.assertAlmostEqual(weights[0] / weights[1], 0.5)
        self.assertAlmostEqual(weights[1] / weights[2], 0.5)

    def test_finite_sample_calibration_and_clipping(self):
        small = ResidualInterval.fit(np.array([0.4]), np.array([0.3]), 0.8)
        self.assertIsNone(small.bounds(0.5))
        interval = ResidualInterval.fit(np.array([0.1, 0.2, 0.4]), np.zeros(3), 0.75)
        self.assertEqual(interval.radius, 0.4)
        self.assertEqual(interval.bounds(0.1), (0, 0.5))
        self.assertEqual(interval.bounds(0.9), (0.5, 1))

    def test_pair_sampling_skips_ties_and_probability_is_antisymmetric(self):
        pairs = sample_pairs(np.array([0.5, 0.1, 0.5, 0.9]), 10, np.random.default_rng(3))
        self.assertEqual(list(zip(pairs.left, pairs.right, pairs.left_wins)), [
            (0, 1, True), (0, 3, False), (1, 2, False), (1, 3, False), (2, 3, False),
        ])
        sample = sample_pairs(np.arange(10_000), 20, np.random.default_rng(3))
        self.assertEqual(len(set(zip(sample.left, sample.right))), 20)
        self.assertTrue(np.all(sample.left < sample.right))
        scores = np.array([1.0, -1.0])
        forward = PairwiseRanker.preference_probability(scores, -scores)
        backward = PairwiseRanker.preference_probability(-scores, scores)
        np.testing.assert_allclose(forward + backward, 1)
