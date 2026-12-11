import unittest

import numpy as np

from stage2_common import collapse_labels
from reliability import _balanced_agreement
from threshold_experiments import _per_emotion_thresholds


class StageTwoHelpersTests(unittest.TestCase):
    def test_collapsing_multilabels_keeps_multiple_groups_and_neutral(self):
        labels = np.array(
            [
                [1, 1, 0],
                [0, 0, 1],
            ],
            dtype=np.int8,
        )
        collapsed, names = collapse_labels(
            labels,
            ["joy", "anger", "neutral"],
            {
                "positive": ["joy"],
                "negative": ["anger"],
            },
            include_neutral=True,
        )
        self.assertEqual(names, ["positive", "negative", "neutral"])
        np.testing.assert_array_equal(
            collapsed,
            np.array([[1, 1, 0], [0, 0, 1]], dtype=np.int8),
        )

    def test_rare_emotion_uses_shared_threshold(self):
        labels = np.array(
            [
                [1, 0],
                [1, 0],
                [1, 1],
                [0, 0],
            ],
            dtype=np.int8,
        )
        scores = np.array(
            [
                [0.8, 0.3],
                [0.7, 0.2],
                [0.6, 0.9],
                [0.1, 0.1],
            ]
        )
        thresholds, support = _per_emotion_thresholds(
            labels,
            scores,
            shared_threshold=0.25,
            minimum_support=2,
        )
        self.assertEqual(support, [3, 1])
        self.assertNotEqual(thresholds[0], 0.25)
        self.assertEqual(thresholds[1], 0.25)

    def test_balanced_agreement_is_not_dominated_by_majority_class(self):
        reference = np.array([0, 0, 0, 0, 1, 1], dtype=bool)
        observed = np.array([0, 0, 0, 1, 0, 1], dtype=bool)
        self.assertAlmostEqual(_balanced_agreement(reference, observed), 0.625)
        self.assertTrue(np.isnan(_balanced_agreement(reference[:4], observed[:4])))


if __name__ == "__main__":
    unittest.main()
