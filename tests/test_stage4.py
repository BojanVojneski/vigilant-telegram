import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from stage4_common import evaluate_single_label_set


class StageFourTests(unittest.TestCase):
    def test_single_label_evaluation_writes_expected_emotion_metrics(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_path = root / "items.csv"
            pd.DataFrame(
                [
                    {"text": "first", "expected_emotion": "joy", "category": "a"},
                    {
                        "text": "second",
                        "expected_emotion": "neutral",
                        "category": "a",
                    },
                ]
            ).to_csv(input_path, index=False)
            with patch(
                "stage4_common.predict_scores",
                return_value=(
                    np.array([[0.8, 0.1], [0.2, 0.4]]),
                    ["joy", "neutral"],
                    0.3,
                ),
            ):
                results, summary = evaluate_single_label_set(
                    input_path,
                    "category",
                    root / "results.csv",
                    root / "summary.csv",
                )

            self.assertEqual(results["predicted_top1"].tolist(), ["joy", "neutral"])
            self.assertEqual(results["expected_rank"].tolist(), [1, 1])
            self.assertEqual(len(summary), 1)
            self.assertEqual(summary.loc[0, "Examples"], 2)

    def test_single_label_evaluation_rejects_unknown_emotions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_path = root / "items.csv"
            pd.DataFrame(
                [
                    {
                        "text": "first",
                        "expected_emotion": "unknown",
                        "category": "a",
                    }
                ]
            ).to_csv(input_path, index=False)
            with patch(
                "stage4_common.predict_scores",
                return_value=(np.array([[0.8, 0.1]]), ["joy", "neutral"], 0.3),
            ):
                with self.assertRaisesRegex(ValueError, "Unknown expected emotions"):
                    evaluate_single_label_set(
                        input_path,
                        "category",
                        root / "results.csv",
                        root / "summary.csv",
                    )


if __name__ == "__main__":
    unittest.main()
