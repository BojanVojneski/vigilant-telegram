import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from embedding_model import bootstrap_f1_intervals, select_threshold
from model_comparison import write_comparison


class StageThreeTests(unittest.TestCase):
    def test_dev_threshold_selection_and_bootstrap_are_deterministic(self):
        labels = np.array([[1, 0], [1, 1], [0, 0], [0, 1]], dtype=np.int8)
        scores = np.array([[0.8, 0.1], [0.6, 0.7], [0.1, 0.2], [0.3, 0.8]])
        threshold, dev_score = select_threshold(labels, scores)
        self.assertGreater(threshold, 0)
        self.assertGreater(dev_score, 0)

        predictions = (scores >= threshold).astype(np.int8)
        first = bootstrap_f1_intervals(labels, predictions, resamples=100)
        second = bootstrap_f1_intervals(labels, predictions, resamples=100)
        self.assertEqual(first, second)
        self.assertLessEqual(first["Macro_F1_CI_2_5"], first["Macro_F1_CI_97_5"])

    def test_comparison_requires_and_combines_completed_models(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            baseline_dir = root / "baseline"
            stage2_dir = root / "stage2"
            stage3_dir = root / "stage3"
            for path in (baseline_dir, stage2_dir, stage3_dir):
                path.mkdir()
            pd.DataFrame(
                [
                    {"Metrika": "Makro_F1", "Vrednost": 0.42},
                    {"Metrika": "Mikro_F1", "Vrednost": 0.54},
                ]
            ).to_csv(baseline_dir / "test_metrici.csv", index=False)
            (baseline_dir / "model_info.json").write_text("{}", encoding="utf-8")
            (baseline_dir / "model.joblib").write_bytes(b"tfidf")
            pd.DataFrame(
                [
                    {"Metric": "Macro_F1", "CI_2_5": 0.39, "CI_97_5": 0.45},
                    {"Metric": "Micro_F1", "CI_2_5": 0.52, "CI_97_5": 0.56},
                ]
            ).to_csv(stage2_dir / "bootstrap_summary.csv", index=False)
            pd.DataFrame(
                [
                    {
                        "Model": "Sentence embeddings + OvR logistic regression",
                        "Macro_F1": 0.5,
                        "Macro_F1_CI_2_5": 0.47,
                        "Macro_F1_CI_97_5": 0.53,
                        "Micro_F1": 0.6,
                        "Micro_F1_CI_2_5": 0.57,
                        "Micro_F1_CI_97_5": 0.63,
                    }
                ]
            ).to_csv(stage3_dir / "embedding_test_metrics.csv", index=False)
            (stage3_dir / "embedding_info.json").write_text(
                json.dumps(
                    {
                        "training_seconds_including_train_dev_encoding_and_search": 100,
                        "encoder_parameter_size_mb_float32": 80,
                        "classifier_artifact_size_mb": 1,
                    }
                ),
                encoding="utf-8",
            )
            comparison = write_comparison(
                baseline_dir=baseline_dir,
                stage2_dir=stage2_dir,
                stage3_dir=stage3_dir,
            )
            self.assertEqual(len(comparison), 2)
            self.assertTrue(
                (stage3_dir / "final_model_comparison.md").is_file()
            )
            self.assertTrue(pd.isna(comparison.iloc[0]["Training_time_seconds"]))


if __name__ == "__main__":
    unittest.main()
