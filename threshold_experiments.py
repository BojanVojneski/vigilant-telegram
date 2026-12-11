"""Compare shared, per-emotion, and balanced-model thresholds fairly."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import fbeta_score, precision_recall_fscore_support

from simple_ml import (
    DEFAULT_DATA_DIR,
    DEFAULT_RESULTS_DIR,
    THRESHOLDS,
    load_emotions,
    load_split,
    predict_scores,
)
from stage2_common import ROOT, classification_metrics, load_best_model_settings

DEFAULT_OUTPUT_DIR = ROOT / "results" / "stage2"
MINIMUM_DEV_SUPPORT = 30


def _per_emotion_thresholds(
    labels: np.ndarray,
    scores: np.ndarray,
    shared_threshold: float,
    minimum_support: int,
) -> tuple[np.ndarray, list[int]]:
    thresholds = np.full(labels.shape[1], shared_threshold, dtype=float)
    supports = labels.sum(axis=0).astype(int).tolist()
    for label_index, support in enumerate(supports):
        if support < minimum_support:
            continue
        threshold_scores = [
            fbeta_score(
                labels[:, label_index],
                scores[:, label_index] >= threshold,
                beta=0.5,
                zero_division=0,
            )
            for threshold in THRESHOLDS
        ]
        thresholds[label_index] = THRESHOLDS[int(np.argmax(threshold_scores))]
    return thresholds, supports


def _tune_shared_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    values = [
        fbeta_score(
            labels,
            scores >= threshold,
            beta=0.5,
            average="macro",
            zero_division=0,
        )
        for threshold in THRESHOLDS
    ]
    return THRESHOLDS[int(np.argmax(values))]


def _evaluate_variant(
    name: str,
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float | np.ndarray,
) -> dict[str, object]:
    predictions = scores >= threshold
    summary = classification_metrics(labels, predictions.astype(np.int8))
    summary["Variant"] = name
    summary["Threshold"] = (
        float(threshold) if np.isscalar(threshold) else "per-emotion"
    )
    return summary


def run_threshold_experiments(
    data_dir: Path = DEFAULT_DATA_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    minimum_support: int = MINIMUM_DEV_SUPPORT,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if minimum_support < 1:
        raise ValueError("Minimum support must be positive")
    from simple_ml import build_model

    emotions = load_emotions(data_dir)
    train = load_split(data_dir / "train.tsv", emotions)
    dev = load_split(data_dir / "dev.tsv", emotions)
    test = load_split(data_dir / "test.tsv", emotions)
    C, ngram_range, shared_threshold = load_best_model_settings(results_dir)
    saved_dev_scores, model_emotions, artifact_threshold = predict_scores(
        dev.texts,
        results_dir / "model.joblib",
    )
    saved_test_scores, test_emotions, _ = predict_scores(
        test.texts,
        results_dir / "model.joblib",
    )
    if model_emotions != emotions or test_emotions != emotions:
        raise ValueError("Saved model emotions do not match dataset labels")
    if artifact_threshold != shared_threshold:
        raise ValueError("Saved threshold does not match model metadata")

    per_label_thresholds, dev_support = _per_emotion_thresholds(
        dev.labels,
        saved_dev_scores,
        shared_threshold,
        minimum_support,
    )

    balanced = build_model(C, ngram_range, class_weight="balanced")
    balanced.fit(train.texts, train.labels)
    balanced_dev_scores = balanced.predict_proba(dev.texts)
    balanced_threshold = _tune_shared_threshold(dev.labels, balanced_dev_scores)
    balanced_test_scores = balanced.predict_proba(test.texts)

    # All choices are frozen from train/dev before these final test comparisons.
    variants = [
        _evaluate_variant(
            "Current shared threshold",
            test.labels,
            saved_test_scores,
            shared_threshold,
        ),
        _evaluate_variant(
            "Per-emotion thresholds (dev support fallback)",
            test.labels,
            saved_test_scores,
            per_label_thresholds,
        ),
        _evaluate_variant(
            "Balanced class weights (dev-tuned shared threshold)",
            test.labels,
            balanced_test_scores,
            balanced_threshold,
        ),
    ]
    comparison = pd.DataFrame(variants)
    threshold_table = pd.DataFrame(
        {
            "Emotion": emotions,
            "Dev_positive_support": dev_support,
            "Threshold": per_label_thresholds,
            "Used_shared_fallback": np.array(dev_support) < minimum_support,
        }
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output_dir / "threshold_experiments.csv", index=False)
    threshold_table.to_csv(output_dir / "per_emotion_thresholds.csv", index=False)
    (output_dir / "threshold_experiments.md").write_text(
        f"""# Threshold and class-weight experiments

The per-emotion threshold maximizes that label's F0.5 on dev. Labels with
fewer than {minimum_support} positive dev examples use the shared threshold
({shared_threshold:.3f}) to reduce threshold overfitting. The balanced
class-weight model uses the selected C and n-gram range; its shared threshold
is selected by macro-F0.5 on dev. Test was evaluated only after these rules
were fixed. The comparison is exploratory and does not make the test set
available for further tuning.
""",
        encoding="utf-8",
    )
    print(comparison.to_string(index=False))
    return comparison, threshold_table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--minimum-support", type=int, default=MINIMUM_DEV_SUPPORT)
    args = parser.parse_args()
    run_threshold_experiments(
        args.data_dir,
        args.results_dir,
        args.output_dir,
        args.minimum_support,
    )


if __name__ == "__main__":
    main()
