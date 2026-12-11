"""Fit Platt calibration on half dev and select thresholds on the other half."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import fbeta_score, precision_recall_fscore_support

from simple_ml import (
    DEFAULT_DATA_DIR,
    DEFAULT_RESULTS_DIR,
    THRESHOLDS,
    load_emotions,
    load_split,
    predict_scores,
)
from stage2_common import ROOT, classification_metrics
from plot_style import BLUE, ORANGE, apply_plot_style

apply_plot_style()

DEFAULT_OUTPUT_DIR = ROOT / "results" / "stage2"
RANDOM_SEED = 42
MIN_CALIBRATION_SUPPORT = 10


def _select_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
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


def _calibration_bins(
    labels: np.ndarray,
    scores: np.ndarray,
    bins: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(scores, kind="stable")
    chunks = np.array_split(order, min(bins, len(order)))
    return (
        np.array([scores[chunk].mean() for chunk in chunks if len(chunk)]),
        np.array([labels[chunk].mean() for chunk in chunks if len(chunk)]),
    )


def run_calibration(
    data_dir: Path = DEFAULT_DATA_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    emotions = load_emotions(data_dir)
    dev = load_split(data_dir / "dev.tsv", emotions)
    test = load_split(data_dir / "test.tsv", emotions)
    dev_scores, model_emotions, _ = predict_scores(
        dev.texts,
        results_dir / "model.joblib",
    )
    test_scores, test_emotions, _ = predict_scores(
        test.texts,
        results_dir / "model.joblib",
    )
    if model_emotions != emotions or test_emotions != emotions:
        raise ValueError("Saved model emotions do not match dataset labels")

    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(len(dev.texts))
    calibration_indices = shuffled[: len(shuffled) // 2]
    threshold_indices = shuffled[len(shuffled) // 2 :]
    calibrated_dev = dev_scores.copy()
    calibrated_test = test_scores.copy()
    calibration_rows = []
    for label_index, emotion in enumerate(emotions):
        y_calibration = dev.labels[calibration_indices, label_index]
        positives = int(y_calibration.sum())
        negatives = int(len(y_calibration) - positives)
        fitted = positives >= MIN_CALIBRATION_SUPPORT and negatives >= MIN_CALIBRATION_SUPPORT
        if fitted:
            calibrator = LogisticRegression(max_iter=1000, random_state=seed)
            calibrator.fit(
                dev_scores[calibration_indices, label_index].reshape(-1, 1),
                y_calibration,
            )
            calibrated_dev[:, label_index] = calibrator.predict_proba(
                dev_scores[:, label_index].reshape(-1, 1)
            )[:, 1]
            calibrated_test[:, label_index] = calibrator.predict_proba(
                test_scores[:, label_index].reshape(-1, 1)
            )[:, 1]
        calibration_rows.append(
            {
                "Emotion": emotion,
                "Calibration_positive_support": positives,
                "Calibration_negative_support": negatives,
                "Calibrator": "Platt" if fitted else "Identity fallback (low support)",
            }
        )

    raw_dev = dev_scores[threshold_indices]
    raw_threshold = _select_threshold(dev.labels[threshold_indices], raw_dev)
    calibrated_threshold = _select_threshold(
        dev.labels[threshold_indices],
        calibrated_dev[threshold_indices],
    )
    variants = []
    for name, scores, threshold in (
        ("Raw scores", test_scores, raw_threshold),
        ("Platt-calibrated scores", calibrated_test, calibrated_threshold),
    ):
        row = classification_metrics(
            test.labels,
            (scores >= threshold).astype(np.int8),
        )
        row.update(
            {
                "Variant": name,
                "Threshold": threshold,
                "Threshold_selection": "Dev half not used for calibration",
            }
        )
        variants.append(row)
    comparison = pd.DataFrame(variants)
    calibrator_table = pd.DataFrame(calibration_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output_dir / "calibration_comparison.csv", index=False)
    calibrator_table.to_csv(output_dir / "calibration_by_emotion.csv", index=False)
    (output_dir / "calibration_info.json").write_text(
        json.dumps(
            {
                "method": "Per-emotion Platt scaling",
                "seed": seed,
                "development_comments": len(dev.texts),
                "calibration_comments": len(calibration_indices),
                "threshold_selection_comments": len(threshold_indices),
                "minimum_positive_and_negative_support": MIN_CALIBRATION_SUPPORT,
                "raw_threshold_selected_on_threshold_dev": raw_threshold,
                "calibrated_threshold_selected_on_threshold_dev": calibrated_threshold,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    selected_indices = np.argsort(dev.labels.sum(axis=0))[-5:][::-1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    for axis, scores, title, color in (
        (axes[0], test_scores, "Pred kalibracija", BLUE),
        (axes[1], calibrated_test, "Po Platt-kalibracija", ORANGE),
    ):
        axis.plot([0, 1], [0, 1], linestyle="--", color="#667085", label="Idealno")
        for label_index in selected_indices:
            predicted_mean, observed_rate = _calibration_bins(
                test.labels[:, label_index],
                scores[:, label_index],
            )
            axis.plot(
                predicted_mean,
                observed_rate,
                marker="o",
                markersize=3,
                color=color,
                alpha=0.72,
                label=emotions[label_index],
            )
        axis.set_title(title, loc="left")
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.set_xlabel("Prosechen model-skor")
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("Udel na pozitivni oznaki")
    axes[1].legend(title="Emocija", fontsize=8, frameon=False)
    fig.suptitle("Kalibracija na test-skup (dijagnostika)", x=0.08, ha="left")
    fig.tight_layout()
    fig.savefig(
        output_dir / "calibration_before_after.png",
        dpi=180,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)
    (output_dir / "calibration.md").write_text(
        """# Score calibration

Per-emotion Platt scaling is fitted on half the development data; the other
half selects thresholds by macro-F0.5. This reduces the data available for
threshold selection. Labels with fewer than 10 positives or negatives in the
calibration half use uncalibrated scores. The test split is used only for the
final before/after comparison and reliability curves; it does not select
calibrators or thresholds. Calibration does not guarantee that scores are
psychological probabilities.
""",
        encoding="utf-8",
    )
    print(comparison.to_string(index=False))
    print(
        f"Platt calibrators fitted: "
        f"{(calibrator_table['Calibrator'] == 'Platt').sum()}/{len(emotions)}"
    )
    return comparison, calibrator_table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    run_calibration(args.data_dir, args.results_dir, args.output_dir)


if __name__ == "__main__":
    main()
