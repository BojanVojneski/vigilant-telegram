"""Bootstrap confidence intervals for test metrics and per-emotion F1."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import fbeta_score, precision_recall_fscore_support

from simple_ml import DEFAULT_DATA_DIR, DEFAULT_RESULTS_DIR, predict_scores
from stage2_common import ROOT, load_test_data
from plot_style import BLUE, NAVY, apply_plot_style

apply_plot_style()

DEFAULT_OUTPUT_DIR = ROOT / "results" / "stage2"
DEFAULT_RESAMPLES = 1000
RANDOM_SEED = 42


def _scores_for_sample(
    true_labels: np.ndarray,
    predicted: np.ndarray,
) -> tuple[float, float, np.ndarray]:
    true_positive = np.logical_and(true_labels, predicted).sum(axis=0)
    false_positive = np.logical_and(~true_labels, predicted).sum(axis=0)
    false_negative = np.logical_and(true_labels, ~predicted).sum(axis=0)
    denominator = 2 * true_positive + false_positive + false_negative
    per_label = np.divide(
        2 * true_positive,
        denominator,
        out=np.zeros_like(true_positive, dtype=float),
        where=denominator > 0,
    )
    total_tp = int(true_positive.sum())
    total_fp = int(false_positive.sum())
    total_fn = int(false_negative.sum())
    micro_denominator = 2 * total_tp + total_fp + total_fn
    micro_f1 = (
        2 * total_tp / micro_denominator if micro_denominator else 0.0
    )
    return float(per_label.mean()), float(micro_f1), per_label


def run_bootstrap(
    data_dir: Path = DEFAULT_DATA_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if n_resamples < 100:
        raise ValueError("Use at least 100 bootstrap resamples")
    test, labels, emotions = load_test_data(data_dir)
    scores, model_emotions, threshold = predict_scores(
        test["text"].astype(str).tolist(),
        results_dir / "model.joblib",
    )
    if model_emotions != emotions:
        raise ValueError("Saved model emotions do not match test labels")
    predictions = scores >= threshold
    rng = np.random.default_rng(seed)
    macro_f1 = np.empty(n_resamples)
    micro_f1 = np.empty(n_resamples)
    per_emotion_f1 = np.empty((n_resamples, len(emotions)))
    for index in range(n_resamples):
        sample = rng.integers(0, len(labels), size=len(labels))
        macro_f1[index], micro_f1[index], per_emotion_f1[index] = (
            _scores_for_sample(labels[sample].astype(bool), predictions[sample])
        )

    point_macro, point_micro, point_per_emotion = _scores_for_sample(
        labels.astype(bool),
        predictions,
    )
    summary_rows = []
    for name, point, values in (
        ("Macro_F1", point_macro, macro_f1),
        ("Micro_F1", point_micro, micro_f1),
    ):
        lower, upper = np.quantile(values, [0.025, 0.975])
        summary_rows.append(
            {
                "Metric": name,
                "Estimate": point,
                "CI_2_5": lower,
                "CI_97_5": upper,
                "Test_comments": len(labels),
                "Bootstrap_resamples": n_resamples,
            }
        )
    summary = pd.DataFrame(summary_rows)
    per_emotion = pd.DataFrame(
        {
            "Emotion": emotions,
            "Positive_support": labels.sum(axis=0),
            "F1": point_per_emotion,
            "CI_2_5": np.quantile(per_emotion_f1, 0.025, axis=0),
            "CI_97_5": np.quantile(per_emotion_f1, 0.975, axis=0),
        }
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_dir / "bootstrap_summary.csv", index=False)
    per_emotion.to_csv(output_dir / "bootstrap_by_emotion.csv", index=False)

    ordered = per_emotion.sort_values("F1")
    positions = np.arange(len(ordered))
    lower_error = ordered["F1"].to_numpy() - ordered["CI_2_5"].to_numpy()
    upper_error = ordered["CI_97_5"].to_numpy() - ordered["F1"].to_numpy()
    fig, axis = plt.subplots(figsize=(9, 9))
    axis.errorbar(
        ordered["F1"],
        positions,
        xerr=np.vstack([lower_error, upper_error]),
        fmt="o",
        color=BLUE,
        ecolor=NAVY,
        capsize=2,
        markersize=4,
        linewidth=1.2,
    )
    axis.set_yticks(
        positions,
        [
            f"{emotion} (n={support})"
            for emotion, support in zip(
                ordered["Emotion"],
                ordered["Positive_support"],
            )
        ],
    )
    axis.set_xlim(0, 1)
    axis.set_xlabel("F1 i 95% bootstrap interval")
    axis.set_title("Neizvesnost na F1 po emocija", loc="left")
    axis.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(
        output_dir / "bootstrap_by_emotion.png",
        dpi=180,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)
    pd.DataFrame(
        {
            "Resample": np.arange(1, n_resamples + 1),
            "Macro_F1": macro_f1,
            "Micro_F1": micro_f1,
        }
    ).to_csv(output_dir / "bootstrap_draws.csv", index=False)
    (output_dir / "bootstrap_ci.md").write_text(
        """# Bootstrap confidence intervals

Rows are resampled with replacement, preserving each comment's full
multi-label vector. Intervals are percentile 95% intervals from 1,000
resamples (or the explicitly requested count). F1 for a label absent from a
bootstrap draw is assigned zero, matching the reported zero-division rule.
Rare labels therefore have wider and sometimes asymmetric intervals.
""",
        encoding="utf-8",
    )
    print(summary.to_string(index=False))
    return summary, per_emotion


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    args = parser.parse_args()
    run_bootstrap(
        args.data_dir,
        args.results_dir,
        args.output_dir,
        n_resamples=args.resamples,
    )


if __name__ == "__main__":
    main()
