"""Measure learning-curve performance on dev without using the test split."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import fbeta_score, precision_recall_fscore_support

from simple_ml import DEFAULT_DATA_DIR, DEFAULT_RESULTS_DIR, load_emotions, load_split
from stage2_common import ROOT, load_best_model_settings
from plot_style import BLUE, TEAL, apply_plot_style

apply_plot_style()

DEFAULT_OUTPUT_DIR = ROOT / "results" / "stage2"
FRACTIONS = (0.10, 0.25, 0.50, 0.75, 1.0)
REPEATS = 3


def _sample_indices(
    labels: np.ndarray,
    sample_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if sample_size >= len(labels):
        return np.arange(len(labels))
    reserved = set()
    for label_index in range(labels.shape[1]):
        positive = np.flatnonzero(labels[:, label_index] == 1)
        if not len(positive):
            raise ValueError(f"Training labels missing class index {label_index}")
        reserved.add(int(rng.choice(positive)))
    if len(reserved) > sample_size:
        raise ValueError(
            "Requested training fraction is too small to represent all labels"
        )
    remaining = np.array(sorted(set(range(len(labels))) - reserved), dtype=int)
    chosen = rng.choice(remaining, size=sample_size - len(reserved), replace=False)
    return np.concatenate([np.fromiter(reserved, dtype=int), chosen])


def run_learning_curve(
    data_dir: Path = DEFAULT_DATA_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> pd.DataFrame:
    from simple_ml import build_model

    emotions = load_emotions(data_dir)
    train = load_split(data_dir / "train.tsv", emotions)
    dev = load_split(data_dir / "dev.tsv", emotions)
    C, ngram_range, threshold = load_best_model_settings(results_dir)
    rows = []
    for fraction in FRACTIONS:
        repeats = 1 if fraction == 1 else REPEATS
        sample_size = max(1, round(len(train.texts) * fraction))
        for repetition in range(repeats):
            rng = np.random.default_rng(42 + repetition)
            indices = _sample_indices(train.labels, sample_size, rng)
            model = build_model(C, ngram_range)
            started = time.perf_counter()
            model.fit(
                [train.texts[index] for index in indices],
                train.labels[indices],
            )
            scores = model.predict_proba(dev.texts)
            predictions = scores >= threshold
            precision, recall, _, _ = precision_recall_fscore_support(
                dev.labels,
                predictions,
                average="macro",
                zero_division=0,
            )
            rows.append(
                {
                    "Train_fraction": fraction,
                    "Repetition": repetition + 1,
                    "Train_comments": len(indices),
                    "Dev_macro_precision": precision,
                    "Dev_macro_recall": recall,
                    "Dev_macro_F1": precision_recall_fscore_support(
                        dev.labels,
                        predictions,
                        average="macro",
                        zero_division=0,
                    )[2],
                    "Dev_macro_F0_5": fbeta_score(
                        dev.labels,
                        predictions,
                        beta=0.5,
                        average="macro",
                        zero_division=0,
                    ),
                    "Training_seconds": time.perf_counter() - started,
                }
            )
            print(
                f"{fraction:.0%} subset {repetition + 1}/{repeats}: "
                f"dev macro-F1={rows[-1]['Dev_macro_F1']:.3f}"
            )
    result = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_dir / "learning_curve_runs.csv", index=False)
    summary = (
        result.groupby("Train_fraction")
        .agg(
            Train_comments=("Train_comments", "max"),
            Repetitions=("Repetition", "count"),
            Mean_dev_macro_F1=("Dev_macro_F1", "mean"),
            Sd_dev_macro_F1=("Dev_macro_F1", "std"),
        )
        .reset_index()
    )
    summary["Sd_dev_macro_F1"] = summary["Sd_dev_macro_F1"].fillna(0)
    summary.to_csv(output_dir / "learning_curve.csv", index=False)

    x = summary["Train_fraction"].to_numpy() * 100
    mean = summary["Mean_dev_macro_F1"].to_numpy()
    spread = summary["Sd_dev_macro_F1"].to_numpy()
    fig, axis = plt.subplots(figsize=(8, 5))
    axis.plot(x, mean, marker="o", color=BLUE, label="Prosechen makro-F1")
    axis.fill_between(
        x,
        np.clip(mean - spread, 0, 1),
        np.clip(mean + spread, 0, 1),
        color=TEAL,
        alpha=0.2,
        label="±1 SD megju podprimerocite",
    )
    axis.set_xticks(x, [f"{value:g}%" for value in x])
    axis.set_ylim(0, 1)
    axis.set_xlabel("Udel od trenirachkite komentari")
    axis.set_ylabel("Makro-F1 na razvojniot skup")
    axis.set_title("Uchenje so povekje podatoci", loc="left")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(
        output_dir / "learning_curve.png",
        dpi=180,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)
    (output_dir / "learning_curve.md").write_text(
        """# Learning curve

Each subset uses the selected model's C, n-gram range, and decision threshold.
All scores are on dev; test was not used. Random subsets reserve at least one
training example for each emotion, then sample the remaining rows uniformly.
The 100% point has one unique training set, so its band is zero and should not
be read as an uncertainty estimate. Bands at other fractions show ±1 sample
standard deviation from three runs.
""",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    print(run_learning_curve(args.data_dir, args.results_dir, args.output_dir))


if __name__ == "__main__":
    main()
