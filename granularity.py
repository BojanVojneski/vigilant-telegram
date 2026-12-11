"""Evaluate the VerA test predictions at emotion and coarser label levels."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from simple_ml import DEFAULT_DATA_DIR, DEFAULT_RESULTS_DIR, predict_scores
from stage2_common import (
    ROOT,
    classification_metrics,
    collapse_labels,
    load_mapping,
    load_test_data,
)
from plot_style import BLUE, TEAL, apply_plot_style

apply_plot_style()

DEFAULT_OUTPUT_DIR = ROOT / "results" / "stage2"


def run_granularity(
    data_dir: Path = DEFAULT_DATA_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> pd.DataFrame:
    test, true_emotions, emotions = load_test_data(data_dir)
    scores, model_emotions, threshold = predict_scores(
        test["text"].astype(str).tolist(),
        results_dir / "model.joblib",
    )
    if model_emotions != emotions:
        raise ValueError("Saved model emotions do not match test labels")
    predicted_emotions = (scores >= threshold).astype("int8")

    ekman = load_mapping(data_dir / "ekman_mapping.json")
    sentiment = load_mapping(data_dir / "sentiment_mapping.json")
    true_ekman, ekman_names = collapse_labels(true_emotions, emotions, ekman)
    pred_ekman, _ = collapse_labels(predicted_emotions, emotions, ekman)
    true_sentiment, sentiment_names = collapse_labels(
        true_emotions,
        emotions,
        sentiment,
        include_neutral=True,
    )
    pred_sentiment, _ = collapse_labels(
        predicted_emotions,
        emotions,
        sentiment,
        include_neutral=True,
    )

    levels = [
        ("28 emocii", true_emotions, predicted_emotions, list(emotions)),
        ("6 Ekman kategorii", true_ekman, pred_ekman, ekman_names),
        ("4 sentiment grupi", true_sentiment, pred_sentiment, sentiment_names),
    ]
    rows = []
    per_level = []
    for level, truth, prediction, labels in levels:
        rows.append(
            {
                "Granularity": level,
                "Categories": len(labels),
                "Test_comments": len(test),
                "Comments_without_positive_category": int((truth.sum(axis=1) == 0).sum()),
                **classification_metrics(truth, prediction),
            }
        )
        metric_rows = []
        from sklearn.metrics import precision_recall_fscore_support

        precision, recall, f1, support = precision_recall_fscore_support(
            truth,
            prediction,
            average=None,
            zero_division=0,
        )
        for label, p, r, score, count in zip(
            labels, precision, recall, f1, support
        ):
            metric_rows.append(
                {
                    "Granularity": level,
                    "Category": label,
                    "Precision": p,
                    "Recall": r,
                    "F1": score,
                    "Positive_support": int(count),
                }
            )
        per_level.extend(metric_rows)

    summary = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_dir / "granularity_comparison.csv", index=False)
    pd.DataFrame(per_level).to_csv(
        output_dir / "granularity_by_category.csv",
        index=False,
    )
    fig, axis = plt.subplots(figsize=(8, 5))
    x = range(len(summary))
    axis.plot(x, summary["Macro_F1"], marker="o", color=BLUE, label="Makro-F1")
    axis.plot(x, summary["Micro_F1"], marker="o", color=TEAL, label="Mikro-F1")
    axis.set_xticks(x, summary["Granularity"])
    axis.set_ylim(0, 1)
    axis.set_ylabel("Rezultat na test-skupot")
    axis.set_title("Klasifikacija po nivo na detali", loc="left")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(
        output_dir / "granularity_comparison.png",
        dpi=180,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)
    (output_dir / "granularity_comparison.md").write_text(
        """# Granularity comparison

The same fixed model scores and the same threshold are evaluated after
collapsing true and predicted labels. The six Ekman classes exclude neutral,
because the supplied Ekman mapping has no neutral category; rows with only a
neutral label therefore have no positive Ekman category. Coarser scores may
increase because errors between sibling emotions disappear after remapping;
they are not directly interchangeable with the 28-label scores.
""",
        encoding="utf-8",
    )
    print(summary.to_string(index=False))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    run_granularity(args.data_dir, args.results_dir, args.output_dir)


if __name__ == "__main__":
    main()
