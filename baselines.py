"""Compare a neutral-majority baseline, VADER, and VerA at fair granularity."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from simple_ml import DEFAULT_DATA_DIR, DEFAULT_RESULTS_DIR, predict_scores
from stage2_common import (
    ROOT,
    classification_metrics,
    collapse_labels,
    load_mapping,
    load_test_data,
)

DEFAULT_OUTPUT_DIR = ROOT / "results" / "stage2"


def run_baselines(
    data_dir: Path = DEFAULT_DATA_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> pd.DataFrame:
    test, true_labels, emotions = load_test_data(data_dir)
    scores, model_emotions, threshold = predict_scores(
        test["text"].astype(str).tolist(),
        results_dir / "model.joblib",
    )
    if model_emotions != emotions:
        raise ValueError("Saved model emotions do not match test labels")
    model_predictions = (scores >= threshold).astype(np.int8)

    ekman = load_mapping(data_dir / "ekman_mapping.json")
    sentiment = load_mapping(data_dir / "sentiment_mapping.json")
    true_ekman, ekman_names = collapse_labels(true_labels, emotions, ekman)
    model_ekman, _ = collapse_labels(model_predictions, emotions, ekman)
    true_sentiment, sentiment_names = collapse_labels(
        true_labels,
        emotions,
        sentiment,
        include_neutral=True,
    )
    model_sentiment, _ = collapse_labels(
        model_predictions,
        emotions,
        sentiment,
        include_neutral=True,
    )
    if sentiment_names != ["positive", "negative", "ambiguous", "neutral"]:
        raise ValueError(f"Unexpected sentiment group order: {sentiment_names}")

    analyzer = SentimentIntensityAnalyzer()
    vader_labels = np.zeros_like(true_sentiment)
    sentiment_index = {name: index for index, name in enumerate(sentiment_names)}
    for row_index, text in enumerate(test["text"].astype(str)):
        compound = analyzer.polarity_scores(text)["compound"]
        group = "positive" if compound >= 0.05 else "negative" if compound <= -0.05 else "neutral"
        vader_labels[row_index, sentiment_index[group]] = 1

    neutral_index = emotions.index("neutral")
    majority = np.zeros_like(true_labels)
    majority[:, neutral_index] = 1
    rows = []
    comparisons = [
        ("Majority: neutral", "28 emocii", true_labels, majority),
        ("VerA TF-IDF", "28 emocii", true_labels, model_predictions),
        (
            "VerA TF-IDF",
            "6 Ekman kategorii (neutralna iskluchena)",
            true_ekman,
            model_ekman,
        ),
        ("Majority: neutral", "4 sentiment grupi", true_sentiment, np.eye(4, dtype=np.int8)[[sentiment_index["neutral"]] * len(test)]),
        ("VADER lexicon", "4 sentiment grupi", true_sentiment, vader_labels),
        ("VerA TF-IDF", "4 sentiment grupi", true_sentiment, model_sentiment),
    ]
    for name, level, truth, prediction in comparisons:
        rows.append(
            {
                "Baseline": name,
                "Granularity": level,
                "Test_comments": len(test),
                "Output_categories": truth.shape[1],
                **classification_metrics(truth, prediction),
            }
        )
    result = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_dir / "baseline_comparison.csv", index=False)
    (output_dir / "baseline_comparison.md").write_text(
        """# Baseline comparison

Metrics are calculated on the fixed GoEmotions test split. VADER is evaluated
only against the four sentiment groups; its three-way lexicon output is not
presented as a 28-emotion classifier. Ambiguous sentiment is not predicted by
VADER. The majority baseline always predicts neutral.

An improvement over VADER is evidence against this particular lexicon
baseline, not proof that all learned features are useful or that predictions
represent a writer's true emotion.
""",
        encoding="utf-8",
    )
    print(f"Baseline comparison saved: {output_dir / 'baseline_comparison.csv'}")
    print(result.to_string(index=False))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    run_baselines(args.data_dir, args.results_dir, args.output_dir)


if __name__ == "__main__":
    main()
