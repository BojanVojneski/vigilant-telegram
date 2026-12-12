"""Export the strongest positive TF-IDF coefficients for each emotion."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_style import BLUE, NAVY, apply_plot_style
from simple_ml import DEFAULT_RESULTS_DIR, load_emotions, load_split
from stage2_common import ROOT

DEFAULT_DATA_DIR = ROOT / "data" / "simplified"
DEFAULT_OUTPUT_DIR = ROOT / "results" / "stage4"
TOP_N = 10

apply_plot_style()


def extract_top_words(
    model_path: Path,
    emotions: list[str],
    top_n: int = TOP_N,
) -> pd.DataFrame:
    if top_n < 1:
        raise ValueError("top_n must be positive")
    artifact = joblib.load(model_path)
    if not isinstance(artifact, dict) or not {"model", "emotions"} <= set(artifact):
        raise ValueError(f"Invalid model artifact: {model_path}")
    model = artifact["model"]
    if artifact["emotions"] != emotions:
        raise ValueError("Model emotions do not match the dataset")
    try:
        vectorizer = model.named_steps["tfidf"]
        classifier = model.named_steps["classifier"]
        vocabulary = vectorizer.get_feature_names_out()
        estimators = classifier.estimators_
    except (AttributeError, KeyError) as exc:
        raise ValueError("Expected a TF-IDF + One-vs-Rest model pipeline") from exc
    if len(estimators) != len(emotions):
        raise ValueError("Classifier estimator count does not match emotion labels")

    rows = []
    for emotion, estimator in zip(emotions, estimators):
        coefficients = np.asarray(estimator.coef_).reshape(-1)
        if len(coefficients) != len(vocabulary):
            raise ValueError(f"Coefficient count does not match vocabulary for {emotion}")
        indices = np.argsort(coefficients)[-top_n:][::-1]
        for rank, feature_index in enumerate(indices, start=1):
            rows.append(
                {
                    "Emotion": emotion,
                    "Rank": rank,
                    "Token_or_ngram": vocabulary[feature_index],
                    "Coefficient": float(coefficients[feature_index]),
                }
            )
    return pd.DataFrame(rows)


def run_top_words(
    data_dir: Path = DEFAULT_DATA_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    top_n: int = TOP_N,
) -> pd.DataFrame:
    emotions = load_emotions(data_dir)
    train = load_split(data_dir / "train.tsv", emotions)
    rows = extract_top_words(results_dir / "model.joblib", emotions, top_n)
    support = pd.DataFrame(
        {
            "Emotion": emotions,
            "Train_positive_support": train.labels.sum(axis=0),
        }
    )
    rows = rows.merge(support, on="Emotion", validate="many_to_one")
    output_dir.mkdir(parents=True, exist_ok=True)
    rows.to_csv(output_dir / "top_words.csv", index=False)

    fig, axes = plt.subplots(7, 4, figsize=(18, 22), squeeze=False)
    for index, emotion in enumerate(emotions):
        axis = axes.flat[index]
        subset = rows[rows["Emotion"] == emotion].sort_values("Rank", ascending=False)
        axis.barh(
            subset["Token_or_ngram"],
            subset["Coefficient"],
            color=BLUE,
            edgecolor=NAVY,
            linewidth=0.25,
        )
        axis.set_title(emotion, loc="left", fontsize=10)
        axis.tick_params(axis="y", labelsize=7)
        axis.grid(axis="x", alpha=0.18)
    for axis in axes.flat[len(emotions) :]:
        axis.set_visible(False)
    fig.suptitle("Top TF-IDF coefficient terms by emotion", x=0.06, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(
        output_dir / "top_words_by_emotion.png",
        dpi=180,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)
    (output_dir / "top_words.md").write_text(
        """# Top words per emotion

These are the largest positive logistic-regression coefficients, not causal
explanations. Their influence depends on the token's TF-IDF value in the
specific comment. Names, rare terms, and punctuation-like features can reveal
shortcuts or dataset-specific associations and should be reviewed before
interpreting predictions.
""",
        encoding="utf-8",
    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--top-n", type=int, default=TOP_N)
    args = parser.parse_args()
    print(run_top_words(args.data_dir, args.results_dir, args.output_dir, args.top_n))


if __name__ == "__main__":
    main()
