"""Compare sentence embeddings plus one-vs-rest logistic regression to VerA."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import fbeta_score, precision_recall_fscore_support
from sklearn.multiclass import OneVsRestClassifier

from simple_ml import (
    DEFAULT_DATA_DIR,
    RANDOM_SEED,
    THRESHOLDS,
    load_emotions,
    load_split,
)
from stage2_common import ROOT, classification_metrics

DEFAULT_OUTPUT_DIR = ROOT / "results" / "stage3"
ENCODER_ID = "sentence-transformers/all-MiniLM-L6-v2"
C_VALUES = (0.1, 1.0, 5.0)
BOOTSTRAP_RESAMPLES = 1000


def select_threshold(
    labels: np.ndarray,
    scores: np.ndarray,
) -> tuple[float, float]:
    if labels.shape != scores.shape or labels.ndim != 2:
        raise ValueError("Threshold labels and scores must be matching matrices")
    threshold_scores = [
        fbeta_score(
            labels,
            scores >= threshold,
            beta=0.5,
            average="macro",
            zero_division=0,
        )
        for threshold in THRESHOLDS
    ]
    index = int(np.argmax(threshold_scores))
    return THRESHOLDS[index], float(threshold_scores[index])


def bootstrap_f1_intervals(
    labels: np.ndarray,
    predictions: np.ndarray,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = RANDOM_SEED,
) -> dict[str, float]:
    if labels.shape != predictions.shape or labels.ndim != 2 or not len(labels):
        raise ValueError("Bootstrap inputs must be matching non-empty matrices")
    if resamples < 100:
        raise ValueError("Use at least 100 bootstrap resamples")

    rng = np.random.default_rng(seed)
    macro = np.empty(resamples)
    micro = np.empty(resamples)
    for index in range(resamples):
        sample = rng.integers(0, len(labels), size=len(labels))
        y_true = labels[sample].astype(bool)
        y_pred = predictions[sample].astype(bool)
        per_label = precision_recall_fscore_support(
            y_true,
            y_pred,
            average=None,
            zero_division=0,
        )[2]
        macro[index] = per_label.mean()
        micro[index] = precision_recall_fscore_support(
            y_true,
            y_pred,
            average="micro",
            zero_division=0,
        )[2]
    return {
        "Macro_F1_CI_2_5": float(np.quantile(macro, 0.025)),
        "Macro_F1_CI_97_5": float(np.quantile(macro, 0.975)),
        "Micro_F1_CI_2_5": float(np.quantile(micro, 0.025)),
        "Micro_F1_CI_97_5": float(np.quantile(micro, 0.975)),
    }


def _encode(encoder, texts: Sequence[str]) -> np.ndarray:
    vectors = encoder.encode(
        list(texts),
        batch_size=128,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=False,
    )
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != len(texts):
        raise ValueError("Sentence encoder returned an invalid embedding matrix")
    if not np.isfinite(vectors).all():
        raise ValueError("Sentence encoder returned non-finite embeddings")
    return vectors


def run_embedding_experiment(
    data_dir: Path = DEFAULT_DATA_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    from sentence_transformers import SentenceTransformer

    emotions = load_emotions(data_dir)
    train = load_split(data_dir / "train.tsv", emotions)
    dev = load_split(data_dir / "dev.tsv", emotions)
    test = load_split(data_dir / "test.tsv", emotions)
    encoder_load_started = time.perf_counter()
    encoder = SentenceTransformer(ENCODER_ID)
    encoder_load_seconds = time.perf_counter() - encoder_load_started
    training_started = time.perf_counter()
    train_vectors = _encode(encoder, train.texts)
    dev_vectors = _encode(encoder, dev.texts)
    encoder_size_mb = (
        sum(parameter.numel() * parameter.element_size() for parameter in encoder.parameters())
        / (1024**2)
    )

    best_model = None
    best_C = None
    best_threshold = None
    best_dev_f0_5 = -1.0
    selection_rows = []
    for C in C_VALUES:
        model = OneVsRestClassifier(
            LogisticRegression(
                C=C,
                max_iter=1000,
                random_state=RANDOM_SEED,
            )
        )
        model.fit(train_vectors, train.labels)
        dev_scores = model.predict_proba(dev_vectors)
        threshold, dev_f0_5 = select_threshold(dev.labels, dev_scores)
        selection_rows.append(
            {
                "C": C,
                "Threshold": threshold,
                "Dev_macro_F0_5": dev_f0_5,
            }
        )
        if dev_f0_5 > best_dev_f0_5:
            best_model = model
            best_C = C
            best_threshold = threshold
            best_dev_f0_5 = dev_f0_5
    if best_model is None or best_C is None or best_threshold is None:
        raise RuntimeError("Embedding model selection produced no candidate")

    training_seconds = time.perf_counter() - training_started
    # The test set is used only after C and the shared threshold are fixed.
    test_vectors = _encode(encoder, test.texts)
    test_scores = best_model.predict_proba(test_vectors)
    predictions = test_scores >= best_threshold
    metrics = classification_metrics(test.labels, predictions.astype(np.int8))
    intervals = bootstrap_f1_intervals(
        test.labels,
        predictions.astype(np.int8),
        resamples=resamples,
    )
    metrics_row = {
        "Model": "Sentence embeddings + OvR logistic regression",
        **metrics,
        **intervals,
        "Threshold": best_threshold,
    }
    per_emotion = pd.DataFrame(
        {
            "Emotion": emotions,
            "Positive_support": test.labels.sum(axis=0),
            "F1": precision_recall_fscore_support(
                test.labels,
                predictions,
                average=None,
                zero_division=0,
            )[2],
        }
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = output_dir / "embedding_classifier.joblib"
    joblib.dump(best_model, artifact_path)
    classifier_size_mb = artifact_path.stat().st_size / (1024**2)
    pd.DataFrame(selection_rows).to_csv(
        output_dir / "embedding_dev_selection.csv",
        index=False,
    )
    pd.DataFrame([metrics_row]).to_csv(
        output_dir / "embedding_test_metrics.csv",
        index=False,
    )
    per_emotion.to_csv(output_dir / "embedding_by_emotion.csv", index=False)
    (output_dir / "embedding_info.json").write_text(
        json.dumps(
            {
                "algorithm": "SentenceTransformer embeddings + OvR LogisticRegression",
                "encoder_id": ENCODER_ID,
                "selected_C": best_C,
                "threshold": best_threshold,
                "threshold_selection_metric": "development macro F0.5",
                "development_macro_F0_5": best_dev_f0_5,
                "training_seconds_including_train_dev_encoding_and_search": training_seconds,
                "encoder_load_seconds_including_possible_download": encoder_load_seconds,
                "encoder_parameter_size_mb_float32": encoder_size_mb,
                "classifier_artifact_size_mb": classifier_size_mb,
                "test_bootstrap_resamples": resamples,
                "random_seed": RANDOM_SEED,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(pd.DataFrame([metrics_row]).to_string(index=False))
    print(f"Training plus train/dev encoding time: {training_seconds:.1f} seconds")
    print(
        f"Approximate combined size: "
        f"{encoder_size_mb + classifier_size_mb:.1f} MB"
    )
    return pd.DataFrame([metrics_row]), per_emotion


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--bootstrap-resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    args = parser.parse_args()
    run_embedding_experiment(
        args.data_dir,
        args.output_dir,
        resamples=args.bootstrap_resamples,
    )


if __name__ == "__main__":
    main()
