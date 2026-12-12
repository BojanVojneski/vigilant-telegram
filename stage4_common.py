"""Shared scoring helpers for hand-authored Stage 4 evaluation sets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from simple_ml import DEFAULT_RESULTS_DIR, predict_scores
from stage2_common import ROOT

DEFAULT_MODEL_PATH = DEFAULT_RESULTS_DIR / "model.joblib"
DEFAULT_OUTPUT_DIR = ROOT / "results" / "stage4"


def evaluate_single_label_set(
    input_path: Path,
    group_column: str,
    output_path: Path,
    summary_path: Path,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.read_csv(input_path, keep_default_na=False)
    required = {"text", "expected_emotion", group_column}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{input_path} is missing columns: {sorted(missing)}")
    if frame.empty or frame[list(required)].apply(
        lambda column: column.astype(str).str.strip().eq("").any()
    ).any():
        raise ValueError(f"{input_path} must contain non-empty labeled rows")

    scores, emotions, threshold = predict_scores(
        frame["text"].astype(str).tolist(),
        model_path,
    )
    emotion_index = {emotion: index for index, emotion in enumerate(emotions)}
    unknown = sorted(set(frame["expected_emotion"]) - set(emotion_index))
    if unknown:
        raise ValueError(f"Unknown expected emotions in {input_path}: {unknown}")

    target_indices = np.array(
        [emotion_index[emotion] for emotion in frame["expected_emotion"]],
        dtype=int,
    )
    target_scores = scores[np.arange(len(frame)), target_indices]
    top_indices = np.argmax(scores, axis=1)
    top_predictions = [emotions[index] for index in top_indices]
    ranks = 1 + np.sum(scores > target_scores[:, np.newaxis], axis=1)
    results = frame.copy()
    results["predicted_top1"] = top_predictions
    results["top1_correct"] = (
        results["predicted_top1"] == results["expected_emotion"]
    )
    results["expected_score"] = target_scores
    results["expected_above_threshold"] = target_scores >= threshold
    results["expected_rank"] = ranks
    results.to_csv(output_path, index=False)

    summary = (
        results.groupby(group_column, sort=True)
        .agg(
            Examples=("expected_emotion", "size"),
            Top1_accuracy=("top1_correct", "mean"),
            Expected_above_threshold_rate=("expected_above_threshold", "mean"),
            Mean_expected_rank=("expected_rank", "mean"),
        )
        .reset_index()
        .rename(columns={group_column: "Group"})
    )
    summary.to_csv(summary_path, index=False)
    return results, summary
