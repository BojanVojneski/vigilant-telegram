"""Shared data and metric helpers for Stage 2 evaluation scripts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from simple_ml import DEFAULT_DATA_DIR, DEFAULT_RESULTS_DIR, build_model, load_emotions

ROOT = Path(__file__).resolve().parent
RANDOM_SEED = 42


def load_mapping(path: Path) -> dict[str, list[str]]:
    mapping = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError(f"Mapping must be a non-empty JSON object: {path}")
    if not all(
        isinstance(group, str)
        and isinstance(labels, list)
        and all(isinstance(label, str) for label in labels)
        for group, labels in mapping.items()
    ):
        raise ValueError(f"Mapping must map group names to string lists: {path}")
    return mapping


def collapse_labels(
    labels: np.ndarray,
    emotions: Sequence[str],
    groups: dict[str, list[str]],
    include_neutral: bool = False,
) -> tuple[np.ndarray, list[str]]:
    if labels.ndim != 2 or labels.shape[1] != len(emotions):
        raise ValueError("Label matrix columns do not match the emotion list")
    group_names = list(groups)
    if include_neutral:
        group_names.append("neutral")
    member_to_group: dict[str, int] = {}
    for group_index, group in enumerate(group_names):
        members = ["neutral"] if group == "neutral" else groups[group]
        for emotion in members:
            if emotion not in emotions or emotion in member_to_group:
                raise ValueError(f"Invalid or duplicate emotion in mapping: {emotion}")
            member_to_group[emotion] = group_index
    expected = set(emotions) if include_neutral else set(emotions) - {"neutral"}
    if set(member_to_group) != expected:
        missing = sorted(expected - set(member_to_group))
        extra = sorted(set(member_to_group) - expected)
        raise ValueError(f"Mapping coverage mismatch; missing={missing}, extra={extra}")

    collapsed = np.zeros((labels.shape[0], len(group_names)), dtype=np.int8)
    for emotion_index, emotion in enumerate(emotions):
        group_index = member_to_group.get(emotion)
        if group_index is not None:
            collapsed[:, group_index] = np.maximum(
                collapsed[:, group_index],
                labels[:, emotion_index],
            )
    return collapsed, group_names


def classification_metrics(
    true_labels: np.ndarray,
    predictions: np.ndarray,
    prefix: str = "",
) -> dict[str, float]:
    if (
        true_labels.shape != predictions.shape
        or true_labels.ndim != 2
        or true_labels.shape[0] == 0
    ):
        raise ValueError("Metric inputs must be non-empty matching 2D matrices")
    macro = precision_recall_fscore_support(
        true_labels,
        predictions,
        average="macro",
        zero_division=0,
    )
    micro = precision_recall_fscore_support(
        true_labels,
        predictions,
        average="micro",
        zero_division=0,
    )
    return {
        f"{prefix}Macro_precision": float(macro[0]),
        f"{prefix}Macro_recall": float(macro[1]),
        f"{prefix}Macro_F1": float(macro[2]),
        f"{prefix}Micro_precision": float(micro[0]),
        f"{prefix}Micro_recall": float(micro[1]),
        f"{prefix}Micro_F1": float(micro[2]),
        f"{prefix}Exact_set_accuracy": float(
            accuracy_score(true_labels, predictions)
        ),
    }


def load_test_data(data_dir: Path = DEFAULT_DATA_DIR):
    emotions = load_emotions(data_dir)
    frame = pd.read_csv(
        data_dir / "test.tsv",
        sep="\t",
        header=None,
        names=["text", "emotion_ids", "id"],
        dtype="string",
        keep_default_na=False,
    )
    labels = np.zeros((len(frame), len(emotions)), dtype=np.int8)
    for row_index, raw_ids in enumerate(frame["emotion_ids"]):
        if raw_ids.strip():
            labels[row_index, [int(value) for value in raw_ids.split(",")]] = 1
    return frame, labels, emotions


def load_best_model_settings(results_dir: Path = DEFAULT_RESULTS_DIR):
    info = json.loads((results_dir / "model_info.json").read_text(encoding="utf-8"))
    ngram_range = tuple(info["ngram_range"])
    if len(ngram_range) != 2:
        raise ValueError("Saved model metadata has an invalid n-gram range")
    return float(info["C"]), ngram_range, float(info["threshold"])


def fit_fixed_model(
    texts: Sequence[str],
    labels: np.ndarray,
    C: float,
    ngram_range: tuple[int, int],
    class_weight: str | None = None,
):
    model = build_model(C, ngram_range, class_weight=class_weight)
    model.fit(list(texts), labels)
    return model


def output_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
