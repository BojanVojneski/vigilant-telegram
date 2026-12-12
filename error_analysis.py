"""Select real held-out errors for a private, human-reviewed error analysis."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from simple_ml import DEFAULT_DATA_DIR, DEFAULT_RESULTS_DIR, load_emotions, load_split, predict_scores
from stage2_common import ROOT

DEFAULT_OUTPUT = ROOT / "results" / "stage4" / "error_analysis_candidates.csv"
RARE_SUPPORT_LIMIT = 50
PER_ERROR_TYPE = 5


def _format_emotions(mask: np.ndarray, emotions: list[str]) -> str:
    return ";".join(emotion for emotion, selected in zip(emotions, mask) if selected)


def select_error_candidates(
    data_dir: Path = DEFAULT_DATA_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    output_path: Path = DEFAULT_OUTPUT,
) -> pd.DataFrame:
    emotions = load_emotions(data_dir)
    test = load_split(data_dir / "test.tsv", emotions)
    scores, model_emotions, threshold = predict_scores(
        test.texts,
        results_dir / "model.joblib",
    )
    if emotions != model_emotions:
        raise ValueError("Saved model emotions do not match test labels")
    predicted = scores >= threshold
    false_positive = np.any(predicted & ~test.labels.astype(bool), axis=1)
    false_negative = np.any(~predicted & test.labels.astype(bool), axis=1)
    support = test.labels.sum(axis=0)
    rare_indices = np.flatnonzero(support <= RARE_SUPPORT_LIMIT)
    rare_errors = (
        np.any(
            predicted[:, rare_indices] != test.labels[:, rare_indices].astype(bool),
            axis=1,
        )
        if len(rare_indices)
        else np.zeros(len(test.texts), dtype=bool)
    )

    selected: list[tuple[int, str]] = []
    used: set[int] = set()
    for error_type, mask in (
        ("false_positive", false_positive),
        ("false_negative", false_negative),
        ("rare_emotion", rare_errors),
    ):
        candidates = np.flatnonzero(mask)
        for index in candidates:
            if int(index) in used:
                continue
            selected.append((int(index), error_type))
            used.add(int(index))
            if sum(kind == error_type for _, kind in selected) == PER_ERROR_TYPE:
                break
    if len(selected) < PER_ERROR_TYPE * 3:
        all_errors = np.flatnonzero(np.any(predicted != test.labels.astype(bool), axis=1))
        for index in all_errors:
            if int(index) not in used:
                selected.append((int(index), "additional_error"))
                used.add(int(index))
            if len(selected) >= PER_ERROR_TYPE * 3:
                break
    if len(selected) < PER_ERROR_TYPE * 3:
        raise ValueError(
            f"Only {len(selected)} distinct errors available; need "
            f"{PER_ERROR_TYPE * 3}"
        )

    rows = []
    for rank, (index, error_type) in enumerate(selected[: PER_ERROR_TYPE * 3], start=1):
        truth = test.labels[index].astype(bool)
        predicted_row = predicted[index]
        rows.append(
            {
                "review_number": rank,
                "error_type": error_type,
                "id": test.ids[index],
                "text": test.texts[index],
                "true_emotions": _format_emotions(truth, emotions),
                "predicted_emotions": _format_emotions(predicted_row, emotions),
                "missed_emotions": _format_emotions(truth & ~predicted_row, emotions),
                "false_positive_emotions": _format_emotions(predicted_row & ~truth, emotions),
            }
        )
    result = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    print(
        f"Wrote {len(result)} candidate rows to {output_path}. "
        "This file contains raw test text and is gitignored."
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    select_error_candidates(args.data_dir, args.results_dir, args.output)


if __name__ == "__main__":
    main()
