"""Assemble the final comparison of the completed Stage 3 models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from simple_ml import DEFAULT_RESULTS_DIR
from stage2_common import ROOT

DEFAULT_STAGE2_DIR = ROOT / "results" / "stage2"
DEFAULT_STAGE3_DIR = ROOT / "results" / "stage3"


def _read_stage3_metrics(path: Path, expected_name: str) -> pd.Series:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path.name}. Run the corresponding Stage 3 workflow first."
        )
    frame = pd.read_csv(path)
    if len(frame) != 1:
        raise ValueError(f"Expected exactly one model result row in {path}")
    row = frame.iloc[0]
    required = {
        "Macro_F1",
        "Macro_F1_CI_2_5",
        "Macro_F1_CI_97_5",
        "Micro_F1",
        "Micro_F1_CI_2_5",
        "Micro_F1_CI_97_5",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} lacks comparison columns: {sorted(missing)}")
    if "Model" in frame and row["Model"] != expected_name:
        raise ValueError(f"Unexpected model name in {path}: {row['Model']}")
    return row


def _record(
    name: str,
    macro_f1: float,
    macro_lower: float,
    macro_upper: float,
    micro_f1: float,
    micro_lower: float,
    micro_upper: float,
    training_seconds: float | None,
    size_mb: float | None,
    explainable: str,
) -> dict[str, object]:
    return {
        "Model": name,
        "Macro_F1": macro_f1,
        "Macro_F1_95_CI": f"[{macro_lower:.3f}, {macro_upper:.3f}]",
        "Micro_F1": micro_f1,
        "Micro_F1_95_CI": f"[{micro_lower:.3f}, {micro_upper:.3f}]",
        "Training_time_seconds": training_seconds,
        "Model_size_MB": size_mb,
        "Explainable": explainable,
    }


def build_comparison(
    baseline_dir: Path = DEFAULT_RESULTS_DIR,
    stage2_dir: Path = DEFAULT_STAGE2_DIR,
    stage3_dir: Path = DEFAULT_STAGE3_DIR,
) -> pd.DataFrame:
    embedding = _read_stage3_metrics(
        stage3_dir / "embedding_test_metrics.csv",
        "Sentence embeddings + OvR logistic regression",
    )
    tfidf_info_path = baseline_dir / "model_info.json"
    tfidf_info = json.loads(tfidf_info_path.read_text(encoding="utf-8"))
    tfidf_metrics = pd.read_csv(baseline_dir / "test_metrici.csv")
    tfidf_values = dict(zip(tfidf_metrics["Metrika"], tfidf_metrics["Vrednost"]))
    stage2_bootstrap = pd.read_csv(stage2_dir / "bootstrap_summary.csv")
    bootstrap_rows = stage2_bootstrap.set_index("Metric")
    tfidf_artifact = baseline_dir / "model.joblib"
    tfidf_size = (
        tfidf_artifact.stat().st_size / (1024**2) if tfidf_artifact.is_file() else None
    )
    tfidf = _record(
        "TF-IDF + logistic regression",
        float(tfidf_values["Makro_F1"]),
        float(bootstrap_rows.loc["Macro_F1", "CI_2_5"]),
        float(bootstrap_rows.loc["Macro_F1", "CI_97_5"]),
        float(tfidf_values["Mikro_F1"]),
        float(bootstrap_rows.loc["Micro_F1", "CI_2_5"]),
        float(bootstrap_rows.loc["Micro_F1", "CI_97_5"]),
        None,
        tfidf_size,
        "High: word-level coefficients",
    )
    embedding_info = json.loads(
        (stage3_dir / "embedding_info.json").read_text(encoding="utf-8")
    )
    records = [
        tfidf,
        _record(
            "Sentence embeddings + logistic regression",
            float(embedding["Macro_F1"]),
            float(embedding["Macro_F1_CI_2_5"]),
            float(embedding["Macro_F1_CI_97_5"]),
            float(embedding["Micro_F1"]),
            float(embedding["Micro_F1_CI_2_5"]),
            float(embedding["Micro_F1_CI_97_5"]),
            float(
                embedding_info[
                    "training_seconds_including_train_dev_encoding_and_search"
                ]
            ),
            float(
                embedding_info["encoder_parameter_size_mb_float32"]
                + embedding_info["classifier_artifact_size_mb"]
            ),
            "Limited: dense embedding dimensions",
        ),
    ]
    return pd.DataFrame(records)


def write_comparison(
    baseline_dir: Path = DEFAULT_RESULTS_DIR,
    stage2_dir: Path = DEFAULT_STAGE2_DIR,
    stage3_dir: Path = DEFAULT_STAGE3_DIR,
) -> pd.DataFrame:
    result = build_comparison(baseline_dir, stage2_dir, stage3_dir)
    stage3_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(stage3_dir / "final_model_comparison.csv", index=False)
    markdown = [
        "# Final model comparison",
        "",
        "All F1 values use the same fixed test split. Intervals are 95% row-bootstrap",
        "percentile intervals. Hyperparameters and thresholds were chosen on dev.",
        "TF-IDF training time was not recorded during its original run. Model size",
        "means the serialized TF-IDF artifact and the encoder parameter estimate",
        "plus classifier for embeddings; these are useful deployment-size",
        "estimates, not identical serialization measures. The sentence encoder",
        "weights are downloaded separately and are not stored in this repository.",
        "",
        "| " + " | ".join(result.columns) + " |",
        "| " + " | ".join("---" for _ in result.columns) + " |",
    ]
    for _, row in result.iterrows():
        cells = [
            ""
            if pd.isna(value)
            else f"{value:.3f}"
            if isinstance(value, (int, float))
            else str(value)
            for value in row
        ]
        markdown.append("| " + " | ".join(cells) + " |")
    markdown.append("")
    (stage3_dir / "final_model_comparison.md").write_text(
        "\n".join(markdown),
        encoding="utf-8",
    )
    print(result.to_string(index=False))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--stage2-dir", type=Path, default=DEFAULT_STAGE2_DIR)
    parser.add_argument("--stage3-dir", type=Path, default=DEFAULT_STAGE3_DIR)
    args = parser.parse_args()
    write_comparison(args.baseline_dir, args.stage2_dir, args.stage3_dir)


if __name__ == "__main__":
    main()
