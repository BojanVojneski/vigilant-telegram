"""Run the hand-authored behavioral stress set without tuning the model."""

from __future__ import annotations

import argparse
from pathlib import Path

from stage4_common import DEFAULT_MODEL_PATH, DEFAULT_OUTPUT_DIR, evaluate_single_label_set

ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "behavior_tests.csv"


def run_behavior_tests(
    input_path: Path = DEFAULT_INPUT,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    model_path: Path = DEFAULT_MODEL_PATH,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    results, summary = evaluate_single_label_set(
        input_path,
        group_column="category",
        output_path=output_dir / "behavior_test_results.csv",
        summary_path=output_dir / "behavior_test_summary.csv",
        model_path=model_path,
    )
    print(summary.to_string(index=False))
    return results, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()
    run_behavior_tests(args.input, args.output_dir, args.model)


if __name__ == "__main__":
    main()
