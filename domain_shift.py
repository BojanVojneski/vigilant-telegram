"""Evaluate hand-written non-Reddit texts as an exploratory domain-shift test."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from stage4_common import DEFAULT_MODEL_PATH, DEFAULT_OUTPUT_DIR, evaluate_single_label_set

ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "domain_shift_tests.csv"


def run_domain_shift(
    input_path: Path = DEFAULT_INPUT,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    model_path: Path = DEFAULT_MODEL_PATH,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    results, summary = evaluate_single_label_set(
        input_path,
        group_column="domain",
        output_path=output_dir / "domain_shift_results.csv",
        summary_path=output_dir / "domain_shift_by_domain.csv",
        model_path=model_path,
    )
    overall = pd.DataFrame(
        [
            {
                "Domain": "OVERALL",
                "Examples": len(results),
                "Top1_accuracy": results["top1_correct"].mean(),
                "Expected_above_threshold_rate": results[
                    "expected_above_threshold"
                ].mean(),
                "Mean_expected_rank": results["expected_rank"].mean(),
            }
        ]
    )
    overall.to_csv(output_dir / "domain_shift_overall.csv", index=False)
    (output_dir / "domain_shift.md").write_text(
        """# Exploratory domain-shift test

This 110-item set consists of assistant-authored non-Reddit-style examples;
labels have not been independently reviewed by a second annotator. Results
are therefore a small stress test, not a population estimate or independent
benchmark. Compare the categories descriptively and do not tune the model on
these examples.
""",
        encoding="utf-8",
    )
    print(overall.to_string(index=False))
    print(summary.to_string(index=False))
    return results, summary, overall


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()
    run_domain_shift(args.input, args.output_dir, args.model)


if __name__ == "__main__":
    main()
