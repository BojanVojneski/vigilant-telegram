"""Compare fixed-test performance across large GoEmotions subreddits."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import precision_recall_fscore_support

from plot_style import BLUE, ORANGE, apply_plot_style
from simple_ml import DEFAULT_DATA_DIR, DEFAULT_RESULTS_DIR, load_emotions, load_split, predict_scores
from stage2_common import ROOT

DEFAULT_RAW_DIR = ROOT / "data" / "raw"
DEFAULT_OUTPUT_DIR = ROOT / "results" / "stage4"
MINIMUM_SUBGROUP_SIZE = 25

apply_plot_style()


def _load_subreddit_map(raw_dir: Path) -> pd.DataFrame:
    files = sorted(raw_dir.glob("goemotions_*.csv"))
    if not files:
        raise FileNotFoundError(f"No goemotions_*.csv files found in {raw_dir}")
    frames = []
    for path in files:
        header = pd.read_csv(path, nrows=0).columns
        missing = {"id", "subreddit"} - set(header)
        if missing:
            raise ValueError(f"{path} lacks required columns: {sorted(missing)}")
        frames.append(
            pd.read_csv(
                path,
                usecols=["id", "subreddit"],
                dtype={"id": "string", "subreddit": "string"},
                keep_default_na=False,
            )
        )
    mapping = pd.concat(frames, ignore_index=True).drop_duplicates()
    if mapping[["id", "subreddit"]].apply(
        lambda column: column.astype(str).str.strip().eq("").any()
    ).any():
        raise ValueError("Raw files contain empty item IDs or subreddit names")
    ambiguous = mapping.groupby("id")["subreddit"].nunique()
    if (ambiguous > 1).any():
        raise ValueError("Some comment IDs map to multiple subreddits")
    return mapping.drop_duplicates("id")


def _metrics(labels: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    macro = precision_recall_fscore_support(
        labels,
        predictions,
        average="macro",
        zero_division=0,
    )
    micro = precision_recall_fscore_support(
        labels,
        predictions,
        average="micro",
        zero_division=0,
    )
    return {
        "Macro_precision": float(macro[0]),
        "Macro_recall": float(macro[1]),
        "Macro_F1": float(macro[2]),
        "Micro_F1": float(micro[2]),
    }


def run_subgroup_check(
    raw_dir: Path = DEFAULT_RAW_DIR,
    data_dir: Path = DEFAULT_DATA_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    minimum_size: int = MINIMUM_SUBGROUP_SIZE,
) -> pd.DataFrame:
    if minimum_size < 1:
        raise ValueError("Minimum subgroup size must be positive")
    emotions = load_emotions(data_dir)
    test = load_split(data_dir / "test.tsv", emotions)
    scores, model_emotions, threshold = predict_scores(
        test.texts,
        results_dir / "model.joblib",
    )
    if model_emotions != emotions:
        raise ValueError("Saved model emotions do not match the test labels")
    predictions = (scores >= threshold).astype(np.int8)

    subreddit_map = _load_subreddit_map(raw_dir)
    frame = pd.DataFrame(
        {
            "id": test.ids,
            "row_index": np.arange(len(test.ids)),
        }
    ).merge(subreddit_map, on="id", how="left", validate="one_to_one")
    if frame["subreddit"].isna().any():
        raise ValueError(
            f"Raw subreddit file is missing {frame['subreddit'].isna().sum()} test IDs"
        )
    subreddit_sizes = frame["subreddit"].value_counts()
    selected = subreddit_sizes[subreddit_sizes >= minimum_size].index

    rows = []
    for subreddit in sorted(selected):
        indices = frame.loc[
            frame["subreddit"] == subreddit,
            "row_index",
        ].to_numpy()
        rows.append(
            {
                "Subreddit": subreddit,
                "Comments": len(indices),
                **_metrics(test.labels[indices], predictions[indices]),
            }
        )
    if not rows:
        raise ValueError(
            f"No subreddits meet the minimum test support of {minimum_size}"
        )
    result = pd.DataFrame(rows).sort_values("Comments", ascending=False)
    overall = {
        "Subreddit": "OVERALL",
        "Comments": len(test.texts),
        **_metrics(test.labels, predictions),
    }
    result = pd.concat([result, pd.DataFrame([overall])], ignore_index=True)
    valid = result[result["Subreddit"] != "OVERALL"]
    correlation = (
        spearmanr(valid["Comments"], valid["Macro_F1"])
        if len(valid) >= 3
        else None
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_dir / "subgroup_by_subreddit.csv", index=False)
    plotting = result[result["Subreddit"] != "OVERALL"].sort_values("Macro_F1")
    fig, axis = plt.subplots(figsize=(10, max(5, len(plotting) * 0.35)))
    colors = [BLUE if value >= overall["Macro_F1"] else ORANGE for value in plotting["Macro_F1"]]
    axis.barh(plotting["Subreddit"], plotting["Macro_F1"], color=colors)
    axis.axvline(overall["Macro_F1"], color="#667085", linestyle="--", linewidth=1)
    axis.set_xlim(0, 1)
    axis.set_xlabel("Test macro-F1")
    axis.set_title("Performance across large subreddits", loc="left")
    axis.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(
        output_dir / "subgroup_by_subreddit.png",
        dpi=180,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)
    rho = (
        f"Spearman rho between subreddit sample size and macro-F1: "
        f"{correlation.statistic:.3f} (p={correlation.pvalue:.3g})."
        if correlation is not None
        else "Too few subreddits met the support requirement to compute a correlation."
    )
    sample_limit = (
        f"The largest subreddit has {int(subreddit_sizes.max())} test comments; "
        f"{len(valid)} subreddits meet the minimum. No subreddit has 50 or more "
        "test comments, so subgroup differences are especially uncertain."
    )
    (output_dir / "subgroup_check.md").write_text(
        f"""# Subgroup check

Results use the fixed test set and only subreddits with at least {minimum_size}
test comments. The raw files contribute item IDs and subreddit names only;
comment text and IDs are not written to the output.

{sample_limit}

{rho}

Differences are descriptive. Topic, writing style, annotation quality, and
sample size may all contribute; this analysis cannot separate those causes.
""",
        encoding="utf-8",
    )
    print(result.to_string(index=False))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--minimum-size", type=int, default=MINIMUM_SUBGROUP_SIZE)
    args = parser.parse_args()
    run_subgroup_check(
        args.raw_dir,
        args.data_dir,
        args.results_dir,
        args.output_dir,
        args.minimum_size,
    )


if __name__ == "__main__":
    main()
