"""Estimate binary inter-rater alpha and model/human agreement."""

from __future__ import annotations

import argparse
from importlib.metadata import version
from pathlib import Path

import krippendorff
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from simple_ml import DEFAULT_DATA_DIR, DEFAULT_RESULTS_DIR, load_emotions, load_split, predict_scores
from stage2_common import ROOT
from plot_style import BLUE, ORANGE, apply_plot_style

apply_plot_style()

DEFAULT_RAW_DIR = ROOT / "data" / "raw"
DEFAULT_OUTPUT_DIR = ROOT / "results" / "stage2"


def load_rater_rows(raw_dir: Path, emotions: list[str]) -> pd.DataFrame:
    paths = sorted(raw_dir.glob("goemotions_*.csv"))
    if not paths:
        raise FileNotFoundError(
            f"No goemotions_*.csv rater files found in {raw_dir}"
        )
    columns = ["id", "rater_id", *emotions]
    frames = []
    for path in paths:
        header = pd.read_csv(path, nrows=0).columns
        missing = set(columns) - set(header)
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        frame = pd.read_csv(
            path,
            usecols=columns,
            dtype={"id": "string"},
        )
        frames.append(frame)
    ratings = pd.concat(frames, ignore_index=True)
    ratings["id"] = ratings["id"].str.strip()
    if ratings[["id", "rater_id"]].isna().any().any():
        raise ValueError("Rater files contain missing item or rater IDs")
    if ratings.duplicated(["id", "rater_id"]).any():
        raise ValueError("Rater files contain duplicate item-rater rows")
    for emotion in emotions:
        values = set(ratings[emotion].dropna().unique())
        if not values <= {0, 1}:
            raise ValueError(f"Expected binary ratings for {emotion}; got {values}")
    return ratings


def _alpha_for_emotion(ratings: pd.DataFrame, emotion: str) -> float:
    values = ratings[emotion].dropna().unique()
    if len(values) < 2:
        return float("nan")
    matrix = ratings.pivot(
        index="rater_id",
        columns="id",
        values=emotion,
    ).to_numpy(dtype=float)
    if np.isnan(matrix).all(axis=0).any():
        raise ValueError(f"Empty rating unit found while calculating {emotion} alpha")
    return float(
        krippendorff.alpha(
            reliability_data=matrix,
            level_of_measurement="nominal",
            value_domain=[0, 1],
        )
    )


def _agreement_for_emotion(
    test_ratings: pd.DataFrame,
    test_ids: list[str],
    model_predictions: np.ndarray,
    emotion: str,
    emotion_index: int,
) -> tuple[float, int, float, float, float, int]:
    subset = test_ratings[["id", "rater_id", emotion]].dropna(subset=[emotion])
    by_item = subset.groupby("id")[emotion].agg(["sum", "count"])
    by_item = by_item.reindex(test_ids)
    n_raters = by_item["count"].to_numpy(dtype=float)
    positive = by_item["sum"].to_numpy(dtype=float)
    strict_majority = np.isfinite(n_raters) & (2 * positive != n_raters)
    majority = positive > n_raters / 2
    predicted = model_predictions[:, emotion_index].astype(bool)
    model_agreement_n = int(strict_majority.sum())
    model_agreement = (
        float(np.mean(predicted[strict_majority] == majority[strict_majority]))
        if model_agreement_n
        else float("nan")
    )
    model_balanced_agreement = _balanced_agreement(
        majority[strict_majority],
        predicted[strict_majority],
    )

    item_n = subset["id"].map(subset.groupby("id")[emotion].count())
    item_positive = subset["id"].map(subset.groupby("id")[emotion].sum())
    other_n = item_n.to_numpy(dtype=float) - 1
    other_positive = item_positive.to_numpy(dtype=float) - subset[emotion].to_numpy(dtype=float)
    clear_leave_one_out_majority = (other_n > 0) & (2 * other_positive != other_n)
    other_majority = other_positive > other_n / 2
    human_agreement_n = int(clear_leave_one_out_majority.sum())
    human_agreement = (
        float(
            np.mean(
                subset[emotion].to_numpy(dtype=bool)[clear_leave_one_out_majority]
                == other_majority[clear_leave_one_out_majority]
            )
        )
        if human_agreement_n
        else float("nan")
    )
    human_balanced_agreement = _balanced_agreement(
        other_majority[clear_leave_one_out_majority],
        subset[emotion].to_numpy(dtype=bool)[clear_leave_one_out_majority],
    )
    return (
        model_agreement,
        model_agreement_n,
        human_agreement,
        model_balanced_agreement,
        human_balanced_agreement,
        human_agreement_n,
    )


def _balanced_agreement(reference: np.ndarray, observed: np.ndarray) -> float:
    class_accuracies = [
        float(np.mean(observed[reference == value] == value))
        for value in (False, True)
        if np.any(reference == value)
    ]
    return (
        float(np.mean(class_accuracies))
        if len(class_accuracies) == 2
        else float("nan")
    )


def run_reliability(
    raw_dir: Path = DEFAULT_RAW_DIR,
    data_dir: Path = DEFAULT_DATA_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> pd.DataFrame:
    emotions = load_emotions(data_dir)
    ratings = load_rater_rows(raw_dir, emotions)
    test = load_split(data_dir / "test.tsv", emotions)
    test_ids = test.ids
    missing_test_ids = set(test_ids) - set(ratings["id"])
    if missing_test_ids:
        raise ValueError(
            f"Rater files are missing {len(missing_test_ids)} held-out test IDs"
        )
    test_ratings = ratings[ratings["id"].isin(test_ids)].copy()
    scores, model_emotions, threshold = predict_scores(
        test.texts,
        results_dir / "model.joblib",
    )
    if model_emotions != emotions:
        raise ValueError("Saved model emotions do not match test labels")
    model_predictions = scores >= threshold

    rows = []
    for index, emotion in enumerate(emotions):
        alpha = _alpha_for_emotion(ratings, emotion)
        (
            model_agreement,
            model_n,
            human_agreement,
            model_balanced_agreement,
            human_balanced_agreement,
            human_n,
        ) = _agreement_for_emotion(
            test_ratings,
            test_ids,
            model_predictions,
            emotion,
            index,
        )
        rows.append(
            {
                "Emotion": emotion,
                "Krippendorff_alpha_nominal": alpha,
                "Rater_rows": int(ratings[emotion].notna().sum()),
                "Test_comments_with_ratings": int(
                    test_ratings.groupby("id")[emotion].count().gt(0).sum()
                ),
                "Model_vs_clear_majority_agreement": model_agreement,
                "Model_majority_comparisons": model_n,
                "Human_vs_leave_one_out_majority_agreement": human_agreement,
                "Model_vs_clear_majority_balanced_agreement": model_balanced_agreement,
                "Human_vs_leave_one_out_majority_balanced_agreement": human_balanced_agreement,
                "Human_leave_one_out_comparisons": human_n,
            }
        )
    result = pd.DataFrame(rows)
    valid = result[
        result["Krippendorff_alpha_nominal"].notna()
        & result["Model_vs_clear_majority_balanced_agreement"].notna()
    ]
    correlation = (
        spearmanr(
            valid["Krippendorff_alpha_nominal"],
            valid["Model_vs_clear_majority_balanced_agreement"],
        )
        if len(valid) >= 3
        else None
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_dir / "reliability_by_emotion.csv", index=False)
    ordered = result.sort_values("Krippendorff_alpha_nominal", na_position="first")
    y = np.arange(len(ordered))
    fig, axes = plt.subplots(1, 2, figsize=(12, 9), sharey=True)
    axes[0].scatter(
        ordered["Krippendorff_alpha_nominal"],
        y,
        color=BLUE,
        s=28,
    )
    axes[0].set_xlim(-1, 1)
    axes[0].set_xlabel("Krippendorff alpha (nominal)")
    axes[0].set_title("Soglasnost megju raterite", loc="left")
    axes[0].grid(axis="x", alpha=0.25)
    axes[1].scatter(
        ordered["Model_vs_clear_majority_balanced_agreement"],
        y - 0.12,
        color=ORANGE,
        s=28,
        label="Model / mnozinstvo",
    )
    axes[1].scatter(
        ordered["Human_vs_leave_one_out_majority_balanced_agreement"],
        y + 0.12,
        color=BLUE,
        s=28,
        label="Rater / mnozinstvo na drugite",
    )
    axes[1].set_xlim(0, 1)
    axes[1].set_xlabel("Balansirana tochnost (jasni referenci)")
    axes[1].set_title("Soglasnost po klasna zastapenost", loc="left")
    axes[1].grid(axis="x", alpha=0.25)
    axes[1].legend(frameon=False, loc="lower right", fontsize=8)
    axes[0].set_yticks(y, ordered["Emotion"])
    fig.tight_layout()
    fig.savefig(
        output_dir / "reliability_by_emotion.png",
        dpi=180,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)
    rho_text = (
        f"Spearman rho between alpha and model/majority balanced agreement: "
        f"{correlation.statistic:.3f} (p={correlation.pvalue:.3g})."
        if correlation is not None
        else "Spearman correlation was not calculated because too few valid emotions remained."
    )
    (output_dir / "reliability.md").write_text(
        f"""# Inter-rater reliability

Binary nominal Krippendorff alpha was computed per emotion from the raw
GoEmotions item-rater rows. The reliability matrix is shaped raters by items;
unrated item-rater combinations are represented as NaN, as documented by the
`krippendorff` package. Package version: {version("krippendorff")}.

Model agreement is measured only on the held-out test comments and only when
the raw ratings have a strict binary majority. Human agreement compares each
individual rating to the majority of the other raters, excluding ties to avoid
the inflation caused by including a rater in their own reference majority.
These agreement values are not interchangeable with classifier accuracy.
Plain agreement can be dominated by the negative class, so balanced agreement
is also reported and used for the descriptive correlation.

{rho_text}

This is descriptive evidence about rating consistency, not proof that model
errors are caused by label noise. Raw comment text, item IDs, and rater IDs are
not written to the output directory.
""",
        encoding="utf-8",
    )
    print(result.to_string(index=False))
    print(f"Reliability results saved to {output_dir}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    run_reliability(args.raw_dir, args.data_dir, args.results_dir, args.output_dir)


if __name__ == "__main__":
    main()
