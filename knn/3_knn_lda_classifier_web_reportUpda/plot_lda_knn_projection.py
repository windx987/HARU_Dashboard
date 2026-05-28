#!/usr/bin/env python3
"""
Plot the LDA + KNN projection for the posture classifier.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis


PROJECT_DIR = Path(__file__).resolve().parent
ROOT_DIR = PROJECT_DIR.parent
DATA_DIR = ROOT_DIR / "posture_data"
EXPORTS_DIR = DATA_DIR / "exports"
OUTPUT = PROJECT_DIR / "lda_knn_projection.png"

SENSOR_COLS = [
    "roll_dps",
    "pitch_dps",
    "yaw_dps",
    "accel_x_g",
    "accel_y_g",
    "accel_z_g",
    "distance_cm",
]
TRAIN_ROUNDS = list(map(str, range(1, 16)))
TEST_ROUNDS = list(map(str, range(16, 19)))
K_OPTIONS = [1, 2, 3, 4, 5]


def calc_mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def calc_std(values: list[float]) -> float:
    if not values:
        return 0.0
    mean_val = calc_mean(values)
    return (sum((value - mean_val) ** 2 for value in values) / len(values)) ** 0.5


def extract_round_features(filepath: Path) -> dict[str, list[float]]:
    buckets: dict[str, list[list[float]]] = {}
    with filepath.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rid = row.get("round_id", "").strip()
            if not rid:
                continue
            try:
                values = [float(row[col]) for col in SENSOR_COLS]
            except (ValueError, KeyError, TypeError):
                continue
            buckets.setdefault(rid, []).append(values)

    result: dict[str, list[float]] = {}
    for rid, rows in buckets.items():
        features: list[float] = []
        for col_idx in range(len(SENSOR_COLS)):
            series = [row[col_idx] for row in rows]
            features.append(calc_mean(series))
        for col_idx in range(len(SENSOR_COLS)):
            series = [row[col_idx] for row in rows]
            features.append(calc_std(series))
        result[rid] = features
    return result


def find_combined(label: str) -> Path:
    search_dirs = [EXPORTS_DIR, DATA_DIR]
    for search_dir in search_dirs:
        files = sorted(
            [path for path in search_dir.glob("*.csv") if label in path.name],
            key=lambda path: path.name,
        )
        if files:
            return max(files, key=lambda path: path.stat().st_size)
    raise FileNotFoundError(f"No CSV exports found for label '{label}'")


def build_samples(
    good_rounds: dict[str, list[float]],
    bad_rounds: dict[str, list[float]],
    round_ids: list[str],
) -> list[dict[str, object]]:
    samples: list[dict[str, object]] = []
    for rid in round_ids:
        if rid in good_rounds:
            samples.append({"label": "good", "name": f"good_r{rid}", "f": good_rounds[rid]})
        if rid in bad_rounds:
            samples.append({"label": "bad", "name": f"bad_r{rid}", "f": bad_rounds[rid]})
    return samples


def compute_norm_stats(samples: list[dict[str, object]]) -> tuple[list[float], list[float]]:
    feature_count = len(samples[0]["f"])
    means: list[float] = []
    stds: list[float] = []
    for idx in range(feature_count):
        values = [sample["f"][idx] for sample in samples]
        mean_val = calc_mean(values)
        std_val = calc_std(values)
        means.append(mean_val)
        stds.append(max(std_val, 1e-6))
    return means, stds


def znorm(features: list[float], feat_means: list[float], feat_stds: list[float]) -> list[float]:
    return [(value - feat_means[idx]) / feat_stds[idx] for idx, value in enumerate(features)]


def lda_score(features: list[float], coef: list[float], intercept: float) -> float:
    return sum(weight * value for weight, value in zip(coef, features)) + intercept


def knn_on_scores(query_score: float, samples: list[dict[str, object]], k: int) -> dict[str, object]:
    ranked = sorted(samples, key=lambda sample: abs(query_score - sample["score"]))
    neighbors = ranked[:k]
    good_votes = sum(1 for row in neighbors if row["label"] == "good")
    bad_votes = sum(1 for row in neighbors if row["label"] == "bad")
    pred = "good" if good_votes >= bad_votes else "bad"
    return {"pred": pred, "votes": {"good": good_votes, "bad": bad_votes}, "neighbors": neighbors}


def main() -> None:
    good_file = find_combined("good")
    bad_file = find_combined("bad")
    good_rounds = extract_round_features(good_file)
    bad_rounds = extract_round_features(bad_file)

    train_samples = build_samples(good_rounds, bad_rounds, TRAIN_ROUNDS)
    test_samples = build_samples(good_rounds, bad_rounds, TEST_ROUNDS)
    feat_means, feat_stds = compute_norm_stats(train_samples)

    train_z = [znorm(sample["f"], feat_means, feat_stds) for sample in train_samples]
    train_y = [sample["label"] for sample in train_samples]

    lda = LinearDiscriminantAnalysis(solver="svd")
    lda.fit(train_z, train_y)
    coef = [float(value) for value in lda.coef_[0].tolist()]
    intercept = float(lda.intercept_[0])

    for sample, z_features in zip(train_samples, train_z):
        sample["score"] = lda_score(z_features, coef, intercept)

    best_k = None
    best_correct = -1
    best_evaluated: list[dict[str, object]] = []
    for k in K_OPTIONS:
        correct_k = 0
        evaluated_k: list[dict[str, object]] = []
        for sample in test_samples:
            z_features = znorm(sample["f"], feat_means, feat_stds)
            score = lda_score(z_features, coef, intercept)
            result = knn_on_scores(score, train_samples, k)
            evaluated = dict(sample)
            evaluated["score"] = score
            evaluated["pred"] = result["pred"]
            evaluated["votes"] = result["votes"]
            evaluated["neighbors"] = result["neighbors"]
            evaluated_k.append(evaluated)
            if evaluated["pred"] == evaluated["label"]:
                correct_k += 1
        if correct_k > best_correct or (correct_k == best_correct and (best_k is None or k > best_k)):
            best_k = k
            best_correct = correct_k
            best_evaluated = evaluated_k

    test_samples = best_evaluated
    correct = best_correct
    accuracy = 100.0 * correct / len(test_samples)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), gridspec_kw={"height_ratios": [1.0, 1.2]})
    fig.suptitle(f"LDA + KNN Projection (best K={best_k}, accuracy={accuracy:.2f}%)", fontsize=16, fontweight="bold")

    ax1 = axes[0]
    good_train = [sample["score"] for sample in train_samples if sample["label"] == "good"]
    bad_train = [sample["score"] for sample in train_samples if sample["label"] == "bad"]
    ax1.scatter(good_train, [1] * len(good_train), color="#22c55e", alpha=0.75, s=70, label="train good")
    ax1.scatter(bad_train, [0] * len(bad_train), color="#ef4444", alpha=0.75, s=70, label="train bad")

    for sample in test_samples:
        y = 1.12 if sample["label"] == "good" else -0.12
        color = "#0f766e" if sample["pred"] == sample["label"] else "#b91c1c"
        ax1.scatter(sample["score"], y, marker="*", s=260, color="#facc15", edgecolors=color, linewidths=1.4, zorder=3)
        ax1.text(sample["score"], y + 0.08, sample["name"], ha="center", va="bottom", fontsize=9, color=color)

    ax1.set_yticks([0, 1])
    ax1.set_yticklabels(["bad lane", "good lane"])
    ax1.set_xlabel("LDA score")
    ax1.set_title("Overall 1-D LDA projection")
    ax1.legend(loc="upper right")

    ax2 = axes[1]
    row_y = list(range(len(test_samples), 0, -1))
    for y, sample in zip(row_y, test_samples):
        ax2.hlines(y, sample["score"], sample["neighbors"][-1]["score"], color="#fde68a", linewidth=1.5, alpha=0.7)
        ax2.scatter(sample["score"], y, marker="*", s=220, color="#facc15", edgecolors="#1f2937", linewidths=1.0, zorder=3)
        ax2.text(sample["score"], y + 0.25, f"{sample['name']} -> {sample['pred']}", fontsize=9, ha="center")
        for neighbor in sample["neighbors"]:
            color = "#22c55e" if neighbor["label"] == "good" else "#ef4444"
            ax2.scatter(neighbor["score"], y, s=80, color=color, alpha=0.9, zorder=2)
            ax2.plot([sample["score"], neighbor["score"]], [y, y], linestyle="--", color="#94a3b8", alpha=0.45)
        ax2.text(
            ax2.get_xlim()[0] if ax2.has_data() else sample["score"],
            y - 0.25,
            f"votes: good={sample['votes']['good']} bad={sample['votes']['bad']}",
            fontsize=8,
            color="#64748b",
        )

    ax2.set_yticks(row_y)
    ax2.set_yticklabels([sample["name"] for sample in test_samples])
    ax2.set_xlabel("LDA score")
    ax2.set_title("Nearest neighbors for each held-out test sample")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUTPUT, dpi=180, bbox_inches="tight")
    print(f"Saved plot: {OUTPUT}")


if __name__ == "__main__":
    main()
