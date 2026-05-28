#!/usr/bin/env python3
"""
Analyze the DATA folder with the existing LDA + KNN posture-classification idea.

Method:
1. Summarize each round as mean + standard deviation features.
2. Z-score normalize features.
3. Project to a 1-D axis with Linear Discriminant Analysis (LDA).
4. Classify the projected score with K-Nearest Neighbors (KNN).

This script is designed for the mixed DATA folder where:
- "exports ... photo_rounds ..." files are cumulative snapshots
- "nano33ble" files are independent single-session recordings
- distance_cm is missing in every nano33ble row

To keep all samples usable and avoid modality leakage from missing distance_cm,
the analysis uses the 6 shared IMU channels only.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_DIR = Path(__file__).resolve().parent
ROOT_DIR = PROJECT_DIR.parent
DEFAULT_DATA_DIR = ROOT_DIR / "DATA"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "data_analysis_output"
DEFAULT_JSON_NAME = "combined_lda_knn_metrics.json"
DEFAULT_PLOT_NAME = "combined_lda_knn_projection.png"
DEFAULT_PREDICTIONS_NAME = "combined_lda_knn_predictions.csv"

COMMON_SENSOR_COLS = [
    "roll_dps",
    "pitch_dps",
    "yaw_dps",
    "accel_x_g",
    "accel_y_g",
    "accel_z_g",
]
ALL_SENSOR_COLS = COMMON_SENSOR_COLS + ["distance_cm"]
FEATURE_NAMES = [f"{col}_mean" for col in COMMON_SENSOR_COLS] + [f"{col}_std" for col in COMMON_SENSOR_COLS]
K_OPTIONS = [1, 2, 3, 4, 5]
RANDOM_STATE = 42
N_SPLITS = 5


@dataclass
class Sample:
    sample_id: str
    label: str
    source: str
    file_name: str
    round_id: str
    row_count: int
    features: list[float]


def calc_mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def calc_std(values: list[float]) -> float:
    if not values:
        return 0.0
    mean_val = calc_mean(values)
    return (sum((value - mean_val) ** 2 for value in values) / len(values)) ** 0.5


def summarize_round(rows: list[list[float]]) -> list[float]:
    features: list[float] = []
    for col_idx in range(len(COMMON_SENSOR_COLS)):
        series = [row[col_idx] for row in rows]
        features.append(calc_mean(series))
    for col_idx in range(len(COMMON_SENSOR_COLS)):
        series = [row[col_idx] for row in rows]
        features.append(calc_std(series))
    return features


def summarize_csv(path: Path) -> dict[str, object]:
    round_ids: set[str] = set()
    row_count = 0
    missing_distance_rows = 0
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            row_count += 1
            round_id = (row.get("round_id") or "").strip()
            if round_id:
                round_ids.add(round_id)
            if not (row.get("distance_cm") or "").strip():
                missing_distance_rows += 1
    return {
        "path": path,
        "name": path.name,
        "row_count": row_count,
        "round_count": len(round_ids),
        "missing_distance_rows": missing_distance_rows,
    }


def pick_final_export(data_dir: Path, label: str) -> Path:
    export_paths = sorted(data_dir.glob(f"exports {label}_posture_photo_rounds_*.csv"))
    if not export_paths:
        raise FileNotFoundError(f"No export file found for label '{label}' in {data_dir}")

    summaries = [summarize_csv(path) for path in export_paths]
    best = max(
        summaries,
        key=lambda row: (row["round_count"], row["row_count"], row["name"]),
    )
    return best["path"]


def extract_samples_from_file(path: Path, label: str, source: str) -> list[Sample]:
    buckets: dict[str, list[list[float]]] = {}
    skipped_rows = 0
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            round_id = (row.get("round_id") or "1").strip() or "1"
            try:
                values = [float(row[col]) for col in COMMON_SENSOR_COLS]
            except (ValueError, TypeError, KeyError):
                skipped_rows += 1
                continue
            buckets.setdefault(round_id, []).append(values)

    samples: list[Sample] = []
    for round_id, rows in sorted(buckets.items(), key=lambda item: int(item[0])):
        sample_id = f"{path.stem}__round_{round_id}"
        samples.append(
            Sample(
                sample_id=sample_id,
                label=label,
                source=source,
                file_name=path.name,
                round_id=round_id,
                row_count=len(rows),
                features=summarize_round(rows),
            )
        )
    if skipped_rows:
        print(f"Skipped {skipped_rows} rows in {path.name} because of missing common-sensor values.")
    return samples


def load_dataset(data_dir: Path) -> tuple[list[Sample], dict[str, object]]:
    selected_exports = {label: pick_final_export(data_dir, label) for label in ("good", "bad")}
    export_samples: list[Sample] = []
    for label, path in selected_exports.items():
        export_samples.extend(extract_samples_from_file(path, label=label, source="export"))

    nano_paths = sorted(data_dir.glob("*nano33ble*.csv"))
    nano_samples: list[Sample] = []
    for path in nano_paths:
        label = "good" if "good" in path.name else "bad" if "bad" in path.name else "unknown"
        if label == "unknown":
            continue
        nano_samples.extend(extract_samples_from_file(path, label=label, source="nano"))

    all_samples = export_samples + nano_samples
    if not all_samples:
        raise RuntimeError(f"No usable samples were found in {data_dir}")

    export_summaries = [summarize_csv(path) for path in selected_exports.values()]
    nano_summaries = [summarize_csv(path) for path in nano_paths]

    dataset_summary = {
        "data_dir": str(data_dir),
        "selected_exports": {label: path.name for label, path in selected_exports.items()},
        "selected_export_rows": int(sum(item["row_count"] for item in export_summaries)),
        "selected_export_rounds": int(sum(item["round_count"] for item in export_summaries)),
        "nano_file_count": len(nano_paths),
        "nano_rows": int(sum(item["row_count"] for item in nano_summaries)),
        "nano_missing_distance_rows": int(sum(item["missing_distance_rows"] for item in nano_summaries)),
        "sample_count": len(all_samples),
        "class_counts": {
            "good": sum(1 for sample in all_samples if sample.label == "good"),
            "bad": sum(1 for sample in all_samples if sample.label == "bad"),
        },
        "source_counts": {
            "export": sum(1 for sample in all_samples if sample.source == "export"),
            "nano": sum(1 for sample in all_samples if sample.source == "nano"),
        },
        "feature_count": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
        "used_sensor_columns": COMMON_SENSOR_COLS,
        "excluded_sensor_columns": ["distance_cm"],
        "note": (
            "All nano33ble rows have empty distance_cm, so the combined analysis uses the six IMU "
            "channels shared by every file."
        ),
    }
    return all_samples, dataset_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze a posture dataset folder with the LDA + KNN pipeline.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"Folder containing the CSV files to analyze. Default: {DEFAULT_DATA_DIR}",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Folder for JSON, CSV, and PNG outputs. Default depends on the selected data folder.",
    )
    return parser.parse_args()


def make_pipeline(k: int) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("lda", LinearDiscriminantAnalysis(solver="svd")),
            ("knn", KNeighborsClassifier(n_neighbors=k)),
        ]
    )


def evaluate_best_k(X: np.ndarray, y: np.ndarray) -> dict[str, object]:
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    best_result: dict[str, object] | None = None

    for k in K_OPTIONS:
        model = make_pipeline(k)
        pred = cross_val_predict(model, X, y, cv=cv)
        accuracy = accuracy_score(y, pred)
        result = {
            "k": k,
            "accuracy": float(accuracy),
            "predictions": pred,
            "confusion_matrix": confusion_matrix(y, pred, labels=["good", "bad"]).tolist(),
        }
        if best_result is None or accuracy > best_result["accuracy"] or (
            accuracy == best_result["accuracy"] and k > best_result["k"]
        ):
            best_result = result

    assert best_result is not None
    best_result["classification_report"] = classification_report(
        y,
        best_result["predictions"],
        labels=["good", "bad"],
        output_dict=True,
        zero_division=0,
    )
    return best_result


def score_samples_full_fit(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scaler = StandardScaler().fit(X)
    X_scaled = scaler.transform(X)
    lda = LinearDiscriminantAnalysis(solver="svd").fit(X_scaled, y)
    scores = lda.transform(X_scaled).reshape(-1)
    coefficients = lda.coef_[0].astype(float)
    return scores, coefficients


def fit_and_predict_transfer(
    train_samples: Iterable[Sample],
    test_samples: Iterable[Sample],
    k: int,
) -> dict[str, object]:
    train_list = list(train_samples)
    test_list = list(test_samples)
    X_train = np.array([sample.features for sample in train_list], dtype=float)
    y_train = np.array([sample.label for sample in train_list])
    X_test = np.array([sample.features for sample in test_list], dtype=float)
    y_test = np.array([sample.label for sample in test_list])

    model = make_pipeline(k)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, pred)

    return {
        "train_count": len(train_list),
        "test_count": len(test_list),
        "accuracy": float(accuracy),
        "confusion_matrix": confusion_matrix(y_test, pred, labels=["good", "bad"]).tolist(),
        "predictions": pred.tolist(),
    }


def build_plot(
    samples: list[Sample],
    scores: np.ndarray,
    summary: dict[str, object],
    plot_output: Path,
    dataset_name: str,
) -> None:
    x_labels = [
        "Combined CV",
        "Combined Export",
        "Combined Nano",
        "Export Only",
        "Nano Only",
        "Export->Nano",
        "Nano->Export",
    ]
    heights = [
        summary["combined_cv"]["accuracy"],
        summary["combined_cv_by_source"]["export"]["accuracy"],
        summary["combined_cv_by_source"]["nano"]["accuracy"],
        summary["source_only_cv"]["export"]["accuracy"],
        summary["source_only_cv"]["nano"]["accuracy"],
        summary["cross_source_transfer"]["export_to_nano"]["accuracy"],
        summary["cross_source_transfer"]["nano_to_export"]["accuracy"],
    ]
    colors = ["#2563eb", "#0f766e", "#7c3aed", "#14b8a6", "#8b5cf6", "#ea580c", "#b91c1c"]

    fig, axes = plt.subplots(2, 1, figsize=(13, 9), gridspec_kw={"height_ratios": [1.3, 1.0]})
    fig.suptitle(
        f"LDA + KNN analysis for {dataset_name}\n(shared 6-axis IMU features, one sample per round)",
        fontsize=15,
        fontweight="bold",
    )

    ax1 = axes[0]
    marker_map = {"export": "o", "nano": "^"}
    color_map = {"good": "#16a34a", "bad": "#dc2626"}
    y_map = {"bad": 0, "good": 1}
    for idx, sample in enumerate(samples):
        jitter = -0.08 if sample.source == "export" else 0.08
        ax1.scatter(
            scores[idx],
            y_map[sample.label] + jitter,
            marker=marker_map[sample.source],
            s=90,
            alpha=0.82,
            color=color_map[sample.label],
            edgecolors="#1f2937",
            linewidths=0.6,
        )
    ax1.set_yticks([0, 1])
    ax1.set_yticklabels(["bad", "good"])
    ax1.set_xlabel("LDA score")
    ax1.set_title(f"Projection of all {len(samples)} samples onto the learned LDA axis")
    ax1.grid(True, alpha=0.25)

    legend_handles = [
        plt.Line2D([], [], marker="o", linestyle="", markersize=8, markerfacecolor="#64748b", markeredgecolor="#1f2937", label="export"),
        plt.Line2D([], [], marker="^", linestyle="", markersize=8, markerfacecolor="#64748b", markeredgecolor="#1f2937", label="nano"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=8, markerfacecolor="#16a34a", markeredgecolor="#1f2937", label="good"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=8, markerfacecolor="#dc2626", markeredgecolor="#1f2937", label="bad"),
    ]
    ax1.legend(handles=legend_handles, ncol=4, loc="upper center")

    ax2 = axes[1]
    bars = ax2.bar(x_labels, heights, color=colors, alpha=0.92)
    ax2.set_ylim(0, 1.0)
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Performance summary")
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.tick_params(axis="x", rotation=12)
    for bar, height in zip(bars, heights):
        ax2.text(bar.get_x() + bar.get_width() / 2, height + 0.015, f"{height:.3f}", ha="center", va="bottom", fontsize=10)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(plot_output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_predictions_csv(
    samples: list[Sample],
    scores: np.ndarray,
    cv_predictions: list[str],
    predictions_output: Path,
) -> None:
    with predictions_output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "sample_id",
                "label",
                "source",
                "file_name",
                "round_id",
                "row_count",
                "lda_score_full_fit",
                "cv_prediction",
                "correct",
            ]
        )
        for sample, score, pred in zip(samples, scores, cv_predictions):
            writer.writerow(
                [
                    sample.sample_id,
                    sample.label,
                    sample.source,
                    sample.file_name,
                    sample.round_id,
                    sample.row_count,
                    f"{score:.8f}",
                    pred,
                    pred == sample.label,
                ]
            )


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.resolve()
    output_dir = args.output_dir.resolve() if args.output_dir else (
        DEFAULT_OUTPUT_DIR if data_dir == DEFAULT_DATA_DIR.resolve() else PROJECT_DIR / f"{data_dir.name.lower()}_analysis_output"
    )
    json_output = output_dir / DEFAULT_JSON_NAME
    plot_output = output_dir / DEFAULT_PLOT_NAME
    predictions_output = output_dir / DEFAULT_PREDICTIONS_NAME

    output_dir.mkdir(parents=True, exist_ok=True)

    samples, dataset_summary = load_dataset(data_dir)
    X = np.array([sample.features for sample in samples], dtype=float)
    y = np.array([sample.label for sample in samples])
    sources = np.array([sample.source for sample in samples])

    combined_cv = evaluate_best_k(X, y)
    best_k = combined_cv["k"]
    cv_predictions = combined_cv["predictions"].tolist()
    full_fit_scores, lda_coefficients = score_samples_full_fit(X, y)

    combined_cv_by_source: dict[str, object] = {}
    for source_name in ("export", "nano"):
        mask = sources == source_name
        y_subset = y[mask]
        pred_subset = np.array(cv_predictions)[mask]
        combined_cv_by_source[source_name] = {
            "count": int(mask.sum()),
            "accuracy": float(accuracy_score(y_subset, pred_subset)),
            "confusion_matrix": confusion_matrix(y_subset, pred_subset, labels=["good", "bad"]).tolist(),
        }

    train_export = [sample for sample in samples if sample.source == "export"]
    train_nano = [sample for sample in samples if sample.source == "nano"]
    export_best = evaluate_best_k(
        np.array([sample.features for sample in train_export], dtype=float),
        np.array([sample.label for sample in train_export]),
    )
    nano_best = evaluate_best_k(
        np.array([sample.features for sample in train_nano], dtype=float),
        np.array([sample.label for sample in train_nano]),
    )
    cross_source_transfer = {
        "export_to_nano": {
            "selected_k": export_best["k"],
            **fit_and_predict_transfer(train_export, train_nano, export_best["k"]),
        },
        "nano_to_export": {
            "selected_k": nano_best["k"],
            **fit_and_predict_transfer(train_nano, train_export, nano_best["k"]),
        },
    }

    top_features = [
        {"feature": name, "lda_coefficient": float(coef)}
        for name, coef in sorted(
            zip(FEATURE_NAMES, lda_coefficients),
            key=lambda item: abs(item[1]),
            reverse=True,
        )
    ]

    misclassified_samples = []
    for sample, score, pred in zip(samples, full_fit_scores, cv_predictions):
        if pred != sample.label:
            misclassified_samples.append(
                {
                    "sample_id": sample.sample_id,
                    "label": sample.label,
                    "predicted": pred,
                    "source": sample.source,
                    "file_name": sample.file_name,
                    "round_id": sample.round_id,
                    "row_count": sample.row_count,
                    "lda_score_full_fit": float(score),
                }
            )

    summary = {
        "dataset_summary": dataset_summary,
        "combined_cv": {
            "selected_k": best_k,
            "accuracy": float(combined_cv["accuracy"]),
            "confusion_matrix": combined_cv["confusion_matrix"],
            "classification_report": combined_cv["classification_report"],
        },
        "combined_cv_by_source": combined_cv_by_source,
        "source_only_cv": {
            "export": {
                "selected_k": export_best["k"],
                "accuracy": float(export_best["accuracy"]),
                "confusion_matrix": export_best["confusion_matrix"],
            },
            "nano": {
                "selected_k": nano_best["k"],
                "accuracy": float(nano_best["accuracy"]),
                "confusion_matrix": nano_best["confusion_matrix"],
            },
        },
        "cross_source_transfer": cross_source_transfer,
        "top_features": top_features,
        "misclassified_samples": misclassified_samples,
    }

    with json_output.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    write_predictions_csv(samples, full_fit_scores, cv_predictions, predictions_output)
    build_plot(samples, full_fit_scores, summary, plot_output, data_dir.name)

    print(f"Data directory        : {dataset_summary['data_dir']}")
    print(f"Total samples         : {dataset_summary['sample_count']}")
    print(f"Class counts          : {dataset_summary['class_counts']}")
    print(f"Source counts         : {dataset_summary['source_counts']}")
    print(f"Selected exports      : {dataset_summary['selected_exports']}")
    print(f"Combined CV best K    : {best_k}")
    print(f"Combined CV accuracy  : {combined_cv['accuracy']:.4f}")
    print(
        "Combined CV by source : "
        f"export={combined_cv_by_source['export']['accuracy']:.4f}, "
        f"nano={combined_cv_by_source['nano']['accuracy']:.4f}"
    )
    print(
        "Source-only CV        : "
        f"export(k={export_best['k']})={export_best['accuracy']:.4f}, "
        f"nano(k={nano_best['k']})={nano_best['accuracy']:.4f}"
    )
    print(
        "Cross-source transfer : "
        f"export->nano={cross_source_transfer['export_to_nano']['accuracy']:.4f}, "
        f"nano->export={cross_source_transfer['nano_to_export']['accuracy']:.4f}"
    )
    print(f"Metrics JSON          : {json_output}")
    print(f"Prediction CSV        : {predictions_output}")
    print(f"Projection plot       : {plot_output}")


if __name__ == "__main__":
    main()
