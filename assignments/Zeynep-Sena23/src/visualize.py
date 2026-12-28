"""Confusion matrix, özellik önemi ve model karşılaştırma grafikleri modülü."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.train_evaluate import ExperimentResult

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

COLOR_ACCURACY = "#2563EB"
COLOR_RECALL = "#DC2626"
COLOR_WITH_ODOR = "#0F766E"
COLOR_NO_ODOR = "#D97706"


def plot_confusion_matrices(results: list[ExperimentResult], output_path: Path) -> Path:
    """Tüm deneyler için 2x2 confusion matrix grafiğini PNG olarak kaydeder."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.5))
    tick_labels = ["Edible (e)", "Poisonous (p)"]
    cell_titles = [["TN", "FP"], ["FN", "TP"]]

    for ax, res in zip(axes.flat, results):
        cm = res.cm
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_pct = (
            np.divide(
                cm,
                row_sums,
                out=np.zeros_like(cm, dtype=float),
                where=row_sums != 0,
            )
            * 100.0
        )

        ax.imshow(cm, interpolation="nearest", cmap="Blues", vmin=0, vmax=cm.max())
        ax.set_title(
            f"{res.model_name} ({res.feature_set})\n"
            f"Accuracy: {res.accuracy * 100:.2f}% | Poisonous Recall: {res.poisonous_recall * 100:.2f}%",
            fontsize=11,
            fontweight="bold",
            pad=10,
        )
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(tick_labels, fontsize=9.5)
        ax.set_yticklabels(tick_labels, fontsize=9.5)
        ax.set_xlabel("Predicted Class", fontsize=10, labelpad=6)
        ax.set_ylabel("True Class", fontsize=10, labelpad=6)

        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                val = int(cm[i, j])
                pct = cm_pct[i, j]
                text_color = "white" if val > thresh else "#1E293B"
                ax.text(
                    j,
                    i,
                    f"{cell_titles[i][j]}\n{val}\n({pct:.1f}%)",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=10.5,
                    fontweight="bold",
                )

    fig.suptitle(
        "Mushroom Classification — Confusion Matrix Comparison (Test Set, 20%)",
        fontsize=13.5,
        fontweight="bold",
        y=0.975,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_feature_importances(
    results: list[ExperimentResult],
    output_path: Path,
    top_n: int = 15,
) -> Path:
    """Her model için en önemli top_n one-hot özelliğini yatay çubuk grafiği olarak çizer."""
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 11))

    for ax, res in zip(axes.flat, results):
        nonzero_df = res.feature_importances[res.feature_importances["importance"] > 0]
        top_df = nonzero_df.head(top_n).copy()
        shown_count = len(top_df)
        top_df = top_df.iloc[::-1]  # En önemli özellik en üstte görünsün

        color = COLOR_WITH_ODOR if res.uses_odor else COLOR_NO_ODOR
        bars = ax.barh(top_df["feature"], top_df["importance"], color=color, alpha=0.9)

        max_imp = float(top_df["importance"].max()) if shown_count else 1.0
        ax.set_xlim(0, max_imp * 1.2)

        for bar, imp in zip(bars, top_df["importance"]):
            ax.text(
                float(imp) + max_imp * 0.015,
                bar.get_y() + bar.get_height() / 2.0,
                f"{imp:.4f}",
                va="center",
                ha="left",
                fontsize=8.2,
                color="#1E293B",
            )

        count_note = (
            f"Top {shown_count} features"
            if shown_count == top_n
            else f"{shown_count} non-zero features"
        )
        ax.set_title(
            f"{res.model_name} ({res.feature_set}) — {count_note}",
            fontsize=11,
            fontweight="bold",
            pad=8,
        )
        ax.set_xlabel("Feature Importance (Gini Decrease)", fontsize=9.5)
        ax.tick_params(axis="y", labelsize=8.8)
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        f"Most Important Features (Top {top_n}, One-Hot Encoded)",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_model_comparison(results: list[ExperimentResult], output_path: Path) -> Path:
    """Tüm deneylerde Accuracy ve Zehirli Recall skorlarını yan yana karşılaştırır."""
    labels = [res.label for res in results]
    accuracies = [res.accuracy * 100.0 for res in results]
    recalls = [res.poisonous_recall * 100.0 for res in results]

    x = np.arange(len(labels))
    width = 0.34

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    bars_acc = ax.bar(
        x - width / 2,
        accuracies,
        width,
        label="Accuracy",
        color=COLOR_ACCURACY,
        alpha=0.92,
    )
    bars_rec = ax.bar(
        x + width / 2,
        recalls,
        width,
        label="Poisonous Recall (p)",
        color=COLOR_RECALL,
        alpha=0.92,
    )

    min_score = min(min(accuracies), min(recalls))
    y_min = max(0.0, np.floor((min_score - 10.0) / 10.0) * 10.0)
    ax.set_ylim(y_min, 106.0)
    y_ticks = [t for t in ax.get_yticks() if y_min <= t <= 100.0]
    ax.set_yticks(y_ticks)

    for bars in (bars_acc, bars_rec):
        for bar in bars:
            h = float(bar.get_height())
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.35,
                f"{h:.2f}%",
                ha="center",
                va="bottom",
                fontsize=9.2,
                fontweight="bold",
                color="#1E293B",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Score (%)", fontsize=10.5)
    ax.set_title(
        "Model Performance Comparison: Accuracy and Poisonous Recall",
        fontsize=13,
        fontweight="bold",
        pad=30,
    )
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        fontsize=10,
        frameon=False,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_all_plots(results: list[ExperimentResult], reports_dir: Path) -> list[Path]:
    """Projedeki tüm grafik dosyalarını reports/ altına üretir."""
    return [
        plot_confusion_matrices(results, reports_dir / "confusion_matrices.png"),
        plot_feature_importances(results, reports_dir / "feature_importances.png"),
        plot_model_comparison(results, reports_dir / "model_comparison.png"),
    ]
