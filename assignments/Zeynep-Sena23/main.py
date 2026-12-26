"""UCI Mushroom yenilebilir/zehirli sınıflandırma projesini tek komutla çalıştırır."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data_loader import (
    MISSING_CATEGORY,
    STALK_ROOT_COL,
    load_raw_dataset,
    prepare_data,
)
from src.report import save_decision_tree_rules, save_summary_report
from src.train_evaluate import run_all_experiments
from src.visualize import generate_all_plots

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "mushroom.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Decision Tree and Random Forest analysis on the UCI Mushroom dataset."
    )
    parser.add_argument(
        "--refresh-data",
        action="store_true",
        help="Re-download from ucimlrepo even if data/mushroom.csv already exists.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print("=== UCI Mushroom Classification Project ===")
    df, source_desc = load_raw_dataset(DATA_PATH, force_download=args.refresh_data)
    print(f"[1/4] Data: {source_desc} ({len(df)} rows, {df.shape[1] - 1} features)")

    bundle = prepare_data(df)
    print(
        f"      Replaced {bundle.stalk_root_missing_count} missing values in "
        f"'{STALK_ROOT_COL}' with '{MISSING_CATEGORY}'."
    )
    print(
        f"      Train: {len(bundle.X_train)} | Test: {len(bundle.X_test)} "
        f"(stratify=y, random_state={bundle.random_state})"
    )
    print(f"      Class distribution (full dataset): {bundle.class_counts}")

    print("[2/4] Training and evaluating models...")
    results = run_all_experiments(bundle)
    print()
    print(
        f"{'Model':<16} {'Feature Set':<16} {'Accuracy':>10} {'Poisonous Recall':>18} "
        f"{'TN':>5} {'FP':>4} {'FN':>4} {'TP':>5}"
    )
    print("-" * 84)
    for res in results:
        print(
            f"{res.model_name:<16} {res.feature_set:<16} "
            f"{res.accuracy * 100:>9.2f}% {res.poisonous_recall * 100:>17.2f}% "
            f"{res.tn:>5} {res.fp:>4} {res.fn:>4} {res.tp:>5}"
        )
    print()

    rule_paths = save_decision_tree_rules(results, MODELS_DIR)
    print(f"[3/4] Saved decision tree rules ({len(rule_paths)} .txt files):")
    for path in rule_paths:
        print(f"      - {path.relative_to(PROJECT_ROOT)}")

    plot_paths = generate_all_plots(results, REPORTS_DIR)
    summary_path = save_summary_report(
        bundle, results, REPORTS_DIR / "summary.md", source_desc
    )
    print(f"[4/4] Generated plots and report ({len(plot_paths)} plots + summary):")
    for path in [*plot_paths, summary_path]:
        print(f"      - {path.relative_to(PROJECT_ROOT)}")

    print("Done.")


if __name__ == "__main__":
    main()
