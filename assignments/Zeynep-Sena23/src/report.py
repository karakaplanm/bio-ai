"""Karar ağacı kurallarını (.txt) ve Markdown sonuç özetini (.md) kaydetme modülü."""

from __future__ import annotations

from pathlib import Path

from src.data_loader import DATASET_ID, MISSING_CATEGORY, STALK_ROOT_COL, DatasetBundle
from src.train_evaluate import ExperimentResult

TREE_RULE_FILENAMES = {
    "dt_all": "decision_tree_all_features_rules.txt",
    "dt_no_odor": "decision_tree_no_odor_rules.txt",
}


def save_decision_tree_rules(
    results: list[ExperimentResult],
    models_dir: Path,
) -> list[Path]:
    """Karar ağacı modellerinin metin kurallarını models/ klasörüne .txt olarak yazar."""
    models_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    for res in results:
        if res.tree_rules is None:
            continue

        filename = TREE_RULE_FILENAMES.get(res.key, f"{res.key}_rules.txt")
        out_path = models_dir / filename

        header_lines = [
            f"Model: {res.model_name} ({res.feature_set})",
            f"Dataset: UCI Mushroom (id={DATASET_ID})",
            "Target Classes: e = edible, p = poisonous",
            f"Raw Feature Count: {res.num_raw_features}",
            f"One-Hot Feature Count: {res.num_encoded_features}",
            f"Tree Depth: {res.tree_depth}",
            f"Leaf Count: {res.n_leaves}",
            f"Total Node Count: {res.n_nodes}",
            f"Test Accuracy: {res.accuracy:.6f} ({res.accuracy * 100:.2f}%)",
            f"Poisonous Recall (p): {res.poisonous_recall:.6f} ({res.poisonous_recall * 100:.2f}%)",
            f"Confusion Matrix [TN={res.tn}, FP={res.fp}, FN={res.fn}, TP={res.tp}]",
            "",
            "Note: For one-hot features, '<= 0.50' means the feature is absent and '> 0.50' means it is present.",
            "weights: [edible (e) sample count, poisonous (p) sample count]",
            "=" * 78,
            "",
        ]
        out_path.write_text("\n".join(header_lines) + res.tree_rules, encoding="utf-8")
        saved_paths.append(out_path)

    return saved_paths


def save_summary_report(
    bundle: DatasetBundle,
    results: list[ExperimentResult],
    output_path: Path,
    source_desc: str,
) -> Path:
    """Writes experiment results generated directly from real outputs to reports/summary.md."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    by_key = {res.key: res for res in results}
    e_total = bundle.class_counts.get("e", 0)
    p_total = bundle.class_counts.get("p", 0)
    e_pct = e_total / bundle.total_rows * 100.0
    p_pct = p_total / bundle.total_rows * 100.0

    missing_summary = (
        ", ".join(f"`{col}` ({cnt})" for col, cnt in bundle.missing_counts_before.items())
        if bundle.missing_counts_before
        else "None"
    )
    constant_summary = (
        ", ".join(f"`{col}`" for col in bundle.constant_columns)
        if bundle.constant_columns
        else "None"
    )

    lines: list[str] = [
        "# Mushroom Classification Analysis Summary",
        "",
        "> **Safety Warning:** The UCI Mushroom dataset consists of hypothetical",
        "> samples corresponding to only 23 mushroom species. This project is strictly",
        "> for educational and machine learning purposes; it **MUST NOT be used for",
        "> real-world mushroom foraging or consumption decisions.**",
        "",
        "## 1. Dataset and Preparation Summary",
        "",
        f"- **Source:** UCI Machine Learning Repository — Mushroom (id={DATASET_ID}, license: CC BY 4.0)",
        f"- **Loading status:** {source_desc}",
        f"- **Total instances:** {bundle.total_rows}",
        f"- **Feature count:** {bundle.total_features} (all categorical)",
        f"- **Class distribution:** Edible (`e`): {e_total} ({e_pct:.2f}%), Poisonous (`p`): {p_total} ({p_pct:.2f}%)",
        f"- **Columns with missing values (before imputation):** {missing_summary}",
        f"- **Missing value handling:** {bundle.stalk_root_missing_count} missing values in `{STALK_ROOT_COL}` were assigned to the `\"{MISSING_CATEGORY}\"` category.",
        f"- **Constant (single-value) columns:** {constant_summary}",
        f"- **Train / Test split:** {int((1 - bundle.test_size) * 100)}% train ({len(bundle.X_train)} samples: `e`={bundle.train_class_counts.get('e', 0)}, `p`={bundle.train_class_counts.get('p', 0)}) / {int(bundle.test_size * 100)}% test ({len(bundle.X_test)} samples: `e`={bundle.test_class_counts.get('e', 0)}, `p`={bundle.test_class_counts.get('p', 0)}), `stratify=y`, `random_state={bundle.random_state}`",
        "- **Encoding:** `OneHotEncoder(handle_unknown=\"ignore\", sparse_output=False)` fitted on the training set only",
        "",
        "### `stalk-root` Category Distribution (After Imputation)",
        "",
        "| Category | Count |",
        "| :--- | ---: |",
    ]

    for cat, count in sorted(
        bundle.stalk_root_counts_after.items(), key=lambda item: (-item[1], item[0])
    ):
        lines.append(f"| `{cat}` | {count} |")

    lines.extend(
        [
            "",
            "## 2. Model Performance Comparison (Test Set)",
            "",
            "| Model | Feature Set | Raw Features | One-Hot Features | Accuracy | Poisonous Recall (`p`) | Poisonous Precision (`p`) | Poisonous F1 (`p`) | TN | FP | FN | TP |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for res in results:
        lines.append(
            f"| {res.model_name} | {res.feature_set} | {res.num_raw_features} | "
            f"{res.num_encoded_features} | {res.accuracy * 100:.2f}% | "
            f"{res.poisonous_recall * 100:.2f}% | {res.poisonous_precision * 100:.2f}% | "
            f"{res.poisonous_f1 * 100:.2f}% | {res.tn} | {res.fp} | {res.fn} | {res.tp} |"
        )

    lines.extend(
        [
            "",
            "- **TN:** Edible mushroom correctly predicted as edible",
            "- **FP:** Edible mushroom predicted as poisonous (false alarm)",
            "- **FN:** Poisonous mushroom predicted as edible (critical error)",
            "- **TP:** Poisonous mushroom correctly predicted as poisonous",
            "",
            "## 3. Model Structure",
            "",
            "| Model | Feature Set | Structure Summary |",
            "| :--- | :--- | :--- |",
        ]
    )

    for res in results:
        if res.tree_depth is not None:
            struct_info = (
                f"Depth: {res.tree_depth}, Leaves: {res.n_leaves}, Nodes: {res.n_nodes}"
            )
        else:
            struct_info = (
                f"{res.n_estimators} trees, Avg. depth: {res.avg_tree_depth_in_forest:.2f}, "
                f"Max depth: {res.max_tree_depth_in_forest}"
            )
        lines.append(f"| {res.model_name} | {res.feature_set} | {struct_info} |")

    lines.extend(["", "## 4. Effect of the `odor` Feature", ""])

    if "dt_all" in by_key and "dt_no_odor" in by_key:
        dt_all, dt_no = by_key["dt_all"], by_key["dt_no_odor"]
        acc_diff = (dt_no.accuracy - dt_all.accuracy) * 100.0
        rec_diff = (dt_no.poisonous_recall - dt_all.poisonous_recall) * 100.0
        lines.append(
            f"- **Decision Tree:** Removing `odor` changed Accuracy from {dt_all.accuracy * 100:.2f}% "
            f"to {dt_no.accuracy * 100:.2f}% (diff: {acc_diff:+.2f} pp), Poisonous Recall from "
            f"{dt_all.poisonous_recall * 100:.2f}% to {dt_no.poisonous_recall * 100:.2f}% "
            f"(diff: {rec_diff:+.2f} pp), FN count from {dt_all.fn} to {dt_no.fn}, "
            f"tree depth from {dt_all.tree_depth} to {dt_no.tree_depth}, and leaf count "
            f"from {dt_all.n_leaves} to {dt_no.n_leaves}."
        )

    if "rf_all" in by_key and "rf_no_odor" in by_key:
        rf_all, rf_no = by_key["rf_all"], by_key["rf_no_odor"]
        acc_diff = (rf_no.accuracy - rf_all.accuracy) * 100.0
        rec_diff = (rf_no.poisonous_recall - rf_all.poisonous_recall) * 100.0
        lines.append(
            f"- **Random Forest:** Removing `odor` changed Accuracy from {rf_all.accuracy * 100:.2f}% "
            f"to {rf_no.accuracy * 100:.2f}% (diff: {acc_diff:+.2f} pp), Poisonous Recall from "
            f"{rf_all.poisonous_recall * 100:.2f}% to {rf_no.poisonous_recall * 100:.2f}% "
            f"(diff: {rec_diff:+.2f} pp), and FN count from {rf_all.fn} to {rf_no.fn}."
        )

    lines.extend(["", "## 5. Top 10 Most Important Features per Model", ""])

    for res in results:
        lines.append(f"### {res.model_name} ({res.feature_set})")
        lines.append("")
        lines.append("| Rank | One-Hot Feature | Importance |")
        lines.append("| ---: | :--- | ---: |")
        for idx, row in res.feature_importances.head(10).iterrows():
            lines.append(f"| {idx + 1} | `{row['feature']}` | {row['importance']:.4f} |")
        lines.append("")

    lines.extend(
        [
            "## 6. Generated Plots and Rules",
            "",
            "- [Model Comparison](model_comparison.png)",
            "- [Confusion Matrices](confusion_matrices.png)",
            "- [Feature Importances](feature_importances.png)",
            "- Decision tree rules: `models/decision_tree_all_features_rules.txt` and `models/decision_tree_no_odor_rules.txt` (no model weight files are saved).",
            "",
        ]
    )

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path
