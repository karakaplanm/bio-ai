"""End-to-end reproducible pipeline for CRISPR/Cas9 sgRNA efficiency prediction.

Usage:
    python train_and_evaluate.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.data_loader import load_azimuth_dataset
from src.features import build_features
from src.modeling import evaluate_all_experiments
from src.visualization import save_all_figures


def main() -> None:
    data_path = PROJECT_DIR / "data" / "azimuth_fc_plus_res.csv"
    out_dir = PROJECT_DIR / "outputs"
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("1/4 Loading and validating Doench et al. (2016) dataset...")
    df, quality_report = load_azimuth_dataset(data_path)
    print(
        f"    Loaded {quality_report['kept_rows']} valid sgRNAs across "
        f"{quality_report['n_genes']} genes "
        f"(unique 30-mers: {quality_report['unique_30mers']}, "
        f"NGG PAM rate: {quality_report['ngg_pam_fraction']:.1%}, "
        f"positive class rate: {quality_report['positive_class_rate']:.1%})."
    )

    print("2/4 Extracting biologically informed 30-mer features...")
    bundle = build_features(df)
    print(
        f"    Feature shapes -> 1-nt motif: {bundle.X_mono.shape}, "
        f"full sequence: {bundle.X_seq_full.shape}, "
        f"sequence+peptide: {bundle.X_seq_plus_ctx.shape}"
    )

    print("3/4 Running CV model comparison, split-leakage audit, and motif extraction...")
    results = evaluate_all_experiments(df, bundle)

    # Save tabular outputs
    results["model_comp_df"].to_csv(out_dir / "model_comparison.csv", index=False)
    results["leakage_df"].to_csv(out_dir / "split_leakage_comparison.csv", index=False)
    results["cls_df"].to_csv(out_dir / "classification_comparison.csv", index=False)
    results["gene_df"].to_csv(out_dir / "gene_level_metrics.csv", index=False)
    results["motif_weights_df"].to_csv(out_dir / "position_nucleotide_weights.csv")
    results["motif_enrich_df"].to_csv(out_dir / "position_log2_enrichment.csv")

    summary = {
        "data_quality": quality_report,
        "feature_dimensions": {
            "mono_1nt": int(bundle.X_mono.shape[1]),
            "seq_full": int(bundle.X_seq_full.shape[1]),
            "seq_plus_peptide": int(bundle.X_seq_plus_ctx.shape[1]),
        },
        "best_regression_group5": results["model_comp_df"].iloc[0].to_dict(),
        "logo_17_genes_ensemble_seq_only": results["logo_blend_metrics"],
        "azimuth_published_reference": results["azimuth_metrics"],
        "classification_best": results["cls_df"].iloc[0].to_dict(),
        "classification_gb_random_auc": results["gb_rand_auc"],
        "classification_best_confusion_matrix": results["best_cls_cm"],
        "top_positive_features": results["top_pos_features"],
        "top_negative_features": results["top_neg_features"],
        "best_gene": results["gene_df"].iloc[0].to_dict(),
        "worst_gene": results["gene_df"].iloc[-1].to_dict(),
        "mean_gene_spearman_logo": float(results["gene_df"]["spearman_logo_ensemble"].mean()),
    }
    with open(out_dir / "metrics_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    print("4/4 Generating figures...")
    saved_figs = save_all_figures(df, bundle.bio_df, results, fig_dir)
    for fig_path in saved_figs:
        print(f"    Saved {fig_path.relative_to(PROJECT_DIR)}")

    print("\n=== Regression Summary (Gene-level GroupKFold-5) ===")
    print(results["model_comp_df"][["model", "features", "spearman", "pearson", "rmse", "r2"]].to_string(index=False))
    print(
        f"\nLOGO (17 Genes) Ensemble (seq-only): "
        f"Spearman={results['logo_blend_metrics']['spearman']:.4f} "
        f"[{results['logo_blend_metrics']['spearman_ci_low']:.4f}, {results['logo_blend_metrics']['spearman_ci_high']:.4f}], "
        f"RMSE={results['logo_blend_metrics']['rmse']:.4f}, "
        f"Mean gene Spearman={summary['mean_gene_spearman_logo']:.4f}"
    )
    print(
        f"Azimuth Ref. column (published benchmark): "
        f"Spearman={results['azimuth_metrics']['spearman']:.4f}, "
        f"RMSE={results['azimuth_metrics']['rmse']:.4f}"
    )

    print("\n=== Split Leakage Check (Spearman rho) ===")
    print(results["leakage_df"].pivot(index="model", columns="split", values="spearman").round(4).to_string())

    print("\n=== Classification Summary (GroupKFold-5) ===")
    print(results["cls_df"][["model", "roc_auc", "pr_auc", "f1_at_0_5", "brier"]].to_string(index=False))
    print(f"GradientBoosting Random Stratified-5 AUC: {results['gb_rand_auc']:.4f}")
    print("\nDone! Outputs written to:", out_dir)


if __name__ == "__main__":
    main()
