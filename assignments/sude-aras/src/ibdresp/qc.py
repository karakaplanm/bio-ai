from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import seaborn as sns

COHORTS = [
    "GSE16879_IFX",
    "GSE23597_IFX",
    "GSE92415_GLM",
    "GSE73661_IFX",
    "GSE73661_VDZ",
]


def load_all_cohorts(proc_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load processed metadata and raw log2 expression matrices across all cohorts."""
    metas, exprs = [], []
    for c in COHORTS:
        m = pd.read_csv(proc_dir / f"{c}_meta.csv", index_col=0)
        e = pd.read_parquet(proc_dir / f"{c}_expr.parquet")
        metas.append(m)
        exprs.append(e)
    meta_all = pd.concat(metas, axis=0)
    expr_raw = pd.concat(exprs, axis=0)
    return meta_all, expr_raw


def standardize_within_cohort(expr_raw: pd.DataFrame, cohort_series: pd.Series) -> pd.DataFrame:
    """Apply zero-leakage per-cohort, per-gene z-score standardization."""
    out = []
    for c, idx in cohort_series.groupby(cohort_series).groups.items():
        sub = expr_raw.loc[idx]
        z = (sub - sub.mean(axis=0)) / sub.std(axis=0, ddof=1).replace(0, 1.0)
        out.append(z)
    return pd.concat(out, axis=0).loc[expr_raw.index]


def compute_pc_variance_r2(pcs: np.ndarray, labels: pd.Series, var_ratios: np.ndarray) -> float:
    """Compute variance-weighted R^2 of a categorical variable across top 10 PCs (PVCA-style)."""
    codes = pd.Categorical(labels).codes
    design = pd.get_dummies(codes, drop_first=False).values.astype(float)
    r2_weighted = 0.0
    for k in range(min(10, pcs.shape[1])):
        y = pcs[:, k]
        beta, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
        ss_res = np.sum((y - design @ beta) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        r2 = max(0.0, 1.0 - ss_res / max(ss_tot, 1e-12))
        r2_weighted += r2 * var_ratios[k]
    return float(r2_weighted)


def run_step02_qc(root_dir: Path) -> None:
    """Run sample-level QC, class balance summary, PCA batch evaluation, and save QC figures."""
    proc_dir = root_dir / "data" / "processed"
    res_dir = root_dir / "results"
    fig_dir = root_dir / "figures"
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    meta, expr_raw = load_all_cohorts(proc_dir)
    expr_z = standardize_within_cohort(expr_raw, meta["cohort"])

    # 1. Sample-level QC & Outlier Check (z-score of sample medians & IQRs within each cohort)
    sample_medians = expr_raw.median(axis=1)
    sample_iqrs = expr_raw.quantile(0.75, axis=1) - expr_raw.quantile(0.25, axis=1)
    qc_df = meta[["cohort", "platform", "drug", "subtype", "y"]].copy()
    qc_df["median_log2"] = sample_medians
    qc_df["iqr_log2"] = sample_iqrs
    qc_df["median_z_within_cohort"] = qc_df.groupby("cohort")["median_log2"].transform(
        lambda s: (s - s.mean()) / s.std(ddof=1)
    )
    qc_df["outlier_flag"] = qc_df["median_z_within_cohort"].abs() > 3.0
    qc_df.to_csv(res_dir / "sample_qc_metrics.csv")
    print(f"Sample QC Outlier Count (|z| > 3): {int(qc_df['outlier_flag'].sum())} / {len(qc_df)}")

    # 2. Class Balance Table
    bal = (
        meta.groupby(["cohort", "platform", "drug"])["y"]
        .agg(n="count", responders="sum", non_responders=lambda s: int((1 - s).sum()), response_rate="mean")
        .reset_index()
    )
    bal["response_rate"] = (bal["response_rate"] * 100).round(1)
    bal.to_csv(res_dir / "cohort_class_balance.csv", index=False)
    print("\n=== COHORT CLASS BALANCE ===")
    print(bal.to_string(index=False))

    # 3. PCA Before vs After Within-Cohort Standardization
    pca_raw = PCA(n_components=10, random_state=42).fit(expr_raw.values)
    pcs_raw = pca_raw.transform(expr_raw.values)

    pca_z = PCA(n_components=10, random_state=42).fit(expr_z.values)
    pcs_z = pca_z.transform(expr_z.values)

    batch_rows = []
    for stage, pcs, vr in [
        ("Before Standardization (Raw log2)", pcs_raw, pca_raw.explained_variance_ratio_),
        ("After Within-Cohort Z-Score", pcs_z, pca_z.explained_variance_ratio_),
    ]:
        batch_rows.append({
            "Stage": stage,
            "PC1_Var_%": round(vr[0] * 100, 2),
            "PC2_Var_%": round(vr[1] * 100, 2),
            "Silhouette_Cohort": round(float(silhouette_score(pcs[:, :5], meta["cohort"])), 3),
            "Silhouette_Platform": round(float(silhouette_score(pcs[:, :5], meta["platform"])), 3),
            "Silhouette_Response": round(float(silhouette_score(pcs[:, :5], meta["y"])), 3),
            "PVCA_R2_Cohort": round(compute_pc_variance_r2(pcs, meta["cohort"], vr), 4),
            "PVCA_R2_Response": round(compute_pc_variance_r2(pcs, meta["y"], vr), 4),
        })

    batch_df = pd.DataFrame(batch_rows)
    batch_df.to_csv(res_dir / "batch_pca_metrics.csv", index=False)
    print("\n=== PCA & BATCH ASSESSMENT (BEFORE VS AFTER STANDARDIZATION) ===")
    print(batch_df.to_string(index=False))

    # 4. Generate Publication Figure: 3-Panel QC & PCA Batch Panel
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=300)

    # Panel A: Sample median expression by cohort
    sns.boxplot(data=qc_df.reset_index(), x="cohort", y="median_log2", hue="platform", dodge=False, ax=axes[0], palette="Set2")
    axes[0].set_title("A. Sample Median Expression (Raw log2)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Median log2 Expression")
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].legend(title="Platform", fontsize=8)

    # Panel B: PCA before standardization
    plot_raw = pd.DataFrame({"PC1": pcs_raw[:, 0], "PC2": pcs_raw[:, 1], "Cohort": meta["cohort"].values})
    sns.scatterplot(data=plot_raw, x="PC1", y="PC2", hue="Cohort", ax=axes[1], s=45, alpha=0.85, palette="tab10")
    axes[1].set_title(f"B. PCA Before Standardization\n(PC1: {pca_raw.explained_variance_ratio_[0]*100:.1f}%, Silhouette: {batch_rows[0]['Silhouette_Cohort']})", fontsize=10.5, fontweight="bold")
    axes[1].legend(fontsize=7.5, loc="best")

    # Panel C: PCA after within-cohort standardization
    plot_z = pd.DataFrame({
        "PC1": pcs_z[:, 0],
        "PC2": pcs_z[:, 1],
        "Cohort": meta["cohort"].values,
        "Response": meta["y"].map({1: "Responder", 0: "Non-Responder"}).values,
    })
    sns.scatterplot(data=plot_z, x="PC1", y="PC2", hue="Cohort", style="Response", ax=axes[2], s=50, alpha=0.85, palette="tab10")
    axes[2].set_title(f"C. PCA After Within-Cohort Z-Score\n(PC1: {pca_z.explained_variance_ratio_[0]*100:.1f}%, Silhouette: {batch_rows[1]['Silhouette_Cohort']})", fontsize=10.5, fontweight="bold")
    axes[2].legend(fontsize=7, loc="best")

    plt.tight_layout()
    fig.savefig(fig_dir / "fig1_qc_and_pca_batch.png", dpi=300)
    fig.savefig(fig_dir / "fig1_qc_and_pca_batch.svg")
    plt.close(fig)
    print(f"\nSaved QC & PCA figures to: {fig_dir / 'fig1_qc_and_pca_batch.png'}")


if __name__ == "__main__":
    run_step02_qc(Path(__file__).resolve().parents[2])
