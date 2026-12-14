from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt
import seaborn as sns

PATHWAY_GENE_SETS = {
    "TNF-alpha Signaling via NF-kB (Hallmark)": [
        "TNF", "TRAF1", "TRAF2", "NFKB1", "NFKB2", "RELA", "RELB", "TNFAIP3", "TNFAIP6",
        "BIRC3", "CCL2", "CCL20", "CXCL1", "CXCL2", "CXCL8", "IL1B", "IL6", "PTGS2",
        "ICAM1", "VCAM1", "SOD2", "GADD45B", "IER3", "KLF6", "MAP3K8", "NFKBIA", "SOCS3",
    ],
    "IL-6 / JAK / STAT3 & Oncostatin M Axis": [
        "OSM", "OSMR", "IL6", "IL6ST", "IL6R", "JAK1", "JAK2", "STAT1", "STAT3", "SOCS1",
        "SOCS3", "IL13RA2", "IL1R1", "IL1R2", "CSF2RB", "CSF3R", "PIM1", "BCL3", "IRF1",
    ],
    "Neutrophil Degranulation & Innate Myeloid": [
        "TREM1", "S100A8", "S100A9", "S100A12", "LCN2", "MMP8", "MMP9", "MPO", "ELANE",
        "FCGR3B", "CXCR1", "CXCR2", "FPR1", "FPR2", "ITGAM", "ITGB2", "CEACAM8", "CHI3L1",
    ],
    "Interferon Alpha / Gamma Response (Hallmark)": [
        "LY6E", "ISG15", "IFI6", "IFI27", "IFI44", "IFI44L", "IFIT1", "IFIT2", "IFIT3",
        "IFITM1", "IFITM3", "MX1", "MX2", "OAS1", "OAS2", "STAT1", "IRF1", "IRF7", "GBP1",
    ],
    "Complement & Coagulation Cascade": [
        "CFH", "C1QA", "C1QB", "C1QC", "C3", "C5AR1", "CFB", "CFD", "CFI", "SERPINE1",
        "TFPI2", "PLAUR", "PLAU", "THBD", "PROS1", "F3", "VWF", "A2M",
    ],
    "ECM Remodeling & Stromal Fibrosis": [
        "ADAMTS1", "FAP", "MMP1", "MMP3", "MMP10", "TIMP1", "COL1A1", "COL1A2", "COL3A1",
        "FN1", "POSTN", "WISP1", "PDPN", "THY1", "ACTA2", "LOX", "SPARC", "TGFB1",
    ],
}

def benjamini_hochberg(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    ranked = np.empty(m)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        idx = order[i]
        val = min(prev, pvals[idx] * m / (i + 1))
        ranked[idx] = val
        prev = val
    return [float(x) for x in ranked]

def run_step04_biology_and_figures(root_dir: Path) -> None:
    res_dir = root_dir / "results"
    fig_dir = root_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    stab_df = pd.read_csv(res_dir / "stability_selected_genes.csv")
    preds_df = pd.read_csv(res_dir / "cohort_predictions.csv")
    universe = set(stab_df["gene"])
    sig_genes = set(stab_df[stab_df["selection_freq"] >= 0.30]["gene"])
    print(f"Signature genes (selection_freq >= 0.30): {len(sig_genes)} / {len(universe)}")

    pw_rows = []
    for pw_name, members in PATHWAY_GENE_SETS.items():
        pw_in_univ = set(members) & universe
        if not pw_in_univ:
            continue
        overlap = sorted(sig_genes & pw_in_univ)
        a, b = len(overlap), len(sig_genes) - len(overlap)
        c, d = len(pw_in_univ) - a, len(universe) - len(sig_genes) - (len(pw_in_univ) - a)
        odds, pval = fisher_exact([[a, b], [c, d]], alternative="greater")
        pw_rows.append({"Pathway": pw_name, "Overlap": f"{a}/{len(pw_in_univ)}", "Odds_Ratio": round(float(odds), 2), "P_Value": float(pval), "Genes": ", ".join(overlap) if overlap else "-"})

    pw_df = pd.DataFrame(pw_rows).sort_values("P_Value")
    pw_df["FDR_q"] = [round(x, 4) for x in benjamini_hochberg(pw_df["P_Value"].tolist())]
    pw_df["P_Value"] = pw_df["P_Value"].round(4)
    pw_df.to_csv(res_dir / "pathway_enrichment.csv", index=False)
    print("\n=== PATHWAY ENRICHMENT ===")
    print(pw_df.to_string(index=False))

    sns.set_style("whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=300)
    styles = [
        ("GPL570_OOF_Train", "Internal GPL570 OOF CV (IFX, n=93)", "#1f77b4", "-"),
        ("GSE92415_GLM", "External Cross-Drug: Golimumab (n=59)", "#ff7f0e", "--"),
        ("GSE73661_IFX", "External Cross-Platform: Infliximab (n=23)", "#2ca02c", "-"),
        ("GSE73661_VDZ", "Specificity Control: Vedolizumab (n=37)", "#7f7f7f", ":"),
    ]
    for cid, label, color, ls in styles:
        sub = preds_df[preds_df["cohort"] == cid]
        fpr, tpr, _ = roc_curve(sub["y"], sub["prob_en"])
        axes[0].plot(fpr, tpr, label=f"{label} | AUC={roc_auc_score(sub['y'], sub['prob_en']):.3f}", color=color, linestyle=ls, linewidth=2.2)
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4, linewidth=1)
    axes[0].set_title("A. ROC Curves Across Internal & External Cohorts", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=8.5)

    for cid, label, color, _ in styles[:3]:
        sub = preds_df[preds_df["cohort"] == cid]
        frac_pos, mean_pred = calibration_curve(sub["y"], sub["prob_en"], n_bins=5, strategy="quantile")
        axes[1].plot(mean_pred, frac_pos, marker="o", label=label, color=color, linewidth=2)
    axes[1].plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect Calibration")
    axes[1].set_title("B. Probability Calibration (Anti-TNF Cohorts)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Mean Predicted Probability")
    axes[1].set_ylabel("Observed Responder Fraction")
    axes[1].legend(loc="upper left", fontsize=8.5)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig2_roc_and_calibration.png", dpi=300)
    fig.savefig(fig_dir / "fig2_roc_and_calibration.svg")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), dpi=300)
    top20 = stab_df.head(20).iloc[::-1]
    colors = ["#d62728" if c < 0 else "#1f77b4" for c in top20["mean_coef"]]
    axes[0].barh(top20["gene"], top20["selection_freq"] * 100, color=colors, alpha=0.88)
    axes[0].axvline(30, color="black", linestyle="--", linewidth=1, label="30% Threshold")
    axes[0].set_title("A. Top 20 Stability-Selected Genes", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Selection Frequency (%)")
    axes[0].legend(loc="lower right", fontsize=8.5)

    pw_plot = pw_df.iloc[::-1]
    axes[1].barh(pw_plot["Pathway"], -np.log10(np.maximum(pw_plot["P_Value"], 1e-6)), color="#4c72b0", alpha=0.9)
    axes[1].axvline(-np.log10(0.05), color="#d62728", linestyle="--", linewidth=1.2, label="p = 0.05")
    axes[1].set_title("B. Pathway Enrichment of Signature", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("-log10(P-value)")
    axes[1].legend(loc="lower right", fontsize=8.5)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig3_stability_and_pathways.png", dpi=300)
    fig.savefig(fig_dir / "fig3_stability_and_pathways.svg")
    plt.close(fig)
    print("Saved fig2 and fig3 successfully!")

if __name__ == "__main__":
    run_step04_biology_and_figures(Path(__file__).resolve().parents[2])
