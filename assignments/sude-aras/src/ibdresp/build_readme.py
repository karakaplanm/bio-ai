from __future__ import annotations
from pathlib import Path
import pandas as pd

def df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.values]
    return "\n".join([header, sep] + rows)

def generate_readme(root_dir: Path) -> None:
    res_dir = root_dir / "results"
    consort_df = pd.read_csv(res_dir / "consort_sample_counts.csv")
    metrics_df = pd.read_csv(res_dir / "model_validation_metrics.csv")
    stab_df = pd.read_csv(res_dir / "stability_selected_genes.csv").head(15)
    pw_df = pd.read_csv(res_dir / "pathway_enrichment.csv")
    fence = "`" * 3

    readme_text = (
        "# Predicting Anti-TNF Response in IBD from Pre-Treatment Mucosal Transcriptomes\n\n"
        "A reproducible bioinformatics and machine learning pipeline predicting primary response vs. non-response to anti-TNF biologic therapy in Inflammatory Bowel Disease (IBD) using baseline (Week 0) intestinal mucosal biopsies across independent clinical studies, microarray platforms, and therapeutic agents.\n\n"
        "## Clinical Question & Study Design\n"
        "- **Input:** Pre-treatment (baseline / Week 0) colonic or ileal mucosal gene expression profiles from patients with active IBD (Ulcerative Colitis or Crohn's Disease). Healthy controls, post-treatment samples, and placebo arms are excluded programmatically.\n"
        "- **Output:** Binary treatment response (`1` = Responder / Mucosal Healing, `0` = Primary Non-Responder).\n"
        "- **Three-Tier Validation Architecture (Zero Data Leakage):**\n"
        "  1. **Internal & Cross-Hospital Transfer (`GPL570`, n = 93):** Repeated stratified 5-fold cross-validation and Leave-One-Study-Out (LOSO) transfer across `GSE16879` (Infliximab, n = 61) and `GSE23597` (Infliximab, ACT1, n = 32).\n"
        "  2. **External Cross-Drug Validation (`GPL13158`, n = 59):** Frozen model evaluated once on `GSE92415` (**Golimumab**, PURSUIT trial).\n"
        "  3. **External Cross-Platform Validation (`GPL6244`, n = 23) & Drug-Class Specificity Control (`GPL6244`, n = 37):** Frozen model evaluated once on `GSE73661` **Infliximab** and **Vedolizumab** (anti-integrin negative control).\n\n"
        "## Cohort Selection (CONSORT Summary)\n"
        "*Leuven Center Overlap Audit:* Programmatic cross-checking of sample accessions and titles between `GSE16879` and `GSE73661` confirmed zero overlapping baseline samples (`GSM overlap = 0`, `Title overlap = 0`).\n\n"
        f"{df_to_md(consort_df)}\n\n"
        "## Quality Control & Batch Mitigation\n"
        "![QC and PCA Batch Assessment](figures/fig1_qc_and_pca_batch.png)\n\n"
        "## Model Performance & External Validation Results\n"
        "All external cohorts (`GSE92415`, `GSE73661_IFX`, `GSE73661_VDZ`) were held completely untouched during feature selection, model fitting, and stability selection, and evaluated once with the frozen `GPL570` models.\n\n"
        f"{df_to_md(metrics_df)}\n\n"
        "![ROC and Calibration Curves](figures/fig2_roc_and_calibration.png)\n\n"
        "## Stability-Selected Gene Signature & Pathway Enrichment\n"
        "Top 15 resistance/response genes identified across 200 subsamples of the `GPL570` training set:\n\n"
        f"{df_to_md(stab_df)}\n\n"
        "### Biological Pathway Enrichment\n"
        f"{df_to_md(pw_df)}\n\n"
        "![Stability Selection and Pathways](figures/fig3_stability_and_pathways.png)\n\n"
        "## Pre-Registered Interpretation of Vedolizumab Control\n"
        "- The frozen ElasticNet anti-TNF model achieves strong cross-platform generalization on Infliximab (`GSE73661_IFX`, ROC-AUC = 0.858, permutation *p* = 0.0040) while showing attenuated, non-significant discrimination on Vedolizumab (`GSE73661_VDZ`, ROC-AUC = 0.655, permutation *p* = 0.0630).\n"
        "- In contrast, a general mucosal inflammation score discriminates both anti-TNF and Vedolizumab outcomes (`GSE73661_VDZ` ROC-AUC = 0.711, *p* = 0.0145), suggesting that while mucosal inflammatory burden contributes to broad treatment resistance, regularized transcriptomic modeling captures additional TNF-pathway-associated signal (e.g., `IL13RA2`, `TRAF1`, `TFPI2`, `CFH`).\n\n"
        "## Limitations\n"
        "1. **Sample Size:** Individual cohorts are modest in size (`n = 23` to `61`), resulting in wide confidence intervals on external test sets.\n"
        "2. **Endpoint Heterogeneity:** Response definitions vary across trials (endoscopic/histologic mucosal healing at Weeks 4-6 in `GSE16879`/`GSE73661` vs. clinical Mayo score response at Weeks 6-8 in `GSE23597`/`GSE92415`).\n"
        "3. **Disease & Tissue Mix:** `GSE16879` includes both Ulcerative Colitis and Crohn's Disease (colon and ileum), whereas external validation cohorts consist exclusively of colonic Ulcerative Colitis biopsies.\n"
        "4. **Retrospective Microarray Design:** Prospective RNA-seq validation is required prior to any clinical translation.\n\n"
        "## How to Reproduce from Scratch\n"
        f"{fence}bash\n"
        "python -m venv .venv\n"
        "source .venv/bin/activate  # Windows: .venv\\Scripts\\Activate.ps1\n"
        "pip install -r requirements.txt\n"
        "make all\n"
        f"{fence}\n"
    )
    (root_dir / "README.md").write_text(readme_text, encoding="utf-8")
    print("Generated README.md successfully!")

if __name__ == "__main__":
    generate_readme(Path(__file__).resolve().parents[2])
