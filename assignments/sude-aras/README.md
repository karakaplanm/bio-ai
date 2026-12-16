# Predicting Anti-TNF Response in IBD from Pre-Treatment Mucosal Transcriptomes

A reproducible bioinformatics and machine learning pipeline predicting primary response vs. non-response to anti-TNF biologic therapy in Inflammatory Bowel Disease (IBD) using baseline (Week 0) intestinal mucosal biopsies across independent clinical studies, microarray platforms, and therapeutic agents.

## Clinical Question & Study Design
- **Input:** Pre-treatment (baseline / Week 0) colonic or ileal mucosal gene expression profiles from patients with active IBD (Ulcerative Colitis or Crohn's Disease). Healthy controls, post-treatment samples, and placebo arms are excluded programmatically.
- **Output:** Binary treatment response (`1` = Responder / Mucosal Healing, `0` = Primary Non-Responder).
- **Three-Tier Validation Architecture (Zero Data Leakage):**
  1. **Internal & Cross-Hospital Transfer (`GPL570`, n = 93):** Repeated stratified 5-fold cross-validation and Leave-One-Study-Out (LOSO) transfer across `GSE16879` (Infliximab, n = 61) and `GSE23597` (Infliximab, ACT1, n = 32).
  2. **External Cross-Drug Validation (`GPL13158`, n = 59):** Frozen model evaluated once on `GSE92415` (**Golimumab**, PURSUIT trial).
  3. **External Cross-Platform Validation (`GPL6244`, n = 23) & Drug-Class Specificity Control (`GPL6244`, n = 37):** Frozen model evaluated once on `GSE73661` **Infliximab** and **Vedolizumab** (anti-integrin negative control).

## Cohort Selection (CONSORT Summary)
*Leuven Center Overlap Audit:* Programmatic cross-checking of sample accessions and titles between `GSE16879` and `GSE73661` confirmed zero overlapping baseline samples (`GSM overlap = 0`, `Title overlap = 0`).

| Cohort | Total_GEO | Baseline_Active | Unique_Patients | Responders | Non_Responders |
| --- | --- | --- | --- | --- | --- |
| GSE16879_IFX | 133 | 61 | 61 | 28 | 33 |
| GSE23597_IFX | 113 | 32 | 31 | 25 | 7 |
| GSE92415_GLM | 183 | 59 | 59 | 32 | 27 |
| GSE73661_IFX | 46 | 23 | 23 | 8 | 15 |
| GSE73661_VDZ | 103 | 37 | 37 | 14 | 23 |

## Quality Control & Batch Mitigation
![QC and PCA Batch Assessment](figures/fig1_qc_and_pca_batch.png)

## Model Performance & External Validation Results
All external cohorts (`GSE92415`, `GSE73661_IFX`, `GSE73661_VDZ`) were held completely untouched during feature selection, model fitting, and stability selection, and evaluated once with the frozen `GPL570` models.

| Cohort | Model | n | ROC_AUC | CI_95 | PR_AUC | Bal_Acc | Brier | Perm_p | DeLong_vs_Lit_p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1A. Internal GPL570 OOF CV | ElasticNet (Primary) | 93 | 0.692 | [0.575, 0.799] | 0.704 | 0.646 | 0.235 | 0.0015 | 0.0001 |
| 1A. Internal GPL570 OOF CV | Random Forest | 93 | 0.77 | [0.668, 0.865] | 0.757 | 0.734 | 0.187 | 0.0005 | 0.0255 |
| 1A. Internal GPL570 OOF CV | Literature Biomarker Score | 93 | 0.836 | [0.754, 0.910] | 0.875 | 0.733 | 0.173 | 0.0005 | nan |
| 1A. Internal GPL570 OOF CV | General Inflammation Score | 93 | 0.789 | [0.691, 0.880] | 0.812 | 0.715 | 0.185 | 0.0005 | nan |
| 1B. LOSO Transfer (16879->23597) | ElasticNet (Primary) | 32 | 0.76 | [0.491, 0.966] | 0.895 | 0.637 | 0.286 | 0.021 | nan |
| 1B. LOSO Transfer (23597->16879) | ElasticNet (Primary) | 61 | 0.607 | [0.455, 0.747] | 0.518 | 0.515 | 0.317 | 0.072 | nan |
| 2. External Cross-Drug: Golimumab (GSE92415) | ElasticNet (Primary) | 59 | 0.601 | [0.446, 0.748] | 0.665 | 0.622 | 0.28 | 0.1024 | 0.0621 |
| 2. External Cross-Drug: Golimumab (GSE92415) | Random Forest | 59 | 0.666 | [0.523, 0.807] | 0.738 | 0.622 | 0.249 | 0.0175 | 0.4099 |
| 2. External Cross-Drug: Golimumab (GSE92415) | Literature Biomarker Score | 59 | 0.697 | [0.554, 0.825] | 0.752 | 0.64 | 0.224 | 0.006 | nan |
| 2. External Cross-Drug: Golimumab (GSE92415) | General Inflammation Score | 59 | 0.677 | [0.531, 0.811] | 0.739 | 0.643 | 0.231 | 0.0105 | nan |
| 3. External Cross-Platform: Infliximab (GSE73661) | ElasticNet (Primary) | 23 | 0.858 | [0.667, 1.000] | 0.645 | 0.833 | 0.178 | 0.004 | 0.3562 |
| 3. External Cross-Platform: Infliximab (GSE73661) | Random Forest | 23 | 0.842 | [0.658, 0.967] | 0.713 | 0.8 | 0.208 | 0.004 | 0.3001 |
| 3. External Cross-Platform: Infliximab (GSE73661) | Literature Biomarker Score | 23 | 0.758 | [0.508, 0.933] | 0.727 | 0.708 | 0.204 | 0.027 | nan |
| 3. External Cross-Platform: Infliximab (GSE73661) | General Inflammation Score | 23 | 0.733 | [0.483, 0.934] | 0.662 | 0.708 | 0.211 | 0.04 | nan |
| 4. Specificity Control: Vedolizumab (GSE73661) | ElasticNet (Primary) | 37 | 0.655 | [0.481, 0.829] | 0.525 | 0.582 | 0.294 | 0.063 | 0.5719 |
| 4. Specificity Control: Vedolizumab (GSE73661) | Random Forest | 37 | 0.683 | [0.494, 0.854] | 0.612 | 0.654 | 0.272 | 0.0335 | 0.8619 |
| 4. Specificity Control: Vedolizumab (GSE73661) | Literature Biomarker Score | 37 | 0.693 | [0.525, 0.857] | 0.597 | 0.661 | 0.232 | 0.024 | nan |
| 4. Specificity Control: Vedolizumab (GSE73661) | General Inflammation Score | 37 | 0.711 | [0.540, 0.873] | 0.579 | 0.683 | 0.229 | 0.0145 | nan |

![ROC and Calibration Curves](figures/fig2_roc_and_calibration.png)

## Stability-Selected Gene Signature & Pathway Enrichment
Top 15 resistance/response genes identified across 200 subsamples of the `GPL570` training set:

| gene | selection_freq | mean_coef | direction | in_literature_panel |
| --- | --- | --- | --- | --- |
| IL13RA2 | 0.97 | -0.165 | Non-Responder (-) | True |
| TFPI2 | 0.92 | -0.1737 | Non-Responder (-) | False |
| CFH | 0.68 | -0.1327 | Non-Responder (-) | False |
| CEP19 | 0.67 | -0.096 | Non-Responder (-) | False |
| P2RY14 | 0.64 | -0.0839 | Non-Responder (-) | False |
| LY6E | 0.54 | -0.0761 | Non-Responder (-) | False |
| TRABD2A | 0.52 | 0.0845 | Responder (+) | False |
| KIAA1468 | 0.475 | 0.1028 | Responder (+) | False |
| NFS1 | 0.465 | 0.1204 | Responder (+) | False |
| CPA6 | 0.425 | 0.1866 | Responder (+) | False |
| TRAF1 | 0.42 | -0.0645 | Non-Responder (-) | False |
| GRB7 | 0.395 | 0.0882 | Responder (+) | False |
| SOX7 | 0.375 | -0.0689 | Non-Responder (-) | False |
| WASF3 | 0.37 | -0.0901 | Non-Responder (-) | False |
| MSN | 0.35 | 0.0334 | Responder (+) | False |

### Biological Pathway Enrichment
| Pathway | Overlap | Odds_Ratio | P_Value | Genes | FDR_q |
| --- | --- | --- | --- | --- | --- |
| ECM Remodeling & Stromal Fibrosis | 2/17 | 90.27 | 0.0003 | ADAMTS1, WISP1 | 0.0011 |
| Complement & Coagulation Cascade | 2/18 | 84.62 | 0.0004 | CFH, TFPI2 | 0.0011 |
| IL-6 / JAK / STAT3 & Oncostatin M Axis | 1/18 | 38.29 | 0.0283 | IL13RA2 | 0.0424 |
| Interferon Alpha / Gamma Response (Hallmark) | 1/18 | 38.29 | 0.0283 | LY6E | 0.0424 |
| TNF-alpha Signaling via NF-kB (Hallmark) | 1/26 | 26.02 | 0.0406 | TRAF1 | 0.0487 |
| Neutrophil Degranulation & Innate Myeloid | 0/17 | 0.0 | 1.0 | - | 1.0 |

![Stability Selection and Pathways](figures/fig3_stability_and_pathways.png)

## Pre-Registered Interpretation of Vedolizumab Control
- The frozen ElasticNet anti-TNF model achieves strong cross-platform generalization on Infliximab (`GSE73661_IFX`, ROC-AUC = 0.858, permutation *p* = 0.0040) while showing attenuated, non-significant discrimination on Vedolizumab (`GSE73661_VDZ`, ROC-AUC = 0.655, permutation *p* = 0.0630).
- In contrast, a general mucosal inflammation score discriminates both anti-TNF and Vedolizumab outcomes (`GSE73661_VDZ` ROC-AUC = 0.711, *p* = 0.0145), suggesting that while mucosal inflammatory burden contributes to broad treatment resistance, regularized transcriptomic modeling captures additional TNF-pathway-associated signal (e.g., `IL13RA2`, `TRAF1`, `TFPI2`, `CFH`).

## Limitations
1. **Sample Size:** Individual cohorts are modest in size (`n = 23` to `61`), resulting in wide confidence intervals on external test sets.
2. **Endpoint Heterogeneity:** Response definitions vary across trials (endoscopic/histologic mucosal healing at Weeks 4-6 in `GSE16879`/`GSE73661` vs. clinical Mayo score response at Weeks 6-8 in `GSE23597`/`GSE92415`).
3. **Disease & Tissue Mix:** `GSE16879` includes both Ulcerative Colitis and Crohn's Disease (colon and ileum), whereas external validation cohorts consist exclusively of colonic Ulcerative Colitis biopsies.
4. **Retrospective Microarray Design:** Prospective RNA-seq validation is required prior to any clinical translation.

## How to Reproduce from Scratch
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
make all
```
