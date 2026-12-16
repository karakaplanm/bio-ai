from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
)
from ibdresp.qc import load_all_cohorts, standardize_within_cohort

LIT_RESISTANCE_GENES = ["OSM", "OSMR", "TREM1", "IL13RA2", "IL1B", "S100A8", "S100A9"]
GEN_INFLAMMATION_GENES = ["TNF", "IL6", "CXCL8", "MMP1", "MMP3", "PTGS2", "S100A12"]


def bootstrap_auc_ci(
    y_true: np.ndarray, y_score: np.ndarray, n_boot: int = 1000, seed: int = 42
) -> tuple[float, float, float]:
    """Compute ROC-AUC and 95% stratified bootstrap confidence interval."""
    rng = np.random.RandomState(seed)
    auc_obs = float(roc_auc_score(y_true, y_score))
    aucs = []
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    for _ in range(n_boot):
        b_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        b_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([b_pos, b_neg])
        aucs.append(roc_auc_score(y_true[idx], y_score[idx]))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return auc_obs, float(lo), float(hi)


def permutation_auc_pvalue(
    y_true: np.ndarray, y_score: np.ndarray, n_perm: int = 2000, seed: int = 42
) -> float:
    """Compute one-sided label-permutation p-value for ROC-AUC > 0.5."""
    rng = np.random.RandomState(seed)
    auc_obs = roc_auc_score(y_true, y_score)
    null_aucs = np.empty(n_perm)
    for i in range(n_perm):
        y_perm = rng.permutation(y_true)
        null_aucs[i] = roc_auc_score(y_perm, y_score)
    return float((np.sum(null_aucs >= auc_obs) + 1) / (n_perm + 1))


def delong_roc_test(y_true: np.ndarray, score1: np.ndarray, score2: np.ndarray) -> float:
    """Two-sided DeLong test comparing two correlated ROC-AUCs on the same cohort."""
    pos = y_true == 1
    neg = y_true == 0
    m = int(pos.sum())
    n = int(neg.sum())

    def _structural_components(scores: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        sp = scores[pos][:, None]
        sn = scores[neg][None, :]
        mat = (sp > sn).astype(float) + 0.5 * (sp == sn).astype(float)
        auc = float(mat.mean())
        v10 = mat.mean(axis=1)
        v01 = mat.mean(axis=0)
        return auc, v10, v01

    auc1, v10_1, v01_1 = _structural_components(score1)
    auc2, v10_2, v01_2 = _structural_components(score2)

    s10 = np.cov(v10_1, v10_2, ddof=1)
    s01 = np.cov(v01_1, v01_2, ddof=1)
    var_diff = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / m + (
        s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]
    ) / n
    if var_diff <= 1e-12:
        return 1.0
    z = (auc1 - auc2) / np.sqrt(var_diff)
    return float(2 * stats.norm.sf(abs(z)))


def make_elasticnet_pipe(k: int = 400, C: float = 0.15, l1_ratio: float = 0.3) -> Pipeline:
    """Primary regularized logistic regression pipeline (fit strictly on training data)."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("sel", SelectKBest(f_classif, k=k)),
        (
            "clf",
            LogisticRegression(
                penalty="elasticnet",
                solver="saga",
                C=C,
                l1_ratio=l1_ratio,
                max_iter=3000,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    ])


def make_rf_pipe(k: int = 400) -> Pipeline:
    """Secondary Random Forest benchmark pipeline."""
    return Pipeline([
        ("sel", SelectKBest(f_classif, k=k)),
        (
            "clf",
            RandomForestClassifier(
                n_estimators=300,
                max_depth=5,
                min_samples_leaf=4,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ])


def evaluate_predictions(
    cohort_label: str,
    model_name: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    ref_prob: np.ndarray | None = None,
) -> dict:
    """Compute comprehensive discrimination, calibration, bootstrap CI, permutation, and DeLong metrics."""
    auc, ci_lo, ci_hi = bootstrap_auc_ci(y_true, y_prob, n_boot=1000, seed=42)
    pr_auc = float(average_precision_score(y_true, y_prob))
    ba = float(balanced_accuracy_score(y_true, (y_prob >= 0.5).astype(int)))
    brier = float(brier_score_loss(y_true, np.clip(y_prob, 0.0, 1.0)))
    pval = permutation_auc_pvalue(y_true, y_prob, n_perm=2000, seed=42)
    delong_p = delong_roc_test(y_true, y_prob, ref_prob) if ref_prob is not None else np.nan
    return {
        "Cohort": cohort_label,
        "Model": model_name,
        "n": int(len(y_true)),
        "ROC_AUC": round(auc, 3),
        "CI_95": f"[{ci_lo:.3f}, {ci_hi:.3f}]",
        "PR_AUC": round(pr_auc, 3),
        "Bal_Acc": round(ba, 3),
        "Brier": round(brier, 3),
        "Perm_p": round(pval, 4),
        "DeLong_vs_Lit_p": round(delong_p, 4) if not np.isnan(delong_p) else np.nan,
    }


def run_step03_ml_validation(root_dir: Path) -> None:
    """Train models on GPL570 cohorts, run stability selection, and evaluate frozen models externally."""
    proc_dir = root_dir / "data" / "processed"
    res_dir = root_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    meta, expr_raw = load_all_cohorts(proc_dir)
    expr_z = standardize_within_cohort(expr_raw, meta["cohort"])
    genes = list(expr_z.columns)

    X_all = expr_z.values
    y_all = meta["y"].values
    cohort = meta["cohort"].values
    subtype = meta["subtype"].values

    # Literature & General Inflammation Baseline Scores (higher inflammation/OSM -> non-response y=0)
    lit_genes = [g for g in LIT_RESISTANCE_GENES if g in genes]
    inf_genes = [g for g in GEN_INFLAMMATION_GENES if g in genes]

    def module_prob(raw_score: np.ndarray) -> np.ndarray:
        z = (raw_score - raw_score.mean()) / max(raw_score.std(ddof=1), 1e-8)
        return 1.0 / (1.0 + np.exp(-z))

    lit_probs_all = module_prob(-expr_z[lit_genes].mean(axis=1).values)
    inf_probs_all = module_prob(-expr_z[inf_genes].mean(axis=1).values)

    # 1. Internal Evaluation on GPL570 (GSE16879 + GSE23597, n=93)
    train_mask = np.isin(cohort, ["GSE16879_IFX", "GSE23597_IFX"])
    X_tr, y_tr, c_tr, sub_tr = (
        X_all[train_mask],
        y_all[train_mask],
        cohort[train_mask],
        subtype[train_mask],
    )

    oof_en = np.zeros((5, len(y_tr)))
    oof_rf = np.zeros((5, len(y_tr)))
    for r in range(5):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42 + r)
        for tr_i, va_i in skf.split(X_tr, y_tr):
            m_en = make_elasticnet_pipe(k=400, C=0.15, l1_ratio=0.3).fit(X_tr[tr_i], y_tr[tr_i])
            m_rf = make_rf_pipe(k=400).fit(X_tr[tr_i], y_tr[tr_i])
            oof_en[r, va_i] = m_en.predict_proba(X_tr[va_i])[:, 1]
            oof_rf[r, va_i] = m_rf.predict_proba(X_tr[va_i])[:, 1]

    pm_en_tr = oof_en.mean(axis=0)
    pm_rf_tr = oof_rf.mean(axis=0)

    # Leave-One-Study-Out Transfer on GPL570
    m_16 = make_elasticnet_pipe(k=400, C=0.15, l1_ratio=0.3).fit(
        X_all[cohort == "GSE16879_IFX"], y_all[cohort == "GSE16879_IFX"]
    )
    p_16_to_23 = m_16.predict_proba(X_all[cohort == "GSE23597_IFX"])[:, 1]

    m_23 = make_elasticnet_pipe(k=400, C=0.15, l1_ratio=0.3).fit(
        X_all[cohort == "GSE23597_IFX"], y_all[cohort == "GSE23597_IFX"]
    )
    p_23_to_16 = m_23.predict_proba(X_all[cohort == "GSE16879_IFX"])[:, 1]

    # 2. Freeze Models on Full GPL570 Training Set (n=93) -> Evaluate Once on External Sets
    frozen_en = make_elasticnet_pipe(k=400, C=0.15, l1_ratio=0.3).fit(X_tr, y_tr)
    frozen_rf = make_rf_pipe(k=400).fit(X_tr, y_tr)

    rows = [
        evaluate_predictions("1A. Internal GPL570 OOF CV", "ElasticNet (Primary)", y_tr, pm_en_tr, lit_probs_all[train_mask]),
        evaluate_predictions("1A. Internal GPL570 OOF CV", "Random Forest", y_tr, pm_rf_tr, lit_probs_all[train_mask]),
        evaluate_predictions("1A. Internal GPL570 OOF CV", "Literature Biomarker Score", y_tr, lit_probs_all[train_mask]),
        evaluate_predictions("1A. Internal GPL570 OOF CV", "General Inflammation Score", y_tr, inf_probs_all[train_mask]),
        evaluate_predictions("1B. LOSO Transfer (16879->23597)", "ElasticNet (Primary)", y_all[cohort == "GSE23597_IFX"], p_16_to_23),
        evaluate_predictions("1B. LOSO Transfer (23597->16879)", "ElasticNet (Primary)", y_all[cohort == "GSE16879_IFX"], p_23_to_16),
    ]

    ext_predictions = {}
    for ext_c, ext_label in [
        ("GSE92415_GLM", "2. External Cross-Drug: Golimumab (GSE92415)"),
        ("GSE73661_IFX", "3. External Cross-Platform: Infliximab (GSE73661)"),
        ("GSE73661_VDZ", "4. Specificity Control: Vedolizumab (GSE73661)"),
    ]:
        m_ext = cohort == ext_c
        p_en = frozen_en.predict_proba(X_all[m_ext])[:, 1]
        p_rf = frozen_rf.predict_proba(X_all[m_ext])[:, 1]
        ext_predictions[ext_c] = (y_all[m_ext], p_en, p_rf, lit_probs_all[m_ext])

        rows.append(evaluate_predictions(ext_label, "ElasticNet (Primary)", y_all[m_ext], p_en, lit_probs_all[m_ext]))
        rows.append(evaluate_predictions(ext_label, "Random Forest", y_all[m_ext], p_rf, lit_probs_all[m_ext]))
        rows.append(evaluate_predictions(ext_label, "Literature Biomarker Score", y_all[m_ext], lit_probs_all[m_ext]))
        rows.append(evaluate_predictions(ext_label, "General Inflammation Score", y_all[m_ext], inf_probs_all[m_ext]))

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(res_dir / "model_validation_metrics.csv", index=False)
    print("\n=== FULL MODEL & EXTERNAL VALIDATION RESULTS ===")
    print(metrics_df.to_string(index=False))

    # 3. Subgroup Sensitivity Check inside GPL570 (Colon vs Ileum, UC vs CD)
    sub_rows = []
    for sg_name, sg_mask in [
        ("Colon Biopsies Only (GPL570)", np.array(["Colon" in s for s in sub_tr])),
        ("Ulcerative Colitis Only (GPL570)", np.array([s.startswith("UC_") for s in sub_tr])),
        ("Crohn's Disease Only (GSE16879)", np.array([s.startswith("CD_") for s in sub_tr])),
    ]:
        sub_rows.append({
            "Subgroup": sg_name,
            "n": int(sg_mask.sum()),
            "Responders": int(y_tr[sg_mask].sum()),
            "OOF_ROC_AUC": round(float(roc_auc_score(y_tr[sg_mask], pm_en_tr[sg_mask])), 3),
        })
    sub_df = pd.DataFrame(sub_rows)
    sub_df.to_csv(res_dir / "subgroup_sensitivity.csv", index=False)
    print("\n=== SUBGROUP SENSITIVITY ANALYSIS ===")
    print(sub_df.to_string(index=False))

    # 4. Stability Selection (200 Subsamples of Training Data)
    rng = np.random.RandomState(42)
    n_boot_stab = 200
    sel_counts = np.zeros(len(genes))
    coef_sums = np.zeros(len(genes))

    for _ in range(n_boot_stab):
        idx = rng.choice(len(y_tr), size=int(0.8 * len(y_tr)), replace=False)
        if len(np.unique(y_tr[idx])) < 2:
            continue
        m_sub = make_elasticnet_pipe(k=400, C=0.15, l1_ratio=0.3).fit(X_tr[idx], y_tr[idx])
        sel_idx = m_sub.named_steps["sel"].get_support(indices=True)
        coefs = m_sub.named_steps["clf"].coef_[0]
        nonzero = np.abs(coefs) > 1e-6
        active_idx = sel_idx[nonzero]
        sel_counts[active_idx] += 1
        coef_sums[active_idx] += coefs[nonzero]

    stab_df = pd.DataFrame({
        "gene": genes,
        "selection_freq": np.round(sel_counts / n_boot_stab, 4),
        "mean_coef": np.round(coef_sums / np.maximum(sel_counts, 1), 4),
        "direction": np.where(coef_sums > 0, "Responder (+)", np.where(coef_sums < 0, "Non-Responder (-)", "None")),
        "in_literature_panel": [g in LIT_RESISTANCE_GENES for g in genes],
    }).sort_values(["selection_freq", "mean_coef"], ascending=[False, True])

    stab_df.to_csv(res_dir / "stability_selected_genes.csv", index=False)
    print("\n=== TOP 25 STABILITY-SELECTED SIGNATURE GENES (200 SUBSAMPLES) ===")
    print(stab_df.head(25).to_string(index=False))

    # Save out-of-fold and frozen external predictions for calibration & ROC plotting in Step 04
    pred_records = []
    for gsm_id, y_val, p_val in zip(meta.index[train_mask], y_tr, pm_en_tr):
        pred_records.append({"gsm": gsm_id, "cohort": "GPL570_OOF_Train", "y": int(y_val), "prob_en": float(p_val)})
    for ext_c, (y_e, p_e, p_r, p_l) in ext_predictions.items():
        for gsm_id, y_val, pe_val, pr_val, pl_val in zip(meta.index[cohort == ext_c], y_e, p_e, p_r, p_l):
            pred_records.append({
                "gsm": gsm_id,
                "cohort": ext_c,
                "y": int(y_val),
                "prob_en": float(pe_val),
                "prob_rf": float(pr_val),
                "prob_lit": float(pl_val),
            })
    pd.DataFrame(pred_records).to_csv(res_dir / "cohort_predictions.csv", index=False)


if __name__ == "__main__":
    run_step03_ml_validation(Path(__file__).resolve().parents[2])
