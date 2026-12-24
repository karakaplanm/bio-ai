"""Model training, biological-split validation, bootstrap CIs, and motif analysis."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut, StratifiedKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import BASES, FeatureBundle, position_label

RANDOM_STATE = 42


def safe_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if np.std(y_pred) < 1e-12 or np.std(y_true) < 1e-12:
        return 0.0
    return float(spearmanr(y_true, y_pred).statistic)


def safe_pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if np.std(y_pred) < 1e-12 or np.std(y_true) < 1e-12:
        return 0.0
    return float(pearsonr(y_true, y_pred).statistic)


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn,
    n_boot: int = 1000,
    seed: int = RANDOM_STATE,
) -> tuple[float, float]:
    """Compute percentile 95% bootstrap confidence interval."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals[b] = metric_fn(y_true[idx], y_pred[idx])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 1000) -> dict[str, float]:
    sp = safe_spearman(y_true, y_pred)
    sp_lo, sp_hi = bootstrap_ci(y_true, y_pred, safe_spearman, n_boot=n_boot)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    rmse_lo, rmse_hi = bootstrap_ci(
        y_true,
        y_pred,
        lambda a, b: float(np.sqrt(mean_squared_error(a, b))),
        n_boot=n_boot,
    )
    return {
        "spearman": sp,
        "spearman_ci_low": sp_lo,
        "spearman_ci_high": sp_hi,
        "pearson": safe_pearson(y_true, y_pred),
        "rmse": rmse,
        "rmse_ci_low": rmse_lo,
        "rmse_ci_high": rmse_hi,
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def make_regressors() -> dict[str, Pipeline]:
    """Return regression model pipelines (scaling happens strictly inside CV folds)."""
    return {
        "Dummy (Mean)": Pipeline([("model", DummyRegressor(strategy="mean"))]),
        "Ridge (1-nt motif)": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=500.0)),
        ]),
        "Ridge (Full seq)": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1500.0)),
        ]),
        "ElasticNet (Sparse)": Pipeline([
            ("scaler", StandardScaler()),
            ("model", ElasticNet(alpha=0.015, l1_ratio=0.3, max_iter=5000, random_state=RANDOM_STATE)),
        ]),
        "RandomForest": Pipeline([
            ("model", RandomForestRegressor(
                n_estimators=180,
                max_depth=14,
                min_samples_leaf=5,
                max_features="sqrt",
                n_jobs=1,
                random_state=RANDOM_STATE,
            )),
        ]),
        "GradientBoosting": Pipeline([
            ("model", GradientBoostingRegressor(
                n_estimators=180,
                learning_rate=0.05,
                max_depth=3,
                min_samples_leaf=20,
                subsample=0.8,
                max_features="sqrt",
                random_state=RANDOM_STATE,
            )),
        ]),
        "MLP (Neural Net)": Pipeline([
            ("scaler", StandardScaler()),
            ("model", MLPRegressor(
                hidden_layer_sizes=(64, 32),
                alpha=10.0,
                learning_rate_init=1e-3,
                max_iter=120,
                early_stopping=True,
                n_iter_no_change=12,
                random_state=RANDOM_STATE,
            )),
        ]),
    }


def make_classifiers() -> dict[str, Pipeline]:
    """Return binary classification pipelines for high-efficiency sgRNA selection."""
    return {
        "Dummy (Majority)": Pipeline([("model", DummyClassifier(strategy="most_frequent"))]),
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(C=0.01, max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        "RandomForest": Pipeline([
            ("model", RandomForestClassifier(
                n_estimators=180,
                max_depth=14,
                min_samples_leaf=5,
                max_features="sqrt",
                n_jobs=1,
                random_state=RANDOM_STATE,
            )),
        ]),
        "GradientBoosting": Pipeline([
            ("model", GradientBoostingClassifier(
                n_estimators=160,
                learning_rate=0.05,
                max_depth=3,
                subsample=0.8,
                random_state=RANDOM_STATE,
            )),
        ]),
    }


def run_oof_regression(
    model_builder,
    X: np.ndarray,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Fit a fresh model per fold and return out-of-fold predictions."""
    oof = np.zeros(len(y), dtype=np.float64)
    for tr_idx, va_idx in splits:
        pipe = model_builder()
        pipe.fit(X[tr_idx], y[tr_idx])
        oof[va_idx] = pipe.predict(X[va_idx])
    return oof


def run_oof_classification(
    model_builder,
    X: np.ndarray,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Fit a fresh classifier per fold and return out-of-fold positive probabilities."""
    oof = np.zeros(len(y), dtype=np.float64)
    for tr_idx, va_idx in splits:
        pipe = model_builder()
        pipe.fit(X[tr_idx], y[tr_idx])
        oof[va_idx] = pipe.predict_proba(X[va_idx])[:, 1]
    return oof


def evaluate_all_experiments(
    df: pd.DataFrame,
    bundle: FeatureBundle,
) -> dict[str, Any]:
    """Run regression, ablation, split-leakage, gene-slice, classification, and motif analyses."""
    y_reg = df["score_drug_gene_rank"].to_numpy(dtype=np.float64)
    y_cls = df["score_drug_gene_threshold"].to_numpy(dtype=np.int64)
    groups = df["Target gene"].to_numpy()
    azimuth_ref = df["predictions"].to_numpy(dtype=np.float64)

    # Splits
    gkf = GroupKFold(n_splits=5)
    group5_splits = list(gkf.split(bundle.X_seq_full, y_reg, groups))

    logo = LeaveOneGroupOut()
    logo_splits = list(logo.split(bundle.X_seq_full, y_reg, groups))

    rkf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rand5_splits = list(rkf.split(bundle.X_seq_full, y_reg))

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    strat5_splits = list(skf.split(bundle.X_seq_full, y_cls))

    # 1. Main regression comparison on 5-fold Gene-level GroupKFold (sequence-only)
    oof_preds: dict[str, np.ndarray] = {}
    reg_rows: list[dict[str, Any]] = []

    model_defs = {
        "Dummy (Mean)": (lambda: make_regressors()["Dummy (Mean)"], bundle.X_seq_full, "seq_full"),
        "Ridge (1-nt motif)": (lambda: make_regressors()["Ridge (1-nt motif)"], bundle.X_mono, "mono_1nt"),
        "Ridge (Full seq)": (lambda: make_regressors()["Ridge (Full seq)"], bundle.X_seq_full, "seq_full"),
        "ElasticNet (Sparse)": (lambda: make_regressors()["ElasticNet (Sparse)"], bundle.X_seq_full, "seq_full"),
        "RandomForest": (lambda: make_regressors()["RandomForest"], bundle.X_seq_full, "seq_full"),
        "GradientBoosting": (lambda: make_regressors()["GradientBoosting"], bundle.X_seq_full, "seq_full"),
        "MLP (Neural Net)": (lambda: make_regressors()["MLP (Neural Net)"], bundle.X_seq_full, "seq_full"),
    }

    for name, (builder, X_mat, feat_tag) in model_defs.items():
        print(f"      -> {name} (GroupKFold-5)...", flush=True)
        oof = run_oof_regression(builder, X_mat, y_reg, group5_splits)
        oof_preds[name] = oof
        m = regression_metrics(y_reg, oof)
        reg_rows.append({"model": name, "features": feat_tag, "cv": "GroupKFold-5", **m})

    # Ensemble blend of Ridge (Full seq) + GradientBoosting (simple unweighted avg -> zero overfitting)
    oof_blend_seq = 0.5 * oof_preds["Ridge (Full seq)"] + 0.5 * oof_preds["GradientBoosting"]
    oof_preds["Ensemble (Ridge+GBR)"] = oof_blend_seq
    reg_rows.append({
        "model": "Ensemble (Ridge+GBR)",
        "features": "seq_full",
        "cv": "GroupKFold-5",
        **regression_metrics(y_reg, oof_blend_seq),
    })

    # 2. Ablation: adding Peptide Context (% Peptide & AA Cut pos)
    print("      -> Peptide context ablation (GroupKFold-5)...", flush=True)
    oof_gbr_ctx = run_oof_regression(
        lambda: make_regressors()["GradientBoosting"],
        bundle.X_seq_plus_ctx,
        y_reg,
        group5_splits,
    )
    oof_ridge_ctx = run_oof_regression(
        lambda: make_regressors()["Ridge (Full seq)"],
        bundle.X_seq_plus_ctx,
        y_reg,
        group5_splits,
    )
    oof_blend_ctx = 0.5 * oof_ridge_ctx + 0.5 * oof_gbr_ctx
    oof_preds["Ensemble (Seq+Peptide)"] = oof_blend_ctx
    reg_rows.append({
        "model": "GradientBoosting (+Peptide)",
        "features": "seq+peptide",
        "cv": "GroupKFold-5",
        **regression_metrics(y_reg, oof_gbr_ctx),
    })
    reg_rows.append({
        "model": "Ensemble (Seq+Peptide)",
        "features": "seq+peptide",
        "cv": "GroupKFold-5",
        **regression_metrics(y_reg, oof_blend_ctx),
    })

    # External reference (Azimuth published predictions column)
    azimuth_metrics = regression_metrics(y_reg, azimuth_ref)

    model_comp_df = pd.DataFrame(reg_rows).sort_values("spearman", ascending=False).reset_index(drop=True)

    # 3. Biological data-leakage experiment (Chapter 10: Random vs GroupKFold vs LOGO)
    leakage_rows: list[dict[str, Any]] = []
    for model_name in ["Ridge (Full seq)", "RandomForest", "GradientBoosting"]:
        builder = lambda mn=model_name: make_regressors()[mn]
        for split_label, splits in [
            ("Random KFold-5", rand5_splits),
            ("Gene GroupKFold-5", group5_splits),
            ("LOGO (17 Genes)", logo_splits),
        ]:
            print(f"      -> Leakage check: {model_name} | {split_label}...", flush=True)
            oof_s = run_oof_regression(builder, bundle.X_seq_full, y_reg, splits)
            leakage_rows.append({
                "model": model_name,
                "split": split_label,
                "spearman": safe_spearman(y_reg, oof_s),
                "rmse": float(np.sqrt(mean_squared_error(y_reg, oof_s))),
                "r2": float(r2_score(y_reg, oof_s)),
            })
            if split_label == "LOGO (17 Genes)" and model_name == "Ridge (Full seq)":
                oof_logo_ridge = oof_s
            if split_label == "LOGO (17 Genes)" and model_name == "GradientBoosting":
                oof_logo_gbr = oof_s

    oof_logo_blend = 0.5 * oof_logo_ridge + 0.5 * oof_logo_gbr
    logo_blend_metrics = regression_metrics(y_reg, oof_logo_blend)
    leakage_df = pd.DataFrame(leakage_rows)

    # 4. Per-gene slice error analysis using strict Leave-One-Gene-Out Ensemble OOF predictions
    gene_rows: list[dict[str, Any]] = []
    for gene in sorted(df["Target gene"].unique()):
        mask = groups == gene
        yt = y_reg[mask]
        yp = oof_logo_blend[mask]
        yp_az = azimuth_ref[mask]
        gene_rows.append({
            "gene": gene,
            "n_guides": int(mask.sum()),
            "pos_rate": float(y_cls[mask].mean()),
            "spearman_logo_ensemble": safe_spearman(yt, yp),
            "pearson_logo_ensemble": safe_pearson(yt, yp),
            "mae_logo_ensemble": float(mean_absolute_error(yt, yp)),
            "spearman_azimuth_ref": safe_spearman(yt, yp_az),
        })
    gene_df = pd.DataFrame(gene_rows).sort_values("spearman_logo_ensemble", ascending=False).reset_index(drop=True)

    # 5. Classification task (high-efficiency sgRNA selection: score_drug_gene_threshold)
    cls_oof: dict[str, np.ndarray] = {}
    cls_rows: list[dict[str, Any]] = []
    for cname in ["Dummy (Majority)", "LogisticRegression", "RandomForest", "GradientBoosting"]:
        builder = lambda cn=cname: make_classifiers()[cn]
        proba = run_oof_classification(builder, bundle.X_seq_full, y_cls, group5_splits)
        cls_oof[cname] = proba
        pred_bin = (proba >= 0.5).astype(int)
        auc = float(roc_auc_score(y_cls, proba))
        auc_lo, auc_hi = bootstrap_ci(y_cls, proba, roc_auc_score, n_boot=600)
        ap = float(average_precision_score(y_cls, proba))
        cls_rows.append({
            "model": cname,
            "cv": "GroupKFold-5",
            "roc_auc": auc,
            "roc_auc_ci_low": auc_lo,
            "roc_auc_ci_high": auc_hi,
            "pr_auc": ap,
            "f1_at_0_5": float(f1_score(y_cls, pred_bin, zero_division=0)),
            "brier": float(brier_score_loss(y_cls, proba)),
        })

    # Also compute Random vs Group AUC for GradientBoosting to echo leakage in classification
    gb_rand_proba = run_oof_classification(
        lambda: make_classifiers()["GradientBoosting"],
        bundle.X_seq_full,
        y_cls,
        strat5_splits,
    )
    gb_rand_auc = float(roc_auc_score(y_cls, gb_rand_proba))

    cls_df = pd.DataFrame(cls_rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    best_cls_name = str(cls_df.iloc[0]["model"])
    best_cls_cm = confusion_matrix(y_cls, (cls_oof[best_cls_name] >= 0.5).astype(int)).tolist()

    # 6. Position-specific nucleotide motif weights & empirical log2 enrichment
    # Fit Ridge (1-nt motif) on full dataset strictly for biological interpretation
    ridge_motif = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=500.0))])
    ridge_motif.fit(bundle.X_mono, y_reg)
    coefs = ridge_motif.named_steps["model"].coef_.reshape(30, 4).T  # shape (4, 30)

    # Active (top 25%) vs Inactive (bottom 25%) empirical log2 enrichment
    q75 = np.quantile(y_reg, 0.75)
    q25 = np.quantile(y_reg, 0.25)
    act_mask = y_reg >= q75
    inact_mask = y_reg <= q25
    act_freq = bundle.X_mono[act_mask].mean(axis=0).reshape(30, 4).T
    inact_freq = bundle.X_mono[inact_mask].mean(axis=0).reshape(30, 4).T
    eps = 1e-3
    log2_enrich = np.log2((act_freq + eps) / (inact_freq + eps))

    pos_labels = [position_label(i) for i in range(30)]
    motif_df = pd.DataFrame(coefs, index=list(BASES), columns=pos_labels)
    enrich_df = pd.DataFrame(log2_enrich, index=list(BASES), columns=pos_labels)

    # Feature importance from HistGradientBoosting? Use Ridge (Full seq) top |coef|
    # on biophysical features + single nucleotides for clean interpretability
    ridge_full = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1500.0))])
    ridge_full.fit(bundle.X_seq_full, y_reg)
    full_coefs = pd.Series(ridge_full.named_steps["model"].coef_, index=bundle.names_seq_full)
    top_pos_feats = full_coefs.sort_values(ascending=False).head(12)
    top_neg_feats = full_coefs.sort_values(ascending=True).head(12)

    return {
        "y_reg": y_reg,
        "y_cls": y_cls,
        "groups": groups,
        "azimuth_ref": azimuth_ref,
        "azimuth_metrics": azimuth_metrics,
        "model_comp_df": model_comp_df,
        "oof_preds": oof_preds,
        "oof_logo_blend": oof_logo_blend,
        "logo_blend_metrics": logo_blend_metrics,
        "leakage_df": leakage_df,
        "gene_df": gene_df,
        "cls_df": cls_df,
        "cls_oof": cls_oof,
        "best_cls_name": best_cls_name,
        "best_cls_cm": best_cls_cm,
        "gb_rand_auc": gb_rand_auc,
        "motif_weights_df": motif_df,
        "motif_enrich_df": enrich_df,
        "top_pos_features": {k: float(v) for k, v in top_pos_feats.items()},
        "top_neg_features": {k: float(v) for k, v in top_neg_feats.items()},
    }
