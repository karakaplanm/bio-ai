"""Tüm pipeline: python main.py --csv data/Leukemia_GSE28497.csv [--annotation data/GPL96.annot.txt]"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.data import load, short_names
from src.evaluate import (SEEDS, bootstrap_f1, confusion_sum, leaky_cv, metrics_for, run_cv, summarize)
from src.genes import (add_symbols, chromosome_enrichment, load_annotation, positive_controls, rank_table,
                       stable_table)
from src.models import MODEL_NAMES

FIG = "reports/figures"
TAB = "reports/tables"
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def main(csv, annotation):
    X, y, probes, _ = load(csv)
    classes = sorted(set(y), key=lambda c: -(y == c).sum())
    sn = dict(zip(classes, short_names(classes)))
    print("shape", X.shape, {c: int((y == c).sum()) for c in classes})

    # 1) Ana değerlendirme (protocol.md'deki sabit ayarlarla)
    out = run_cv(X, y, classes, k=100)
    table = summarize(out, y, classes)
    ci, diffs = bootstrap_f1(out, y, classes)
    best = max(MODEL_NAMES, key=lambda m: table[m]["macro_f1"]["mean"])
    print({m: round(table[m]["macro_f1"]["mean"], 3) for m in MODEL_NAMES}, "best:", best)

    # 2) Kontroller
    rng = np.random.default_rng(0)
    y_perm = rng.permutation(y)
    perm_out = run_cv(X, y_perm, classes, names=["SVM"], k=100, seeds=SEEDS[:1])
    perm_f1 = metrics_for(y_perm, perm_out["SVM"]["pred"][0], perm_out["SVM"]["score"][0], classes)["macro_f1"]
    leaky_mean, leaky_each = leaky_cv(X, y, classes)

    # 3) Gen sayısı duyarlılığı (keşifsel, SVM)
    ks = [10, 50, 100, 500]
    k_res = {}
    for k in ks:
        o = run_cv(X, y, classes, names=["SVM"], k=k)
        t = summarize(o, y, classes, names=["SVM"])["SVM"]["macro_f1"]
        k_res[k] = t

    # 4) Gen tablosu (tüm veri, yalnızca yorum için) + CV seçilme sıklığı
    sel_freq = out["_sel_freq"]
    gt = rank_table(X, y, probes, classes, top=10, sel_freq=sel_freq)
    if annotation and os.path.exists(annotation):
        gt = add_symbols(gt, load_annotation(annotation))
    gt.to_csv(f"{TAB}/top_probes_per_subtype.csv", index=False)
    st, n_stable = stable_table(X, y, probes, classes, sel_freq)
    if annotation and os.path.exists(annotation):
        st = add_symbols(st, load_annotation(annotation))
    st.to_csv(f"{TAB}/stable_probes_used_by_model.csv", index=False)
    print("probes selected in >=90% of folds:", n_stable)
    if annotation and os.path.exists(annotation):
        ann = load_annotation(annotation)
        ce = chromosome_enrichment(X, y, probes, classes, ann)
        ce.to_csv(f"{TAB}/chromosome_enrichment_exploratory.csv", index=False)
        pc = positive_controls(X, y, probes, classes, ann, "B-CELL_ALL_MLL", ["HOXA9", "MEIS1", "FLT3", "PROM1", "CSPG4"])
        pc.to_csv(f"{TAB}/mll_positive_controls.csv", index=False)

    # ---- metrics.json
    result = {
        "n_samples": int(X.shape[0]), "n_probes": int(X.shape[1]),
        "class_counts": {c: int((y == c).sum()) for c in classes},
        "design": {"cv": "stratified 10-fold", "repeats": SEEDS, "selection": "ANOVA F, k=100, inside folds"},
        "models": table,
        "macro_f1_bootstrap_95ci": ci,
        "paired_macro_f1_diff_95ci": diffs,
        "best_model": best,
        "n_probes_selected_in_90pct_of_folds": n_stable,
        "permutation_control_macro_f1": perm_f1,
        "leaky_selection_macro_f1_mean": leaky_mean,
        "leaky_selection_macro_f1_each_repeat": leaky_each,
        "k_sensitivity_svm_macro_f1": {str(k): v for k, v in k_res.items()},
    }
    with open("reports/metrics.json", "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    # ---- tablolar
    rows = []
    for m in MODEL_NAMES:
        rows.append({
            "model": m,
            "accuracy": f"{table[m]['acc']['mean']:.3f}",
            "macro_F1": f"{table[m]['macro_f1']['mean']:.3f}",
            "macro_F1_95CI_bootstrap": f"[{ci[m][0]:.3f}, {ci[m][1]:.3f}]",
            "macro_F1_repeat_range": f"[{table[m]['macro_f1']['min']:.3f}, {table[m]['macro_f1']['max']:.3f}]",
            "macro_AUC": f"{table[m]['macro_auc']['mean']:.3f}",
        })
    pd.DataFrame(rows).to_csv(f"{TAB}/model_comparison.csv", index=False)
    rec = pd.DataFrame({m: table[m]["recall"] for m in MODEL_NAMES}).round(3)
    rec.index = [sn[c] for c in rec.index]
    rec.to_csv(f"{TAB}/per_class_recall.csv")

    # ---- şekiller
    # a) sınıf dağılımı + PCA
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    counts = [int((y == c).sum()) for c in classes]
    ax[0].barh([sn[c] for c in classes][::-1], counts[::-1], color="#4c78a8")
    for i, v in enumerate(counts[::-1]):
        ax[0].text(v + 1, i, str(v), va="center")
    ax[0].set_xlabel("hasta sayısı"); ax[0].set_title("Sınıf dağılımı (n=281)")
    var_idx = np.argsort(X.var(axis=0))[-2000:]
    Z = StandardScaler().fit_transform(X[:, var_idx])
    pc = PCA(2, random_state=0).fit(Z)
    P = pc.transform(Z)
    cmap = plt.get_cmap("tab10")
    for i, c in enumerate(classes):
        m = y == c
        ax[1].scatter(P[m, 0], P[m, 1], s=18, color=cmap(i), label=sn[c], alpha=0.85)
    ax[1].set_xlabel(f"PC1 ({pc.explained_variance_ratio_[0]*100:.1f}%)")
    ax[1].set_ylabel(f"PC2 ({pc.explained_variance_ratio_[1]*100:.1f}%)")
    ax[1].set_title("PCA (en değişken 2000 prob; betimleyici)"); ax[1].legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout(); fig.savefig(f"{FIG}/eda_class_pca.png", dpi=160); plt.close(fig)

    # b) model karşılaştırma (makro F1 + bootstrap CI)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    mu = [table[m]["macro_f1"]["mean"] for m in MODEL_NAMES]
    err = [[mu[i] - ci[m][0] for i, m in enumerate(MODEL_NAMES)], [ci[m][1] - mu[i] for i, m in enumerate(MODEL_NAMES)]]
    ax.bar(MODEL_NAMES, mu, yerr=err, capsize=5, color="#4c78a8")
    ax.set_ylim(0, 1); ax.set_ylabel("makro F1"); ax.set_title("Model karşılaştırması (%95 bootstrap GA)")
    for i, v in enumerate(mu):
        ax.text(i, 0.03, f"{v:.3f}", ha="center", color="white")
    fig.tight_layout(); fig.savefig(f"{FIG}/model_comparison.png", dpi=160); plt.close(fig)

    # c) confusion matrix (en iyi model; 3 tekrar toplam, satır normalize)
    cm = confusion_sum(out, best, y, classes)
    cmn = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    lab = [sn[c] for c in classes]
    ax.set_xticks(range(7)); ax.set_xticklabels(lab, rotation=40, ha="right")
    ax.set_yticks(range(7)); ax.set_yticklabels(lab)
    for i in range(7):
        for j in range(7):
            ax.text(j, i, f"{cmn[i,j]:.2f}", ha="center", va="center", color="white" if cmn[i, j] > 0.5 else "black", fontsize=8)
    ax.set_xlabel("tahmin"); ax.set_ylabel("gerçek"); ax.set_title(f"Confusion matrix — {best} (satır oranı)")
    fig.colorbar(im, fraction=0.046); fig.tight_layout(); fig.savefig(f"{FIG}/confusion_matrix.png", dpi=160); plt.close(fig)

    # d) k duyarlılığı + sızıntı + permütasyon
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].errorbar(ks, [k_res[k]["mean"] for k in ks],
                   yerr=[[k_res[k]["mean"] - k_res[k]["min"] for k in ks], [k_res[k]["max"] - k_res[k]["mean"] for k in ks]],
                   marker="o", capsize=4, color="#4c78a8")
    ax.flat[0].set_xscale("log"); ax[0].set_xlabel("seçilen gen sayısı (k)"); ax[0].set_ylabel("makro F1 (SVM)")
    ax[0].set_title("Gen sayısı duyarlılığı (tekrar min–maks)"); ax[0].set_ylim(0, 1)
    labels = ["Doğru (kat içi seçim)", "Sızıntılı (tüm veride seçim)", "Etiketler karıştırılmış"]
    vals = [table["SVM"]["macro_f1"]["mean"], leaky_mean, perm_f1]
    ax[1].bar(labels, vals, color=["#4c78a8", "#e45756", "#9d9d9d"])
    for i, v in enumerate(vals):
        ax[1].text(i, v + 0.02, f"{v:.3f}", ha="center")
    ax[1].set_ylim(0, 1.1); ax[1].set_ylabel("makro F1 (SVM)"); ax[1].set_title("Kontroller")
    plt.setp(ax[1].get_xticklabels(), rotation=15, ha="right", fontsize=8)
    fig.tight_layout(); fig.savefig(f"{FIG}/controls_and_k.png", dpi=160); plt.close(fig)

    # e) üst probların ısı haritası (her alt tipten ilk 4)
    sel_probes = []
    for c in classes:
        sel_probes += list(gt[gt.subtype == c].sort_values("rank").probe.head(4))
    idx = [list(probes).index(p) for p in dict.fromkeys(sel_probes)]
    order = np.argsort([classes.index(c) for c in y], kind="stable")
    H = X[order][:, idx]
    H = (H - H.mean(axis=0)) / H.std(axis=0)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    im = ax.imshow(H.T, aspect="auto", cmap="RdBu_r", vmin=-2.5, vmax=2.5)
    sym = dict(zip(gt.probe, gt.gene_symbol)) if "gene_symbol" in gt else {}
    ylab = [f"{sym[probes[i]].split('///')[0]} ({probes[i]})" if probes[i] in sym else probes[i] for i in idx]
    ax.set_yticks(range(len(idx))); ax.set_yticklabels(ylab, fontsize=6)
    bounds = np.cumsum([int((y == c).sum()) for c in classes])
    for b in bounds[:-1]:
        ax.axvline(b - 0.5, color="k", lw=0.8)
    mids = bounds - np.array([int((y == c).sum()) for c in classes]) / 2
    ax.set_xticks(mids); ax.set_xticklabels([sn[c] for c in classes], rotation=20, fontsize=8)
    ax.set_title("Alt tip başına en ayırt edici 4 prob (z-skor; tüm veri, betimleyici)")
    fig.colorbar(im, fraction=0.02); fig.tight_layout(); fig.savefig(f"{FIG}/top_probes_heatmap.png", dpi=160); plt.close(fig)
    print("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/Leukemia_GSE28497.csv")
    ap.add_argument("--annotation", default=None)
    a = ap.parse_args()
    main(a.csv, a.annotation)
