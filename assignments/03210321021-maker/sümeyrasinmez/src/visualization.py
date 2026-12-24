"""Publication-grade visualizations for the CRISPR/Cas9 sgRNA efficiency project."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "crispr_mpl_cache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import precision_recall_curve, roc_curve

sns.set_theme(style="whitegrid", context="notebook")
PALETTE = {
    "primary": "#1D4E89",
    "secondary": "#00B2CA",
    "accent": "#F79256",
    "danger": "#C84B31",
    "success": "#2A9D8F",
    "muted": "#6C757D",
}


def save_all_figures(
    df: pd.DataFrame,
    bio_df: pd.DataFrame,
    results: dict[str, Any],
    figures_dir: str | Path,
) -> list[Path]:
    out = Path(figures_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    saved.append(_plot_eda(df, bio_df, out / "01_eda_distributions.png"))
    saved.append(_plot_model_comparison(results, out / "02_model_comparison_cv.png"))
    saved.append(_plot_split_leakage(results, out / "03_split_leakage_analysis.png"))
    saved.append(_plot_motif_heatmap(results, out / "04_position_motif_heatmap.png"))
    saved.append(_plot_actual_vs_predicted(results, out / "05_actual_vs_predicted.png"))
    saved.append(_plot_gene_slice(results, out / "06_gene_slice_error_analysis.png"))
    saved.append(_plot_classification(results, out / "07_classification_roc_pr.png"))
    return saved


def _plot_eda(df: pd.DataFrame, bio_df: pd.DataFrame, path: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))

    # 1. Target distribution
    ax = axes[0, 0]
    sns.histplot(df["score_drug_gene_rank"], bins=35, kde=True, color=PALETTE["primary"], ax=ax)
    ax.axvline(df["score_drug_gene_rank"].mean(), color=PALETTE["danger"], linestyle="--", linewidth=1.8, label=f"Ortalama = {df['score_drug_gene_rank'].mean():.3f}")
    ax.set_title("sgRNA Etkinlik Skoru Dağılımı (score_drug_gene_rank)", fontweight="bold")
    ax.set_xlabel("Normalize Etkinlik Skoru [0-1]")
    ax.set_ylabel("sgRNA Sayısı")
    ax.legend()

    # 2. Guides per gene
    ax = axes[0, 1]
    gene_counts = df["Target gene"].value_counts().sort_values()
    colors = [PALETTE["secondary"] if v < 300 else PALETTE["primary"] for v in gene_counts.values]
    ax.barh(gene_counts.index, gene_counts.values, color=colors)
    ax.set_title("Hedef Gene Göre sgRNA Sayısı (17 Gen)", fontweight="bold")
    ax.set_xlabel("sgRNA Sayısı")
    ax.set_ylabel("")
    for i, v in enumerate(gene_counts.values):
        ax.text(v + 8, i, str(v), va="center", fontsize=8.5)

    # 3. GC% vs activity
    ax = axes[1, 0]
    tmp = pd.DataFrame({
        "gc_pct": (bio_df["gc_spacer"] * 100).round(0),
        "score": df["score_drug_gene_rank"].values,
    })
    gc_bins = pd.cut(tmp["gc_pct"], bins=[0, 30, 40, 50, 60, 70, 80, 100])
    binned = tmp.groupby(gc_bins, observed=False)["score"].agg(["mean", "sem", "count"]).reset_index()
    x = np.arange(len(binned))
    ax.bar(x, binned["mean"], yerr=binned["sem"].fillna(0) * 1.96, color=PALETTE["success"], alpha=0.85, capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels([str(c) for c in binned["gc_pct"]], rotation=20)
    ax.set_title("Spacer GC% İçeriği ve Ortalama Aktivite (±%95 GA)", fontweight="bold")
    ax.set_xlabel("Spacer GC% Aralığı")
    ax.set_ylabel("Ortalama Etkinlik Skoru")
    for xi, row in binned.iterrows():
        if row["count"] > 0:
            err_top = float(row["sem"] * 1.96) if pd.notna(row["sem"]) else 0.0
            ax.text(xi, row["mean"] + err_top + 0.014, f"n={int(row['count'])}", ha="center", va="bottom", fontsize=7.5)
    ax.set_ylim(0, max(0.65, float((binned["mean"] + binned["sem"].fillna(0) * 1.96).max()) + 0.07))

    # 4. Binary class balance by drug condition
    ax = axes[1, 1]
    drug_counts = df.groupby(["drug", "score_drug_gene_threshold"]).size().unstack(fill_value=0)
    drug_counts.plot(kind="bar", stacked=True, color=[PALETTE["muted"], PALETTE["accent"]], ax=ax)
    ax.set_title("Tarama Koşuluna Göre Etkinlik Sınıf Dağılımı", fontweight="bold")
    ax.set_xlabel("Koşul (drug)")
    ax.set_ylabel("sgRNA Sayısı")
    ax.tick_params(axis="x", rotation=25)
    ax.legend(title="Yüksek Etkinlik", labels=["0 (Düşük)", "1 (Yüksek)"])

    fig.suptitle("Doench et al. (2016) SpCas9 Veri Seti Keşifsel Analizi (n = 5.310)", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_model_comparison(results: dict[str, Any], path: Path) -> Path:
    comp = results["model_comp_df"].copy().sort_values("spearman", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.2))

    # Spearman rho with 95% bootstrap CI
    ax = axes[0]
    y_pos = np.arange(len(comp))
    colors = []
    for feat in comp["features"]:
        if feat == "seq+peptide":
            colors.append(PALETTE["accent"])
        elif feat == "mono_1nt":
            colors.append(PALETTE["secondary"])
        else:
            colors.append(PALETTE["primary"])
    err_low = comp["spearman"] - comp["spearman_ci_low"]
    err_high = comp["spearman_ci_high"] - comp["spearman"]
    ax.barh(y_pos, comp["spearman"], xerr=[err_low, err_high], color=colors, capsize=3, alpha=0.9)
    ax.axvline(results["azimuth_metrics"]["spearman"], color=PALETTE["danger"], linestyle="--", linewidth=1.8,
               label=f"Azimuth Ref. (ρ={results['azimuth_metrics']['spearman']:.3f})*")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(comp["model"])
    ax.set_xlabel("Spearman Korelasyonu (ρ) — %95 Bootstrap GA")
    ax.set_title("Gen Bazlı GroupKFold-5 Spearman ρ", fontweight="bold")
    ax.set_xlim(-0.08, 0.72)
    for i, val in enumerate(comp["spearman"]):
        ax.text(max(val, 0) + 0.025, i, f"{val:.3f}", va="center", fontsize=8.5)
    ax.legend(loc="lower right", fontsize=8.5)

    # RMSE
    ax = axes[1]
    ax.barh(y_pos, comp["rmse"], color=colors, alpha=0.9)
    ax.axvline(results["azimuth_metrics"]["rmse"], color=PALETTE["danger"], linestyle="--", linewidth=1.8,
               label=f"Azimuth Ref. (RMSE={results['azimuth_metrics']['rmse']:.3f})*")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([""] * len(comp))
    ax.set_xlabel("RMSE (Düşük = Daha İyi)")
    ax.set_title("Gen Bazlı GroupKFold-5 RMSE", fontweight="bold")
    for i, val in enumerate(comp["rmse"]):
        ax.text(val + 0.004, i, f"{val:.3f}", va="center", fontsize=8.5)
    ax.legend(loc="lower right", fontsize=8.5)

    fig.suptitle("Model Karşılaştırması: Dizi-Tabanlı ve Peptit Bağlamlı Modeller", fontsize=13.5, fontweight="bold", y=1.01)
    fig.text(0.5, -0.02, "*Azimuth Ref.: Veri setinde yayınlanan dış tahmin sütunu (eğitim/fold yapısı ayrıca tartışılmıştır).",
             ha="center", fontsize=8.5, color=PALETTE["muted"])
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_split_leakage(results: dict[str, Any], path: Path) -> Path:
    ldf = results["leakage_df"].copy()
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    order_split = ["Random KFold-5", "Gene GroupKFold-5", "LOGO (17 Genes)"]
    sns.barplot(
        data=ldf,
        x="model",
        y="spearman",
        hue="split",
        hue_order=order_split,
        palette=[PALETTE["danger"], PALETTE["primary"], PALETTE["success"]],
        ax=ax,
    )
    ax.set_title("Biyolojik Veri Sızıntısı Analizi: Rastgele vs. Gen-Bazlı Bölme (Ch. 10)", fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Out-of-Fold Spearman ρ")
    ax.set_ylim(0, 0.72)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=3, fontsize=8.5)
    ax.legend(title="Doğrulama Stratejisi")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_motif_heatmap(results: dict[str, Any], path: Path) -> Path:
    wdf = results["motif_weights_df"]
    edf = results["motif_enrich_df"]

    fig, axes = plt.subplots(2, 1, figsize=(15, 7.2), sharex=True)

    # Top: Ridge linear position-specific nucleotide weights
    vmax_w = float(np.max(np.abs(wdf.values)))
    sns.heatmap(
        wdf,
        cmap="RdBu_r",
        center=0.0,
        vmin=-vmax_w,
        vmax=vmax_w,
        annot=False,
        linewidths=0.3,
        linecolor="#EAEAEA",
        cbar_kws={"label": "Ridge Ağırlığı (+: Yüksek, −: Düşük Etkinlik)"},
        ax=axes[0],
    )
    axes[0].set_title("30-mer Pozisyon-Özgü Nükleotit Motif Ağırlıkları (Ridge 1-nt Modeli)", fontweight="bold", pad=22)
    axes[0].set_ylabel("Nükleotit")

    # Bottom: Empirical log2 enrichment (top 25% vs bottom 25%)
    vmax_e = float(np.max(np.abs(edf.values)))
    sns.heatmap(
        edf,
        cmap="PuOr_r",
        center=0.0,
        vmin=-vmax_e,
        vmax=vmax_e,
        annot=False,
        linewidths=0.3,
        linecolor="#EAEAEA",
        cbar_kws={"label": "log2(Üst %25 / Alt %25 Frekans)"},
        ax=axes[1],
    )
    axes[1].set_title("Ampirik Nükleotit Zenginleşme Oranı (En Aktif %25 vs. En Düşük %25 sgRNA)", fontweight="bold")
    axes[1].set_ylabel("Nükleotit")
    axes[1].set_xlabel("30-mer Pozisyonu (up: yukarı akış | sp1–sp20: spacer | pam: NGG | dn: aşağı akış)")
    axes[1].tick_params(axis="x", rotation=45)

    # Biological landmark vertical separators
    for ax in axes:
        for x_sep in (4, 16, 24, 27):
            ax.axvline(x_sep, color="black", linestyle="--", linewidth=1.3, alpha=0.8)
    axes[0].text(2.0, -0.14, "Flank", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[0].text(10.0, -0.14, "Distal Spacer (1-12)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[0].text(20.0, -0.14, "Seed (13-20)", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=PALETTE["danger"])
    axes[0].text(25.5, -0.14, "PAM", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=PALETTE["primary"])
    axes[0].text(28.5, -0.14, "Dn", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_actual_vs_predicted(results: dict[str, Any], path: Path) -> Path:
    y_true = results["y_reg"]
    y_pred = results["oof_logo_blend"]
    m = results["logo_blend_metrics"]
    resid = y_true - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    ax = axes[0]
    hb = ax.hexbin(y_true, y_pred, gridsize=32, cmap="Blues", mincnt=1)
    fig.colorbar(hb, ax=ax, label="sgRNA Yoğunluğu")
    ax.plot([0, 1], [0, 1], "--", color=PALETTE["danger"], linewidth=1.6, label="İdeal (y = x)")
    z = np.polyfit(y_true, y_pred, 1)
    xs = np.linspace(0, 1, 100)
    ax.plot(xs, np.polyval(z, xs), color=PALETTE["accent"], linewidth=2.0, label="Eğilim doğrusu")
    ax.set_title(f"LOGO-CV Gerçek vs. Tahmin (Ensemble)\nSpearman ρ={m['spearman']:.3f}, RMSE={m['rmse']:.3f}, R²={m['r2']:.3f}", fontweight="bold")
    ax.set_xlabel("Gerçek Etkinlik Skoru")
    ax.set_ylabel("Tahmin Edilen Etkinlik Skoru")
    ax.legend()

    ax = axes[1]
    sns.histplot(resid, bins=35, kde=True, color=PALETTE["secondary"], ax=ax)
    ax.axvline(0, color=PALETTE["danger"], linestyle="--", linewidth=1.6)
    ax.set_title(f"Artık (Residual) Dağılımı\nOrtalama={resid.mean():.4f}, Std={resid.std():.3f}", fontweight="bold")
    ax.set_xlabel("Hata (Gerçek − Tahmin)")
    ax.set_ylabel("sgRNA Sayısı")

    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_gene_slice(results: dict[str, Any], path: Path) -> Path:
    gdf = results["gene_df"].copy().sort_values("spearman_logo_ensemble", ascending=True)
    y_pos = np.arange(len(gdf))

    fig, ax = plt.subplots(figsize=(11.5, 6.8))
    bar_colors = [PALETTE["success"] if v >= 0.45 else (PALETTE["primary"] if v >= 0.30 else PALETTE["danger"])
                  for v in gdf["spearman_logo_ensemble"]]
    ax.barh(y_pos, gdf["spearman_logo_ensemble"], color=bar_colors, alpha=0.88, label="Bizim Ensemble (LOGO-CV, Sadece Dizi)")
    ax.scatter(gdf["spearman_azimuth_ref"], y_pos, color="black", marker="D", s=38, zorder=4, label="Azimuth Ref. Sütunu*")
    ax.axvline(gdf["spearman_logo_ensemble"].mean(), color=PALETTE["muted"], linestyle="--", linewidth=1.4,
               label=f"Gen Ortalaması ρ={gdf['spearman_logo_ensemble'].mean():.3f}")

    labels = [f"{r.gene} (n={r.n_guides})" for r in gdf.itertuples()]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Gen İçi Spearman Korelasyonu (ρ)")
    ax.set_title("Gen Bazlı Hata Analizi (Leave-One-Gene-Out Çapraz Doğrulama)", fontweight="bold")
    ax.set_xlim(0.0, 0.85)
    for i, val in enumerate(gdf["spearman_logo_ensemble"]):
        ax.text(val + 0.012, i, f"{val:.3f}", va="center", fontsize=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=3, fontsize=8.5, frameon=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_classification(results: dict[str, Any], path: Path) -> Path:
    y_cls = results["y_cls"]
    cls_oof = results["cls_oof"]
    cls_df = results["cls_df"]
    best_name = results["best_cls_name"]
    cm = np.asarray(results["best_cls_cm"])

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.9))
    color_map = {
        "Dummy (Majority)": PALETTE["muted"],
        "LogisticRegression": PALETTE["secondary"],
        "RandomForest": PALETTE["accent"],
        "GradientBoosting": PALETTE["primary"],
    }

    # ROC curves
    ax = axes[0]
    for row in cls_df.itertuples():
        fpr, tpr, _ = roc_curve(y_cls, cls_oof[row.model])
        ax.plot(fpr, tpr, color=color_map.get(row.model, "black"), linewidth=2.0,
                label=f"{row.model} (AUC={row.roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#999999", linewidth=1.1)
    ax.set_title("ROC Eğrisi (GroupKFold-5)", fontweight="bold")
    ax.set_xlabel("Yanlış Pozitif Oranı (FPR)")
    ax.set_ylabel("Doğru Pozitif Oranı (TPR)")
    ax.legend(loc="lower right", fontsize=8)

    # PR curves
    ax = axes[1]
    base_rate = float(y_cls.mean())
    for row in cls_df.itertuples():
        prec, rec, _ = precision_recall_curve(y_cls, cls_oof[row.model])
        ax.plot(rec, prec, color=color_map.get(row.model, "black"), linewidth=2.0,
                label=f"{row.model} (AP={row.pr_auc:.3f})")
    ax.axhline(base_rate, linestyle="--", color="#999999", linewidth=1.1, label=f"Taban ({base_rate:.2f})")
    ax.set_title("Precision-Recall Eğrisi (GroupKFold-5)", fontweight="bold")
    ax.set_xlabel("Duyarlılık (Recall)")
    ax.set_ylabel("Kesinlik (Precision)")
    ax.legend(loc="lower left", fontsize=8)

    # Confusion matrix for best classifier
    ax = axes[2]
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Tahmin: 0", "Tahmin: 1"],
        yticklabels=["Gerçek: 0", "Gerçek: 1"],
        ax=ax,
    )
    ax.set_title(f"Karışıklık Matrisi ({best_name}, eşik=0.5)", fontweight="bold")

    fig.suptitle("Yüksek Etkinlikli sgRNA Seçimi (İkili Sınıflandırma Performansı)", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path
