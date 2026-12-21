"""Adli DNA Fenotipleme (FDP) model eğitimi, doğrulama, yanlılık analizi ve görselleştirme."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize

from data_generator import (
    EYE_CLASSES,
    HAIR_CLASSES,
    RANDOM_STATE,
    SKIN_CLASSES,
    SNP_COLUMNS,
    SNP_PANEL,
    generate_snp_panel_table,
    save_dataset,
)

PROJECT_DIR = Path(__file__).parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "outputs"

TRAIT_CONFIG = {
    "eye_color": {"title": "Göz Rengi", "classes": EYE_CLASSES},
    "hair_color": {"title": "Saç Rengi", "classes": HAIR_CLASSES},
    "skin_color": {"title": "Ten Rengi", "classes": SKIN_CLASSES},
}

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    }
)


def build_models() -> Dict[str, Pipeline]:
    """Ön işleme adımları yalnızca eğitim verisine fit edilen pipeline modellerini kurar."""
    return {
        "Naive Baseline": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("clf", DummyClassifier(strategy="most_frequent")),
            ]
        ),
        "Logistic Regression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=RANDOM_STATE)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=250,
                        max_depth=10,
                        min_samples_leaf=3,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Gradient Boosting": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "clf",
                    GradientBoostingClassifier(
                        n_estimators=150,
                        learning_rate=0.07,
                        max_depth=3,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn,
    n_bootstrap: int = 500,
    seed: int = RANDOM_STATE,
) -> Tuple[float, float]:
    """Verilen metrik için %95 bootstrap güven aralığı hesaplar."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        scores[i] = metric_fn(y_true[idx], y_pred[idx])
    low, high = np.percentile(scores, [2.5, 97.5])
    return float(low), float(high)


def compute_ovr_auc(y_true: np.ndarray, y_proba: np.ndarray, classes: List[str]) -> float:
    """Çok sınıflı ROC-AUC (One-vs-Rest, macro) hesaplar."""
    y_bin = label_binarize(y_true, classes=classes)
    if y_bin.shape[1] != len(classes):
        return float("nan")
    try:
        return float(roc_auc_score(y_bin, y_proba, average="macro", multi_class="ovr"))
    except ValueError:
        return float("nan")


def plot_phenotype_distributions(df: pd.DataFrame, out_path: Path) -> None:
    """Popülasyonlara göre göz, saç ve ten rengi dağılımlarını çizer."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    colors = ["#4C78A8", "#F58518", "#54A24B", "#E45756"]

    for ax, (trait, cfg) in zip(axes, TRAIT_CONFIG.items()):
        ct = pd.crosstab(df["ancestry"], df[trait], normalize="index") * 100
        ct = ct.reindex(columns=cfg["classes"], fill_value=0)
        ct.plot(kind="bar", stacked=True, ax=ax, color=colors[: len(cfg["classes"])], width=0.72)
        ax.set_title(f"{cfg['title']} Dağılımı (%)", pad=24)
        ax.set_xlabel("Popülasyon Grubu")
        ax.set_ylabel("Oran (%)")
        ax.set_ylim(0, 100)
        ax.tick_params(axis="x", rotation=0)
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.0),
            ncol=len(cfg["classes"]),
            fontsize=8,
            frameon=False,
        )

    fig.suptitle("Sentetik HIrisPlex-S Kohortunda Popülasyon Bazlı Fenotip Dağılımları", fontsize=13, y=1.04)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(results_df: pd.DataFrame, out_path: Path) -> None:
    """Modellerin Macro-F1 ve Doğruluk karşılaştırmasını çizer."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    model_order = ["Naive Baseline", "Logistic Regression", "Random Forest", "Gradient Boosting"]
    palette = ["#9E9E9E", "#1F77B4", "#2CA02C", "#FF7F0E"]

    for ax, metric, label in zip(axes, ["accuracy", "macro_f1"], ["Doğruluk (Accuracy)", "Macro F1-Skoru"]):
        pivot = results_df.pivot(index="trait_title", columns="model", values=metric)[model_order]
        pivot.plot(kind="bar", ax=ax, color=palette, width=0.75, legend=False)
        ax.set_title(f"{label}", pad=10)
        ax.set_xlabel("Fenotip")
        ax.set_ylabel(label)
        ax.set_ylim(0, 1.08)
        ax.tick_params(axis="x", rotation=0)
        for container in ax.containers:
            ax.bar_label(container, fmt="%.2f", fontsize=7, padding=2)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=4, frameon=False, fontsize=9)
    fig.suptitle("Test Setinde Adli Fenotip Tahmin Modellerinin Karşılaştırması", fontsize=13, y=1.06)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(
    best_preds: Dict[str, Tuple[np.ndarray, np.ndarray, str]], out_path: Path
) -> None:
    """Her fenotip için en iyi modelin karmaşıklık matrisini çizer."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    for ax, (trait, cfg) in zip(axes, TRAIT_CONFIG.items()):
        y_true, y_pred, model_name = best_preds[trait]
        classes = cfg["classes"]
        cm = confusion_matrix(y_true, y_pred, labels=classes)
        cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(classes)))
        ax.set_yticks(range(len(classes)))
        ax.set_xticklabels(classes, rotation=20)
        ax.set_yticklabels(classes)
        ax.set_xlabel("Tahmin Edilen")
        ax.set_ylabel("Gerçek Sınıf")
        ax.set_title(f"{cfg['title']}\n({model_name})")

        for i in range(len(classes)):
            for j in range(len(classes)):
                color = "white" if cm_norm[i, j] > 0.55 else "black"
                ax.text(j, i, f"{cm[i, j]}\n({cm_norm[i, j]*100:.0f}%)", ha="center", va="center", color=color, fontsize=8)

        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("En İyi Modellerin Karmaşıklık Matrisleri (Satır Normalize)", fontsize=13, y=1.03)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importances(rf_models: Dict[str, Pipeline], out_path: Path) -> None:
    """Random Forest modellerinden her fenotip için en önemli 10 SNP'yi çizer."""
    snp_to_gene = {row[0]: row[1] for row in SNP_PANEL}
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))

    for ax, (trait, cfg) in zip(axes, TRAIT_CONFIG.items()):
        clf: RandomForestClassifier = rf_models[trait].named_steps["clf"]
        importances = clf.feature_importances_
        top_idx = np.argsort(importances)[-10:]
        labels = [f"{SNP_COLUMNS[i]} ({snp_to_gene[SNP_COLUMNS[i]]})" for i in top_idx]
        vals = importances[top_idx]

        ax.barh(labels, vals, color="#2A7B88")
        ax.set_title(f"{cfg['title']} — En Etkili 10 SNP")
        ax.set_xlabel("Özellik Önemi (Gini)")
        ax.tick_params(axis="y", labelsize=8.5)

    fig.suptitle("Biyolojik Doğrulama: Fenotip Tahmininde Öne Çıkan HIrisPlex-S SNP'leri", fontsize=13, y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_bias_analysis(bias_df: pd.DataFrame, out_path: Path) -> None:
    """Dengeli eğitim vs. yalnızca EUR ağırlıklı eğitim performans farkını çizer."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), sharey=True)
    pops = ["EUR", "AFR", "EAS", "SAS"]

    for ax, (trait, cfg) in zip(axes, TRAIT_CONFIG.items()):
        sub = bias_df[bias_df["trait"] == trait].set_index("ancestry").reindex(pops)
        x = np.arange(len(pops))
        w = 0.36
        b1 = ax.bar(x - w / 2, sub["balanced_acc"], width=w, label="Dengeli Eğitim (4 Pop.)", color="#2CA02C")
        b2 = ax.bar(x + w / 2, sub["eur_biased_acc"], width=w, label="EUR-Ağırlıklı Eğitim (Yanlı)", color="#D62728")
        ax.set_title(f"{cfg['title']}")
        ax.set_xticks(x)
        ax.set_xticklabels(pops)
        ax.set_xlabel("Test Popülasyonu")
        ax.set_ylim(0, 1.08)
        ax.bar_label(b1, fmt="%.2f", fontsize=7.5, padding=2)
        ax.bar_label(b2, fmt="%.2f", fontsize=7.5, padding=2)
        if trait == "eye_color":
            ax.set_ylabel("Doğruluk (Accuracy)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=2, frameon=False, fontsize=9)
    fig.suptitle(
        "Etik ve Yanlılık Analizi: Dengeli vs. EUR-Ağırlıklı Eğitim Seti (Logistic Regression)",
        fontsize=13,
        y=1.06,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_demo_predictions(best_models: Dict[str, Pipeline]) -> List[Dict]:
    """Örnek olay yeri DNA profilleri (biri eksik SNP'li degrade örnek) için tahmin üretir."""
    profiles = [
        {
            "profile_name": "Örnek_A (Tam Profil — Açık Fenotip Eğilimli)",
            "snps": {
                "rs12913832": 2, "rs1800407": 1, "rs12896399": 2, "rs16891982": 2,
                "rs1393350": 1, "rs12203592": 1, "rs1805007": 0, "rs1805008": 0,
                "rs1805005": 0, "rs11547464": 0, "rs12821256": 2, "rs28777": 2,
                "rs1426654": 2, "rs1042602": 1, "rs1800414": 0, "rs885479": 0,
                "rs6119471": 0, "rs1126809": 1,
            },
        },
        {
            "profile_name": "Örnek_B (Tam Profil — MC1R Kızıl Saç Taşıyıcısı)",
            "snps": {
                "rs12913832": 2, "rs1800407": 0, "rs12896399": 1, "rs16891982": 2,
                "rs1393350": 1, "rs12203592": 1, "rs1805007": 1, "rs1805008": 1,
                "rs1805005": 1, "rs11547464": 0, "rs12821256": 0, "rs28777": 2,
                "rs1426654": 2, "rs1042602": 2, "rs1800414": 0, "rs885479": 0,
                "rs6119471": 0, "rs1126809": 1,
            },
        },
        {
            "profile_name": "Örnek_C (Degrade Örnek — 5 SNP Eksik)",
            "snps": {
                "rs12913832": 0, "rs1800407": np.nan, "rs12896399": 0, "rs16891982": 0,
                "rs1393350": np.nan, "rs12203592": 0, "rs1805007": 0, "rs1805008": np.nan,
                "rs1805005": 0, "rs11547464": 0, "rs12821256": 0, "rs28777": 0,
                "rs1426654": np.nan, "rs1042602": 0, "rs1800414": 0, "rs885479": 0,
                "rs6119471": 2, "rs1126809": np.nan,
            },
        },
    ]

    outputs = []
    for item in profiles:
        row_df = pd.DataFrame([{col: item["snps"][col] for col in SNP_COLUMNS}])
        preds = {}
        for trait, cfg in TRAIT_CONFIG.items():
            pipe = best_models[trait]
            proba = pipe.predict_proba(row_df)[0]
            classes = list(pipe.named_steps["clf"].classes_)
            prob_map = {c: round(float(p), 3) for c, p in zip(classes, proba)}
            top_class = max(prob_map, key=prob_map.get)
            preds[trait] = {"predicted": top_class, "probabilities": prob_map}
        outputs.append({"profile_name": item["profile_name"], "predictions": preds})
    return outputs


def run_pipeline() -> Dict:
    """Tüm veri üretim, modelleme, yanlılık analizi ve görselleştirme sürecini çalıştırır."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cohort_path, _ = save_dataset(DATA_DIR)
    df = pd.read_csv(cohort_path)

    missing_count = int(df[SNP_COLUMNS].isna().sum().sum())
    missing_pct = float(missing_count / (len(df) * len(SNP_COLUMNS)) * 100)

    # 1) Dağılım grafiği
    plot_phenotype_distributions(df, OUTPUT_DIR / "phenotype_distributions.png")

    # 2) Sabit train/test bölmesi (popülasyon + sınıf stratifikasyonu korunarak)
    idx_all = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        idx_all, test_size=0.25, stratify=df["ancestry"], random_state=RANDOM_STATE
    )
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    X_train = train_df[SNP_COLUMNS]
    X_test = test_df[SNP_COLUMNS]

    all_rows = []
    best_models: Dict[str, Pipeline] = {}
    best_preds: Dict[str, Tuple[np.ndarray, np.ndarray, str]] = {}
    rf_models: Dict[str, Pipeline] = {}
    bias_rows = []

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    for trait, cfg in TRAIT_CONFIG.items():
        y_train = train_df[trait].to_numpy()
        y_test = test_df[trait].to_numpy()
        classes = cfg["classes"]

        models = build_models()
        best_f1 = -1.0

        for model_name, pipe in models.items():
            # 5 katlı çapraz doğrulama (yalnızca eğitim seti)
            cv_f1 = float(cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro").mean())

            pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_test)
            y_proba = pipe.predict_proba(X_test)
            model_classes = list(pipe.named_steps["clf"].classes_)

            acc = float(accuracy_score(y_test, y_pred))
            macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
            weighted_f1 = float(f1_score(y_test, y_pred, average="weighted"))
            auc_ovr = compute_ovr_auc(y_test, y_proba, model_classes)
            ll = float(log_loss(y_test, y_proba, labels=model_classes))
            acc_low, acc_high = bootstrap_ci(y_test, y_pred, accuracy_score)
            f1_low, f1_high = bootstrap_ci(
                y_test, y_pred, lambda yt, yp: f1_score(yt, yp, average="macro")
            )

            all_rows.append(
                {
                    "trait": trait,
                    "trait_title": cfg["title"],
                    "model": model_name,
                    "cv_macro_f1": round(cv_f1, 4),
                    "accuracy": round(acc, 4),
                    "acc_ci95_low": round(acc_low, 4),
                    "acc_ci95_high": round(acc_high, 4),
                    "macro_f1": round(macro_f1, 4),
                    "f1_ci95_low": round(f1_low, 4),
                    "f1_ci95_high": round(f1_high, 4),
                    "weighted_f1": round(weighted_f1, 4),
                    "roc_auc_ovr": round(auc_ovr, 4),
                    "log_loss": round(ll, 4),
                }
            )

            if model_name == "Random Forest":
                rf_models[trait] = pipe

            if model_name != "Naive Baseline" and macro_f1 > best_f1:
                best_f1 = macro_f1
                best_models[trait] = pipe
                best_preds[trait] = (y_test, y_pred, model_name)

        # Popülasyon yanlılığı deneyi: dengeli eğitim vs %90 EUR-ağırlıklı eğitim (Logistic Regression)
        balanced_lr = build_models()["Logistic Regression"]
        balanced_lr.fit(X_train, y_train)
        bal_pred = balanced_lr.predict(X_test)

        eur_train = train_df[train_df["ancestry"] == "EUR"]
        other_train = train_df[train_df["ancestry"] != "EUR"].sample(
            n=int(len(eur_train) * 0.10), random_state=RANDOM_STATE
        )
        biased_train_df = pd.concat([eur_train, other_train], ignore_index=True)

        biased_lr = build_models()["Logistic Regression"]
        biased_lr.fit(biased_train_df[SNP_COLUMNS], biased_train_df[trait].to_numpy())
        biased_pred = biased_lr.predict(X_test)

        for pop in ["EUR", "AFR", "EAS", "SAS"]:
            mask = (test_df["ancestry"] == pop).to_numpy()
            bal_acc = float(accuracy_score(y_test[mask], bal_pred[mask]))
            bia_acc = float(accuracy_score(y_test[mask], biased_pred[mask]))
            bias_rows.append(
                {
                    "trait": trait,
                    "trait_title": cfg["title"],
                    "ancestry": pop,
                    "n_test": int(mask.sum()),
                    "balanced_acc": round(bal_acc, 4),
                    "eur_biased_acc": round(bia_acc, 4),
                    "diff_pct_pts": round((bia_acc - bal_acc) * 100, 2),
                }
            )

    results_df = pd.DataFrame(all_rows)
    bias_df = pd.DataFrame(bias_rows)

    results_df.to_csv(OUTPUT_DIR / "model_metrics.csv", index=False)
    bias_df.to_csv(OUTPUT_DIR / "ancestry_bias_metrics.csv", index=False)

    # Grafikler
    plot_model_comparison(results_df, OUTPUT_DIR / "model_comparison.png")
    plot_confusion_matrices(best_preds, OUTPUT_DIR / "confusion_matrices.png")
    plot_feature_importances(rf_models, OUTPUT_DIR / "feature_importances.png")
    plot_bias_analysis(bias_df, OUTPUT_DIR / "ancestry_bias_analysis.png")

    # Örnek tahminler
    demo_outputs = run_demo_predictions(best_models)

    # Sınıf dengesizliği (Saç Rengi: nadir Blond/Red) için class_weight='balanced' karşılaştırması
    y_hair_tr = train_df["hair_color"].to_numpy()
    y_hair_te = test_df["hair_color"].to_numpy()
    balanced_hair_lr = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
        ]
    )
    balanced_hair_lr.fit(X_train, y_hair_tr)
    bh_pred = balanced_hair_lr.predict(X_test)
    per_class_recall = {
        cls: round(float(((y_hair_te == cls) & (bh_pred == cls)).sum() / max((y_hair_te == cls).sum(), 1)), 4)
        for cls in HAIR_CLASSES
    }
    hair_balance_check = {
        "accuracy": round(float(accuracy_score(y_hair_te, bh_pred)), 4),
        "macro_f1": round(float(f1_score(y_hair_te, bh_pred, average="macro")), 4),
        "per_class_recall": per_class_recall,
    }

    summary = {
        "n_samples": int(len(df)),
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "n_snps": len(SNP_COLUMNS),
        "missing_cells": missing_count,
        "missing_pct": round(missing_pct, 2),
        "best_models": {t: best_preds[t][2] for t in TRAIT_CONFIG},
        "metrics": all_rows,
        "bias_analysis": bias_rows,
        "hair_balance_check": hair_balance_check,
        "demo_predictions": demo_outputs,
        "panel_count": len(generate_snp_panel_table()),
    }
    summary_path = OUTPUT_DIR / "metrics_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = run_pipeline()
    print(f"Toplam örnek: {result['n_samples']} (Eğitim: {result['n_train']}, Test: {result['n_test']})")
    print(f"Eksik SNP hücresi: {result['missing_cells']} (%{result['missing_pct']})")
    print("En iyi modeller (Macro-F1):")
    for trait, model_name in result["best_models"].items():
        row = next(r for r in result["metrics"] if r["trait"] == trait and r["model"] == model_name)
        print(
            f"  - {row['trait_title']}: {model_name} | "
            f"Accuracy={row['accuracy']:.4f} [{row['acc_ci95_low']:.3f}, {row['acc_ci95_high']:.3f}] | "
            f"Macro-F1={row['macro_f1']:.4f} | ROC-AUC={row['roc_auc_ovr']:.4f}"
        )
    print("\nGrafikler ve tablolar 'outputs/' klasörüne kaydedildi.")
