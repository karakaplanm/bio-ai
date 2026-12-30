"""Antibiyotik Direnci (AMR) Tahmini ve Açıklanabilir Yapay Zekâ (Bio-AI).

Kullanım (yerel ortam):
    pip install -r requirements.txt
    python amr_resistance_prediction.py

Bu betik, amr_resistance_prediction.ipynb ile aynı iş akışını terminalden
çalıştırır; grafikler outputs/figures/ altına, tablolar outputs/ altına kaydedilir.
"""

import matplotlib

matplotlib.use("Agg")  # Başlıksız/terminal ortamlarda hatasız grafik kaydı için

# --- Bölüm 1 (cell-03-setup) ---

import importlib
import importlib.util
import json
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.special import expit
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, label_binarize
from sklearn.svm import SVC

HAS_XGB = importlib.util.find_spec("xgboost") is not None
if HAS_XGB:
    from xgboost import XGBClassifier

HAS_SHAP = importlib.util.find_spec("shap") is not None
if HAS_SHAP:
    import shap

# Sabitler (SCREAMING_SNAKE_CASE)
RANDOM_SEED = 42
OUTPUT_DIR = Path("outputs")
FIG_DIR = OUTPUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

np.random.seed(RANDOM_SEED)
sns.set_theme(style="whitegrid", context="notebook", palette="deep")
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.bbox"] = "tight"

print(f"Python: {sys.version.split()[0]}")
print(f"XGBoost kullanılabilir mi?: {HAS_XGB}")
print(f"SHAP kullanılabilir mi?: {HAS_SHAP}")
print(f"Çıktı klasörü: {OUTPUT_DIR.resolve()}")


# --- Bölüm 2 (cell-05-data) ---

# İsteğe bağlı gerçek veri dosyası yolu (kendi CSV'nizi yüklemek için doldurun)
REAL_DATA_PATH = None

AMR_GENES = [
    "bla_tem",
    "bla_ctxm",
    "bla_ndm",
    "ampc_promoter",
    "gyra_s83l",
    "parc_s80i",
    "qnrs",
    "aac6_ib",
    "aph3_ia",
    "teta",
    "sul1",
    "dfra1",
    "acrab_efflux",
    "ompf_loss",
    "mara_overexp",
]
DECOY_GENES = ["housekeeping_var1", "neutral_snp2"]
CLASS_LABELS = ["S", "SR", "MDR"]
ANTIBIOTIC_TARGETS = {
    "res_beta_lactam": "Beta-Laktam (AMP/CTX)",
    "res_fluoroquinolone": "Florokinolon (CIP)",
    "res_aminoglycoside": "Aminoglikozit (GEN)",
    "res_tetracycline": "Tetrasiklin (TET)",
}


def simulate_ecoli_amr_cohort(n_samples: int = 1500, seed: int = 42) -> pd.DataFrame:
    """Biyolojik ko-okürans ve gürültü içeren sentetik E. coli AMR kohortu üretir."""
    rng = np.random.default_rng(seed)

    sources = np.array(["Klinik_Hastane", "Klinik_Ayaktan", "Cevre_Su", "Gida_Hayvan"])
    source_probs = np.array([0.38, 0.27, 0.17, 0.18])
    isolation_source = rng.choice(sources, size=n_samples, p=source_probs)

    # Kaynak bazlı seçilim baskısı katsayısı
    pressure_map = {
        "Klinik_Hastane": 0.65,
        "Klinik_Ayaktan": 0.15,
        "Cevre_Su": -0.55,
        "Gida_Hayvan": 0.05,
    }
    pressure = np.array([pressure_map[s] for s in isolation_source])

    # Genomik / mobilite bağlamı
    gc_content = np.clip(rng.normal(50.8, 0.65, size=n_samples), 48.5, 53.2)
    integron_detected = rng.binomial(1, expit(-0.9 + 0.9 * pressure))
    plasmid_lambda = np.exp(0.15 + 0.45 * pressure + 0.30 * integron_detected)
    plasmid_count = np.clip(rng.poisson(plasmid_lambda), 0, 6)

    # Plazmid kaynaklı MDR yatkınlığı (gizli ortak faktör)
    plasmid_factor = 0.35 * (plasmid_count - plasmid_count.mean())

    # 15 direnç geni / mutasyonu (ko-okürans ve integron bağlantılarıyla)
    bla_tem = rng.binomial(1, expit(-0.8 + 0.5 * pressure + 0.45 * plasmid_factor))
    bla_ctxm = rng.binomial(1, expit(-1.5 + 0.75 * pressure + 0.75 * plasmid_factor))
    bla_ndm = rng.binomial(1, expit(-2.9 + 0.95 * pressure + 0.65 * bla_ctxm + 0.4 * plasmid_factor))
    ampc_promoter = rng.binomial(1, expit(-1.9 + 0.45 * pressure + 0.25 * rng.normal(size=n_samples)))

    # Florokinolon hedef bölge mutasyonları (sıralı evrim: gyrA -> parC)
    gyra_s83l = rng.binomial(1, expit(-1.1 + 0.75 * pressure + 0.35 * rng.normal(size=n_samples)))
    parc_s80i = rng.binomial(1, expit(-3.5 + 3.6 * gyra_s83l + 0.35 * pressure))
    qnrs = rng.binomial(1, expit(-1.9 + 0.45 * pressure + 0.9 * bla_ctxm + 0.5 * plasmid_factor))

    # Aminoglikozit direnç genleri
    aac6_ib = rng.binomial(1, expit(-1.6 + 0.55 * pressure + 1.15 * bla_ctxm + 0.5 * integron_detected))
    aph3_ia = rng.binomial(1, expit(-1.7 + 0.35 * pressure + 0.75 * integron_detected + 0.4 * plasmid_factor))

    # Tetrasiklin, sülfonamid ve trimetoprim genleri
    teta = rng.binomial(1, expit(-0.85 + 0.4 * pressure + 0.75 * plasmid_factor + 0.4 * integron_detected))
    sul1 = rng.binomial(1, expit(-1.9 + 2.4 * integron_detected + 0.3 * pressure))
    dfra1 = rng.binomial(1, expit(-1.7 + 1.8 * integron_detected + 0.35 * sul1))

    # Efluks ve porin kaybı
    mara_overexp = rng.binomial(1, expit(-1.75 + 0.5 * pressure + 0.25 * gyra_s83l))
    acrab_efflux = rng.binomial(1, expit(-1.6 + 0.45 * pressure + 1.1 * mara_overexp))
    ompf_loss = rng.binomial(1, expit(-1.85 + 0.55 * pressure + 0.45 * bla_ctxm + 0.4 * mara_overexp))

    # Nötr / gürültülü kontrol özellikleri (dirençten bağımsız!)
    housekeeping_var1 = rng.binomial(1, 0.35, size=n_samples)
    neutral_snp2 = rng.binomial(1, 0.50, size=n_samples)

    # Gizli (ölçülmemiş) direnç katkısı ve deneysel ölçüm gürültüsü
    unmeasured_bg = rng.normal(0.0, 0.45, size=n_samples)

    # 4 antibiyotik sınıfı için olasılıksal direnç skorları (log-odds benzeri)
    logit_beta = (
        -2.25
        + 1.65 * bla_tem
        + 2.45 * bla_ctxm
        + 2.95 * bla_ndm
        + 1.35 * ampc_promoter
        + 0.85 * ompf_loss
        + 0.80 * acrab_efflux
        + 0.30 * mara_overexp
        + 0.25 * pressure
        + unmeasured_bg
        + rng.normal(0, 0.85, size=n_samples)
    )
    logit_fq = (
        -2.15
        + 2.05 * gyra_s83l
        + 1.85 * parc_s80i
        + 1.45 * qnrs
        + 0.75 * acrab_efflux
        + 0.65 * ompf_loss
        + 0.45 * mara_overexp
        + 0.20 * pressure
        + unmeasured_bg
        + rng.normal(0, 0.85, size=n_samples)
    )
    logit_ag = (
        -2.05
        + 2.25 * aac6_ib
        + 1.90 * aph3_ia
        + 0.65 * acrab_efflux
        + 0.55 * integron_detected
        + 0.25 * pressure
        + unmeasured_bg
        + rng.normal(0, 0.85, size=n_samples)
    )
    logit_tet = (
        -1.75
        + 2.35 * teta
        + 0.75 * acrab_efflux
        + 0.60 * mara_overexp
        + 0.25 * plasmid_factor
        + unmeasured_bg
        + rng.normal(0, 0.85, size=n_samples)
    )

    res_beta_lactam = rng.binomial(1, expit(logit_beta))
    res_fluoroquinolone = rng.binomial(1, expit(logit_fq))
    res_aminoglycoside = rng.binomial(1, expit(logit_ag))
    res_tetracycline = rng.binomial(1, expit(logit_tet))

    n_resistant_classes = (
        res_beta_lactam + res_fluoroquinolone + res_aminoglycoside + res_tetracycline
    )
    # 0 -> S (0), 1-2 -> SR (1), 3-4 -> MDR (2)
    amr_profile = np.where(n_resistant_classes == 0, 0, np.where(n_resistant_classes <= 2, 1, 2))

    data = pd.DataFrame(
        {
            "isolate_id": [f"EC_{i:04d}" for i in range(1, n_samples + 1)],
            "isolation_source": isolation_source,
            "gc_content": np.round(gc_content, 3),
            "plasmid_count": plasmid_count,
            "integron_detected": integron_detected,
            "bla_tem": bla_tem,
            "bla_ctxm": bla_ctxm,
            "bla_ndm": bla_ndm,
            "ampc_promoter": ampc_promoter,
            "gyra_s83l": gyra_s83l,
            "parc_s80i": parc_s80i,
            "qnrs": qnrs,
            "aac6_ib": aac6_ib,
            "aph3_ia": aph3_ia,
            "teta": teta,
            "sul1": sul1,
            "dfra1": dfra1,
            "acrab_efflux": acrab_efflux,
            "ompf_loss": ompf_loss,
            "mara_overexp": mara_overexp,
            "housekeeping_var1": housekeeping_var1,
            "neutral_snp2": neutral_snp2,
            "res_beta_lactam": res_beta_lactam,
            "res_fluoroquinolone": res_fluoroquinolone,
            "res_aminoglycoside": res_aminoglycoside,
            "res_tetracycline": res_tetracycline,
            "n_resistant_classes": n_resistant_classes,
            "amr_profile": amr_profile,
        }
    )
    return data


def add_biological_features(df: pd.DataFrame) -> pd.DataFrame:
    """Yalnızca ham genotip ve bağlam sütunlarından biyolojik özet öznitelikler türetir."""
    out = df.copy()
    out["beta_lactamase_count"] = (
        out["bla_tem"] + out["bla_ctxm"] + out["bla_ndm"] + out["ampc_promoter"]
    )
    out["fq_target_mut_count"] = out["gyra_s83l"] + out["parc_s80i"]
    out["efflux_porin_score"] = (
        out["acrab_efflux"] + out["ompf_loss"] + out["mara_overexp"]
    )
    out["total_amr_gene_burden"] = out[AMR_GENES].sum(axis=1)
    out["mobile_risk_index"] = out["plasmid_count"] * (1 + out["integron_detected"])
    return out


DEFAULT_DATA_PATH = Path("data") / "amr_ecoli_cohort.csv"

if REAL_DATA_PATH is not None and Path(REAL_DATA_PATH).exists():
    raw_df = pd.read_csv(REAL_DATA_PATH)
    print(f"Harici veri yüklendi: {REAL_DATA_PATH} -> {raw_df.shape}")
elif DEFAULT_DATA_PATH.exists():
    raw_df = pd.read_csv(DEFAULT_DATA_PATH)
    print(f"Depodaki veri seti yüklendi: {DEFAULT_DATA_PATH} -> {raw_df.shape}")
else:
    raw_df = simulate_ecoli_amr_cohort(n_samples=1500, seed=RANDOM_SEED)
    print(f"Sentetik E. coli AMR kohortu oluşturuldu: {raw_df.shape}")

df = add_biological_features(raw_df)
df.to_csv(OUTPUT_DIR / "amr_ecoli_cohort.csv", index=False)

print("\nSınıf Dağılımı (amr_profile):")
class_counts = df["amr_profile"].value_counts().sort_index()
for idx, cnt in class_counts.items():
    print(f"  {idx} ({CLASS_LABELS[idx]}): {cnt} ({cnt / len(df) * 100:.1f}%)")

print("\nAntibiyotik Sınıfı Bazlı Direnç Oranları:")
for col, name in ANTIBIOTIC_TARGETS.items():
    print(f"  {name}: {df[col].mean() * 100:.1f}%")

df.head()


# --- Bölüm 3 (cell-07-eda) ---

# 4.1 Sınıf dağılımı ve izolasyon kaynağına göre oranlar
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

profile_names = df["amr_profile"].map({0: "S", 1: "SR", 2: "MDR"})
order = ["S", "SR", "MDR"]
palette = {"S": "#2E8B57", "SR": "#E69F00", "MDR": "#C0392B"}

sns.countplot(x=profile_names, order=order, palette=palette, ax=axes[0])
axes[0].set_title("AMR Fenotip Sınıf Dağılımı (n=1500)")
axes[0].set_xlabel("Direnç Profili")
axes[0].set_ylabel("İzolat Sayısı")
for p in axes[0].patches:
    h = int(p.get_height())
    axes[0].annotate(
        f"{h}\n(%{h / len(df) * 100:.1f})",
        (p.get_x() + p.get_width() / 2.0, h),
        ha="center",
        va="bottom",
        fontsize=9,
    )
axes[0].set_ylim(0, max(class_counts) * 1.2)

ct = pd.crosstab(df["isolation_source"], profile_names, normalize="index")[order] * 100
ct.plot(
    kind="bar",
    stacked=True,
    color=[palette[k] for k in order],
    ax=axes[1],
    edgecolor="white",
)
axes[1].set_title("İzolasyon Kaynağına Göre Direnç Oranı (%)")
axes[1].set_xlabel("İzolasyon Kaynağı")
axes[1].set_ylabel("Yüzde (%)")
axes[1].tick_params(axis="x", rotation=20)
axes[1].legend(title="Profil", bbox_to_anchor=(1.02, 1), loc="upper left")

plt.tight_layout()
plt.savefig(FIG_DIR / "01_eda_class_and_source.png")
plt.close("all")

# 4.2 Sınıf bazında gen varlık oranları ısı haritası
gene_prevalence = df.groupby(profile_names)[AMR_GENES + DECOY_GENES].mean().loc[order] * 100
fig, ax = plt.subplots(figsize=(14, 4.2))
sns.heatmap(
    gene_prevalence,
    annot=True,
    fmt=".1f",
    cmap="YlOrRd",
    cbar_kws={"label": "Taşıma Oranı (%)"},
    ax=ax,
)
ax.set_title("Fenotip Sınıflarına Göre Gen/Mutasyon Taşıma Sıklıkları (%)")
ax.set_xlabel("Gen / Mutasyon (sağdaki 2 sütun nötr kontrol)")
ax.set_ylabel("Direnç Profili")
plt.xticks(rotation=35, ha="right")
plt.tight_layout()
plt.savefig(FIG_DIR / "02_eda_gene_prevalence_heatmap.png")
plt.close("all")

# 4.3 Gen ko-okürans korelasyon matrisi
corr_cols = ["plasmid_count", "integron_detected"] + AMR_GENES
corr_mat = df[corr_cols].corr()
mask = np.triu(np.ones_like(corr_mat, dtype=bool))
fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(
    corr_mat,
    mask=mask,
    cmap="coolwarm",
    center=0,
    vmin=-0.4,
    vmax=0.8,
    annot=True,
    fmt=".2f",
    annot_kws={"size": 7.5},
    linewidths=0.4,
    ax=ax,
)
ax.set_title("Genler ve Mobil Elementler Arası Ko-Okürans (Pearson Korelasyonu)")
plt.tight_layout()
plt.savefig(FIG_DIR / "03_eda_gene_cooccurrence.png")
plt.close("all")

# 4.4 PCA 2D projeksiyonu (yalnızca öznitelikler!)
pca_cols = AMR_GENES + DECOY_GENES + ["gc_content", "plasmid_count", "integron_detected"]
X_pca_scaled = StandardScaler().fit_transform(df[pca_cols])
pca = PCA(n_components=2, random_state=RANDOM_SEED)
coords = pca.fit_transform(X_pca_scaled)

fig, ax = plt.subplots(figsize=(8.2, 5.8))
for label in order:
    idx = profile_names == label
    ax.scatter(
        coords[idx, 0],
        coords[idx, 1],
        label=label,
        color=palette[label],
        alpha=0.55,
        s=28,
        edgecolors="none",
    )
ax.set_title("Genomik Profillerin PCA (2B) Projeksiyonu")
ax.set_xlabel(f"PC1 (%{pca.explained_variance_ratio_[0] * 100:.1f} varyans)")
ax.set_ylabel(f"PC2 (%{pca.explained_variance_ratio_[1] * 100:.1f} varyans)")
ax.legend(title="Direnç Profili")
plt.tight_layout()
plt.savefig(FIG_DIR / "04_eda_pca_projection.png")
plt.close("all")


# --- Bölüm 4 (cell-09-cv) ---

NUMERIC_FEATURES = (
    AMR_GENES
    + DECOY_GENES
    + [
        "gc_content",
        "plasmid_count",
        "integron_detected",
        "beta_lactamase_count",
        "fq_target_mut_count",
        "efflux_porin_score",
        "total_amr_gene_burden",
        "mobile_risk_index",
    ]
)
CATEGORICAL_FEATURES = ["isolation_source"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

X = df[FEATURE_COLUMNS].copy()
y = df["amr_profile"].values
sources_all = df["isolation_source"].values

# Tabakalı %80 eğitim / %20 test bölme
X_train, X_test, y_train, y_test, src_train, src_test = train_test_split(
    X,
    y,
    sources_all,
    test_size=0.20,
    stratify=y,
    random_state=RANDOM_SEED,
)

print(f"Eğitim seti: {X_train.shape} | Test seti: {X_test.shape}")


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    num_transformer = StandardScaler() if scale_numeric else "passthrough"
    cat_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer(
        transformers=[
            ("num", num_transformer, NUMERIC_FEATURES),
            ("cat", cat_transformer, CATEGORICAL_FEATURES),
        ]
    )


def get_candidate_models() -> dict:
    models = {
        "Dummy (Stratified)": Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=False)),
                ("clf", DummyClassifier(strategy="stratified", random_state=RANDOM_SEED)),
            ]
        ),
        "Logistic Regression": Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=True)),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        class_weight="balanced",
                        random_state=RANDOM_SEED,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Extra Trees": Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    ExtraTreesClassifier(
                        n_estimators=300,
                        class_weight="balanced",
                        random_state=RANDOM_SEED,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Gradient Boosting": Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=False)),
                ("clf", GradientBoostingClassifier(random_state=RANDOM_SEED)),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        class_weight="balanced",
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        ),
        "SVC (RBF)": Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=True)),
                (
                    "clf",
                    SVC(
                        kernel="rbf",
                        probability=True,
                        class_weight="balanced",
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        ),
    }
    if HAS_XGB:
        models["XGBoost"] = Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=220,
                        max_depth=4,
                        learning_rate=0.06,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        eval_metric="mlogloss",
                        random_state=RANDOM_SEED,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
    return models


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
scoring = {
    "f1_macro": "f1_macro",
    "accuracy": "accuracy",
    "balanced_acc": "balanced_accuracy",
}

candidate_models = get_candidate_models()
cv_rows = []
for name, pipe in candidate_models.items():
    scores = cross_validate(
        pipe,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
    )
    cv_rows.append(
        {
            "Model": name,
            "CV_Macro_F1_Mean": scores["test_f1_macro"].mean(),
            "CV_Macro_F1_Std": scores["test_f1_macro"].std(),
            "CV_Accuracy_Mean": scores["test_accuracy"].mean(),
            "CV_Balanced_Acc_Mean": scores["test_balanced_acc"].mean(),
        }
    )

cv_results_df = (
    pd.DataFrame(cv_rows)
    .sort_values("CV_Macro_F1_Mean", ascending=False)
    .reset_index(drop=True)
)
cv_results_df.to_csv(OUTPUT_DIR / "model_comparison_cv.csv", index=False)

print("\n=== 5-Katlı Tabakalı Çapraz Doğrulama Sonuçları (Eğitim Seti) ===")
print(cv_results_df.round(4))

# Karşılaştırma grafiği
fig, ax = plt.subplots(figsize=(9.5, 4.8))
plot_df = cv_results_df.sort_values("CV_Macro_F1_Mean", ascending=True)
colors = ["#2C7BB6" if m != plot_df.iloc[-1]["Model"] else "#D95F02" for m in plot_df["Model"]]
ax.barh(
    plot_df["Model"],
    plot_df["CV_Macro_F1_Mean"],
    xerr=plot_df["CV_Macro_F1_Std"],
    color=colors,
    capsize=4,
    alpha=0.9,
)
for i, row in enumerate(plot_df.itertuples()):
    ax.text(
        row.CV_Macro_F1_Mean + row.CV_Macro_F1_Std + 0.008,
        i,
        f"{row.CV_Macro_F1_Mean:.3f}",
        va="center",
        fontsize=9,
    )
ax.set_xlim(0, 1.05)
ax.set_xlabel("5-Katlı CV Macro F1 (± std)")
ax.set_title("Model Karşılaştırması (Eğitim Seti Çapraz Doğrulama)")
plt.tight_layout()
plt.savefig(FIG_DIR / "05_model_comparison_cv.png")
plt.close("all")


# --- Bölüm 5 (cell-11-tuning) ---

PARAM_GRIDS = {
    "Logistic Regression": {
        "clf__C": [0.05, 0.2, 0.5, 1.0, 2.5, 5.0],
    },
    "Random Forest": {
        "clf__n_estimators": [250, 400],
        "clf__max_depth": [None, 8, 12],
        "clf__min_samples_leaf": [1, 3, 5],
    },
    "Extra Trees": {
        "clf__n_estimators": [250, 400],
        "clf__max_depth": [None, 10, 14],
        "clf__min_samples_leaf": [1, 3],
    },
    "Gradient Boosting": {
        "clf__n_estimators": [120, 200],
        "clf__max_depth": [2, 3, 4],
        "clf__learning_rate": [0.04, 0.08],
    },
    "HistGradientBoosting": {
        "clf__max_iter": [150, 250],
        "clf__max_depth": [3, 5, 7],
        "clf__learning_rate": [0.04, 0.08],
    },
    "SVC (RBF)": {
        "clf__C": [0.3, 1.0, 3.0, 6.0],
        "clf__gamma": ["scale", 0.03, 0.1],
    },
    "XGBoost": {
        "clf__n_estimators": [180, 280],
        "clf__max_depth": [3, 4],
        "clf__learning_rate": [0.04, 0.08],
    },
}

top2_names = [
    m for m in cv_results_df["Model"].tolist() if "Dummy" not in m
][:2]

tuned_rows = []
tuned_estimators = {}

for name in top2_names:
    base_pipe = clone(candidate_models[name])
    grid = GridSearchCV(
        base_pipe,
        param_grid=PARAM_GRIDS[name],
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    grid.fit(X_train, y_train)
    before = float(
        cv_results_df.loc[cv_results_df["Model"] == name, "CV_Macro_F1_Mean"].iloc[0]
    )
    after = float(grid.best_score_)
    tuned_estimators[name] = grid.best_estimator_
    tuned_rows.append(
        {
            "Model": name,
            "Before_CV_F1": before,
            "After_CV_F1": after,
            "Delta": after - before,
            "Best_Params": json.dumps(grid.best_params_),
        }
    )

tuning_df = pd.DataFrame(tuned_rows).sort_values("After_CV_F1", ascending=False).reset_index(drop=True)
tuning_df.to_csv(OUTPUT_DIR / "hyperparameter_tuning.csv", index=False)

best_model_name = tuning_df.iloc[0]["Model"]
best_model = tuned_estimators[best_model_name]

print(f"Seçilen Nihai Model: {best_model_name}")
print(tuning_df)


# --- Bölüm 6 (cell-13-eval) ---

y_pred = best_model.predict(X_test)
y_proba = best_model.predict_proba(X_test)
y_test_bin = label_binarize(y_test, classes=[0, 1, 2])

test_acc = accuracy_score(y_test, y_pred)
test_bal_acc = balanced_accuracy_score(y_test, y_pred)
test_macro_f1 = f1_score(y_test, y_pred, average="macro")
test_weighted_f1 = f1_score(y_test, y_pred, average="weighted")
test_macro_auc = roc_auc_score(y_test_bin, y_proba, average="macro", multi_class="ovr")

print(f"=== Nihai Test Sonuçları: {best_model_name} ===")
print(f"Accuracy          : {test_acc:.4f}")
print(f"Balanced Accuracy : {test_bal_acc:.4f}")
print(f"Macro F1          : {test_macro_f1:.4f}")
print(f"Weighted F1       : {test_weighted_f1:.4f}")
print(f"Macro ROC-AUC(OvR): {test_macro_auc:.4f}\n")
print(classification_report(y_test, y_pred, target_names=CLASS_LABELS, digits=4))

# 7.1 Karmaşıklık Matrisleri
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
cm_raw = confusion_matrix(y_test, y_pred)
cm_norm = confusion_matrix(y_test, y_pred, normalize="true")

ConfusionMatrixDisplay(cm_raw, display_labels=CLASS_LABELS).plot(
    ax=axes[0], cmap="Blues", colorbar=False
)
axes[0].set_title(f"{best_model_name} — Karmaşıklık Matrisi (Adet)")

ConfusionMatrixDisplay(cm_norm, display_labels=CLASS_LABELS).plot(
    ax=axes[1], cmap="Blues", values_format=".2f", colorbar=False
)
axes[1].set_title(f"{best_model_name} — Normalize (Satır = Gerçek)")

plt.tight_layout()
plt.savefig(FIG_DIR / "06_confusion_matrix.png")
plt.close("all")

# 7.2 ROC ve Precision-Recall Eğrileri (One-vs-Rest)
fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
cls_colors = ["#2E8B57", "#E69F00", "#C0392B"]

for i, (cls_name, color) in enumerate(zip(CLASS_LABELS, cls_colors)):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_proba[:, i])
    auc_i = roc_auc_score(y_test_bin[:, i], y_proba[:, i])
    axes[0].plot(fpr, tpr, color=color, lw=2, label=f"{cls_name} (AUC = {auc_i:.3f})")

    prec, rec, _ = precision_recall_curve(y_test_bin[:, i], y_proba[:, i])
    ap_i = average_precision_score(y_test_bin[:, i], y_proba[:, i])
    axes[1].plot(rec, prec, color=color, lw=2, label=f"{cls_name} (AP = {ap_i:.3f})")

axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
axes[0].set_title("One-vs-Rest ROC Eğrileri")
axes[0].set_xlabel("Yanlış Pozitif Oranı (FPR)")
axes[0].set_ylabel("Doğru Pozitif Oranı (TPR)")
axes[0].legend(loc="lower right")

axes[1].set_title("One-vs-Rest Precision-Recall Eğrileri")
axes[1].set_xlabel("Duyarlılık (Recall)")
axes[1].set_ylabel("Kesinlik (Precision)")
axes[1].legend(loc="lower left")

plt.tight_layout()
plt.savefig(FIG_DIR / "07_roc_and_pr_curves.png")
plt.close("all")


# --- Bölüm 7 (cell-15-per-abx) ---

abx_rows = []
abx_models = {}

for target_col, display_name in ANTIBIOTIC_TARGETS.items():
    y_abx = df[target_col].values
    X_tr_a, X_te_a, y_tr_a, y_te_a = train_test_split(
        X, y_abx, test_size=0.20, stratify=y_abx, random_state=RANDOM_SEED
    )
    pipe_a = Pipeline(
        [
            ("prep", build_preprocessor(scale_numeric=True)),
            (
                "clf",
                LogisticRegression(
                    C=0.5, max_iter=2000, class_weight="balanced", random_state=RANDOM_SEED
                ),
            ),
        ]
    )
    pipe_a.fit(X_tr_a, y_tr_a)
    pred_a = pipe_a.predict(X_te_a)
    prob_a = pipe_a.predict_proba(X_te_a)[:, 1]
    abx_models[target_col] = pipe_a

    abx_rows.append(
        {
            "Antibiyotik_Sinifi": display_name,
            "Direnc_Orani_%": y_abx.mean() * 100,
            "Test_Accuracy": accuracy_score(y_te_a, pred_a),
            "Test_F1": f1_score(y_te_a, pred_a),
            "Test_ROC_AUC": roc_auc_score(y_te_a, prob_a),
        }
    )

abx_results_df = pd.DataFrame(abx_rows)
abx_results_df.to_csv(OUTPUT_DIR / "per_antibiotic_results.csv", index=False)
print(abx_results_df.round(4))

fig, ax = plt.subplots(figsize=(9, 4.4))
x_pos = np.arange(len(abx_results_df))
width = 0.34
ax.bar(x_pos - width / 2, abx_results_df["Test_F1"], width, label="F1 Skoru", color="#2C7BB6")
ax.bar(x_pos + width / 2, abx_results_df["Test_ROC_AUC"], width, label="ROC-AUC", color="#D95F02")
for i, row in abx_results_df.iterrows():
    ax.text(i - width / 2, row["Test_F1"] + 0.015, f"{row['Test_F1']:.2f}", ha="center", fontsize=8.5)
    ax.text(i + width / 2, row["Test_ROC_AUC"] + 0.015, f"{row['Test_ROC_AUC']:.2f}", ha="center", fontsize=8.5)
ax.set_xticks(x_pos)
ax.set_xticklabels(abx_results_df["Antibiyotik_Sinifi"], rotation=15, ha="right")
ax.set_ylim(0, 1.08)
ax.set_ylabel("Skor")
ax.set_title("Antibiyotik Sınıfı Bazında İkili Direnç Tahmini (Test Seti)")
ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "08_per_antibiotic_performance.png")
plt.close("all")


# --- Bölüm 8 (cell-17-xai) ---

# 9.1 Permütasyon Önemi (ham giriş sütunları üzerinde!)
perm = permutation_importance(
    best_model,
    X_test,
    y_test,
    scoring="f1_macro",
    n_repeats=15,
    random_state=RANDOM_SEED,
    n_jobs=-1,
)

perm_df = (
    pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
            "is_decoy": [f in DECOY_GENES for f in FEATURE_COLUMNS],
        }
    )
    .sort_values("importance_mean", ascending=False)
    .reset_index(drop=True)
)
perm_df.to_csv(OUTPUT_DIR / "permutation_importance.csv", index=False)

top15 = perm_df.head(15).sort_values("importance_mean", ascending=True)
fig, ax = plt.subplots(figsize=(9.5, 5.8))
bar_colors = ["#999999" if d else "#1F77B4" for d in top15["is_decoy"]]
ax.barh(
    top15["feature"],
    top15["importance_mean"],
    xerr=top15["importance_std"],
    color=bar_colors,
    capsize=3,
)
ax.set_title(f"{best_model_name} — Permütasyon Önemi (İlk 15 Öznitelik)")
ax.set_xlabel("Macro F1 Skorundaki Ortalama Düşüş")
plt.tight_layout()
plt.savefig(FIG_DIR / "09_permutation_importance.png")
plt.close("all")

print("Nötr kontrol genlerinin permütasyon önemi (0'a yakın olması beklenir):")
print(perm_df[perm_df["is_decoy"]].round(5))

# 9.2 SHAP Analizi (isteğe bağlı, kuruluysa ve desteklenen modelse)
if HAS_SHAP:
    try:
        prep_step = best_model.named_steps["prep"]
        clf_step = best_model.named_steps["clf"]
        X_test_tx = prep_step.transform(X_test)
        tx_feature_names = prep_step.get_feature_names_out()

        if isinstance(
            clf_step,
            (RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier),
        ) or (HAS_XGB and isinstance(clf_step, XGBClassifier)):
            explainer = shap.TreeExplainer(clf_step)
            sv = explainer.shap_values(X_test_tx)
        elif isinstance(clf_step, LogisticRegression):
            X_train_tx = prep_step.transform(X_train)
            explainer = shap.LinearExplainer(clf_step, X_train_tx)
            sv = explainer.shap_values(X_test_tx)
        else:
            sv = None
            print(f"Not: {best_model_name} için hızlı SHAP desteklenmiyor; permütasyon önemi kullanıldı.")

        if sv is not None:
            if isinstance(sv, list):
                mean_abs_shap = np.mean([np.abs(a).mean(axis=0) for a in sv], axis=0)
            else:
                arr = np.asarray(sv)
                if arr.ndim == 3:
                    mean_abs_shap = np.abs(arr).mean(axis=(0, 2))
                else:
                    mean_abs_shap = np.abs(arr).mean(axis=0)

            shap_df = (
                pd.DataFrame({"feature": tx_feature_names, "mean_abs_shap": mean_abs_shap})
                .sort_values("mean_abs_shap", ascending=False)
                .head(15)
                .sort_values("mean_abs_shap", ascending=True)
            )
            fig, ax = plt.subplots(figsize=(9.5, 5.5))
            ax.barh(shap_df["feature"], shap_df["mean_abs_shap"], color="#2E8B57")
            ax.set_title(f"{best_model_name} — SHAP Ortalama |Katkı| (İlk 15)")
            ax.set_xlabel("Ortalama |SHAP Değeri| (Sınıflar Ortalaması)")
            plt.tight_layout()
            plt.savefig(FIG_DIR / "10_shap_importance.png")
            plt.close("all")
    except Exception as exc:
        print(f"SHAP hesaplaması atlandı ({exc}). Permütasyon önemi sonuçları geçerlidir.")
else:
    print("SHAP kurulu değil; XAI için permütasyon önemi grafiği oluşturuldu.")


# --- Bölüm 9 (cell-19-bias) ---

# 10.1 Kaynak bazında test performansı
source_rows = []
for src in sorted(np.unique(src_test)):
    mask = src_test == src
    source_rows.append(
        {
            "Izolasyon_Kaynagi": src,
            "Test_Ornek_Sayisi": int(mask.sum()),
            "Accuracy": accuracy_score(y_test[mask], y_pred[mask]),
            "Macro_F1": f1_score(y_test[mask], y_pred[mask], average="macro", zero_division=0),
            "Hata_Orani_%": (y_test[mask] != y_pred[mask]).mean() * 100,
        }
    )

source_eval_df = pd.DataFrame(source_rows)
source_eval_df.to_csv(OUTPUT_DIR / "source_bias_analysis.csv", index=False)
print("=== İzolasyon Kaynağına Göre Test Seti Performansı ===")
print(source_eval_df.round(4))

# 10.2 Domain Shift Deneyi: Yalnızca Hastane verisiyle eğit, diğer kaynaklarda test et
hosp_mask = df["isolation_source"] == "Klinik_Hastane"
X_hosp = df.loc[hosp_mask, FEATURE_COLUMNS]
y_hosp = df.loc[hosp_mask, "amr_profile"].values
X_other = df.loc[~hosp_mask, FEATURE_COLUMNS]
y_other = df.loc[~hosp_mask, "amr_profile"].values
src_other = df.loc[~hosp_mask, "isolation_source"].values

shift_model = clone(best_model)
shift_model.fit(X_hosp, y_hosp)

shift_rows = []
# Hastane içi referans (5-katlı CV)
hosp_cv = cross_validate(shift_model, X_hosp, y_hosp, cv=cv, scoring="f1_macro", n_jobs=-1)
shift_rows.append(
    {"Degerlendirme_Grubu": "Klinik_Hastane (5-Kat CV)", "Ornek": len(y_hosp), "Macro_F1": hosp_cv["test_f1_macro"].mean()}
)
for src in sorted(np.unique(src_other)):
    m = src_other == src
    p = shift_model.predict(X_other.loc[m])
    shift_rows.append(
        {
            "Degerlendirme_Grubu": f"{src} (OOD)",
            "Ornek": int(m.sum()),
            "Macro_F1": f1_score(y_other[m], p, average="macro", zero_division=0),
        }
    )

shift_df = pd.DataFrame(shift_rows)
fig, ax = plt.subplots(figsize=(8.8, 4.2))
colors_s = ["#2E8B57" if "CV" in g else "#C0392B" for g in shift_df["Degerlendirme_Grubu"]]
ax.bar(shift_df["Degerlendirme_Grubu"], shift_df["Macro_F1"], color=colors_s, alpha=0.88)
for i, r in shift_df.iterrows():
    ax.text(i, r["Macro_F1"] + 0.015, f"{r['Macro_F1']:.3f}", ha="center", fontsize=9)
ax.set_ylim(0, 1.05)
ax.set_ylabel("Macro F1")
ax.set_title("Domain Shift Testi: Yalnızca Hastane Verisiyle Eğitilen Model")
plt.xticks(rotation=15, ha="right")
plt.tight_layout()
plt.savefig(FIG_DIR / "11_domain_shift_analysis.png")
plt.close("all")
print(shift_df.round(4))

# 10.3 Yanlış sınıflandırılan örneklerden bir kesit
errors_df = X_test.copy()
errors_df["gercek"] = [CLASS_LABELS[i] for i in y_test]
errors_df["tahmin"] = [CLASS_LABELS[i] for i in y_pred]
errors_df["max_olasilik"] = y_proba.max(axis=1)
misclassified = errors_df[errors_df["gercek"] != errors_df["tahmin"]]
print(f"\nToplam test hatası: {len(misclassified)} / {len(y_test)} (%{len(misclassified)/len(y_test)*100:.1f})")
print(
    misclassified[
        ["isolation_source", "total_amr_gene_burden", "beta_lactamase_count", "fq_target_mut_count", "gercek", "tahmin", "max_olasilik"]
    ].head(8).round(3)
)


# --- Bölüm 10 (cell-21-infer) ---

def predict_isolate(isolate_profile: dict) -> dict:
    """Tek bir E. coli izolatı için MDR ve antibiyotik sınıfı direnç tahmini yapar."""
    row = {g: 0 for g in AMR_GENES + DECOY_GENES}
    row.update(
        {
            "isolation_source": "Klinik_Hastane",
            "gc_content": 50.8,
            "plasmid_count": 0,
            "integron_detected": 0,
        }
    )
    row.update(isolate_profile)
    sample_df = add_biological_features(pd.DataFrame([row]))[FEATURE_COLUMNS]

    probs = best_model.predict_proba(sample_df)[0]
    pred_idx = int(np.argmax(probs))

    abx_probs = {
        display_name: float(abx_models[col].predict_proba(sample_df)[0, 1])
        for col, display_name in ANTIBIOTIC_TARGETS.items()
    }
    return {
        "tahmin_profil": CLASS_LABELS[pred_idx],
        "sinif_olasiliklari": {CLASS_LABELS[i]: round(float(probs[i]), 3) for i in range(3)},
        "antibiyotik_direnc_olasiliklari": {k: round(v, 3) for k, v in abx_probs.items()},
    }


sample_cases = {
    "Vaka 1 — Çevresel Duyarlı Adayı": {
        "isolation_source": "Cevre_Su",
        "plasmid_count": 0,
        "integron_detected": 0,
    },
    "Vaka 2 — Tek Sınıf (β-Laktam) Riski": {
        "isolation_source": "Klinik_Ayaktan",
        "plasmid_count": 1,
        "bla_tem": 1,
    },
    "Vaka 3 — Florokinolon + Tetrasiklin Taşıyıcı": {
        "isolation_source": "Gida_Hayvan",
        "plasmid_count": 2,
        "integron_detected": 1,
        "gyra_s83l": 1,
        "teta": 1,
        "sul1": 1,
    },
    "Vaka 4 — Yüksek Riskli Hastane MDR Adayı": {
        "isolation_source": "Klinik_Hastane",
        "plasmid_count": 4,
        "integron_detected": 1,
        "bla_ctxm": 1,
        "bla_ndm": 1,
        "gyra_s83l": 1,
        "parc_s80i": 1,
        "aac6_ib": 1,
        "teta": 1,
        "ompf_loss": 1,
        "acrab_efflux": 1,
    },
}

for case_name, profile in sample_cases.items():
    res = predict_isolate(profile)
    print(f"\n--- {case_name} ---")
    print(f"Tahmin Edilen Profil : {res['tahmin_profil']}")
    print(f"Sınıf Olasılıkları   : {res['sinif_olasiliklari']}")
    print("Antibiyotik Sınıfı Direnç Olasılıkları:")
    for abx, p in res["antibiyotik_direnc_olasiliklari"].items():
        print(f"  - {abx}: %{p * 100:.1f}")

print("\n[Uyarı] Bu çıktılar sentetik eğitim verisiyle üretilmiştir; klinik karar için kullanılamaz.")


# --- Bölüm 11 (cell-23-summary) ---

summary = {
    "dataset": "sentetik_ecoli_amr_kohortu",
    "n_samples": int(len(df)),
    "n_features": int(len(FEATURE_COLUMNS)),
    "random_seed": RANDOM_SEED,
    "best_model": best_model_name,
    "test_metrics": {
        "accuracy": round(float(test_acc), 4),
        "balanced_accuracy": round(float(test_bal_acc), 4),
        "macro_f1": round(float(test_macro_f1), 4),
        "weighted_f1": round(float(test_weighted_f1), 4),
        "macro_roc_auc_ovr": round(float(test_macro_auc), 4),
    },
    "class_distribution": {
        CLASS_LABELS[int(k)]: int(v) for k, v in class_counts.items()
    },
    "top_5_features_by_permutation": perm_df.head(5)[["feature", "importance_mean"]].to_dict(
        orient="records"
    ),
}

with open(OUTPUT_DIR / "metrics_summary.json", "w", encoding="utf-8") as fh:
    json.dump(summary, fh, ensure_ascii=False, indent=2)

saved_files = sorted(str(p) for p in OUTPUT_DIR.rglob("*") if p.is_file())
print("Kaydedilen dosyalar:")
for f in saved_files:
    print("  -", f)

# İsteğe bağlı: Colab'da çıktıları zip olarak indirmek için aşağıdaki satırların yorumunu kaldırın:
# import shutil
# from google.colab import files
# shutil.make_archive("amr_outputs", "zip", OUTPUT_DIR)
# files.download("amr_outputs.zip")
