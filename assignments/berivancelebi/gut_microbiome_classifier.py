"""Bağırsak Mikrobiyomu Hastalık Sınıflandırması ve Açıklanabilir Yapay Zekâ (Bio-AI).

Kullanım (yerel ortam):
    pip install -r requirements.txt
    python gut_microbiome_classifier.py

Bu betik, gut_microbiome_classifier.ipynb ile aynı iş akışını terminalden çalıştırır.
Grafikler outputs/figures/ altına, tablolar outputs/ altına kaydedilir.
"""

import matplotlib

matplotlib.use("Agg")

# --- Bölüm 1 (mb-03-setup) ---

import importlib
import importlib.util
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import kruskal
from sklearn.base import BaseEstimator, TransformerMixin, clone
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
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import SVC

HAS_XGB = importlib.util.find_spec("xgboost") is not None
if HAS_XGB:
    from xgboost import XGBClassifier

HAS_SHAP = importlib.util.find_spec("shap") is not None
if HAS_SHAP:
    import shap

RANDOM_SEED = 2026
OUTPUT_DIR = Path("outputs")
FIG_DIR = OUTPUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

np.random.seed(RANDOM_SEED)
sns.set_theme(style="whitegrid", context="notebook", palette="deep")
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.bbox"] = "tight"

print(f"Python: {sys.version.split()[0]}")
print(f"XGBoost: {HAS_XGB} | SHAP: {HAS_SHAP}")
print(f"Çıktı klasörü: {OUTPUT_DIR.resolve()}")


# --- Bölüm 2 (mb-05-data) ---

REAL_DATA_PATH = None
DEFAULT_DATA_PATH = Path("data") / "gut_microbiome_cohort.csv"

SCFA_TAXA = [
    "faecalibacterium_prausnitzii",
    "roseburia_intestinalis",
    "eubacterium_rectale",
    "akkermansia_muciniphila",
    "bifidobacterium_longum",
    "bacteroides_thetaiotaomicron",
]
CORE_TAXA = [
    "bacteroides_vulgatus",
    "blautia_obeum",
    "prevotella_copri",
    "ruminococcus_bromii",
    "alistipes_putredinis",
    "parabacteroides_distasonis",
]
PATHOBIONT_TAXA = [
    "escherichia_shigella",
    "fusobacterium_nucleatum",
    "klebsiella_pneumoniae",
    "ruminococcus_gnavus",
    "veillonella_parvula",
    "clostridioides_difficile",
]
DECOY_TAXA = ["lactococcus_ctrl", "halomonas_ctrl"]
ALL_TAXA = SCFA_TAXA + CORE_TAXA + PATHOBIONT_TAXA + DECOY_TAXA

# Firmicutes / Bacteroidetes oranı için grup tanımları
FIRMICUTES_TAXA = [
    "faecalibacterium_prausnitzii",
    "roseburia_intestinalis",
    "eubacterium_rectale",
    "blautia_obeum",
    "ruminococcus_bromii",
    "ruminococcus_gnavus",
    "veillonella_parvula",
    "clostridioides_difficile",
]
BACTEROIDETES_TAXA = [
    "bacteroides_thetaiotaomicron",
    "bacteroides_vulgatus",
    "prevotella_copri",
    "alistipes_putredinis",
    "parabacteroides_distasonis",
]

CLASS_LABELS = ["Saglikli", "IBD", "Obezite_Metabolik"]
PALETTE = {
    "Saglikli": "#2E8B57",
    "IBD": "#C0392B",
    "Obezite_Metabolik": "#E69F00",
}


def simulate_microbiome_cohort(n_samples: int = 1200, seed: int = 2026) -> pd.DataFrame:
    """Dirichlet örneklemesi, sıfır-şişkinlik ve antibiyotik karıştırıcısı ile sentetik kohort üretir."""
    rng = np.random.default_rng(seed)
    alpha_profiles = {
        0: np.array([5.2, 3.0, 2.8, 2.6, 2.2, 3.2, 4.0, 2.8, 2.6, 2.5, 2.1, 1.9, 0.65, 0.35, 0.40, 0.65, 0.60, 0.12, 0.55, 0.45]),
        1: np.array([1.8, 1.1, 1.2, 1.1, 1.1, 2.4, 3.5, 2.0, 1.7, 1.3, 1.2, 1.3, 3.60, 2.20, 2.40, 3.00, 2.30, 0.90, 0.55, 0.45]),
        2: np.array([3.1, 2.0, 2.1, 0.95, 1.3, 2.1, 3.2, 3.4, 3.0, 2.7, 1.4, 1.2, 1.45, 0.65, 0.85, 1.90, 1.15, 0.20, 0.55, 0.45]),
    }

    rows = []
    for i in range(n_samples):
        status = int(rng.choice([0, 1, 2], p=[0.40, 0.30, 0.30]))
        if status == 0:
            age = float(np.clip(rng.normal(38.0, 11.5), 18, 78))
            bmi = float(np.clip(rng.normal(23.2, 2.9), 18.0, 34.0))
            abx = int(rng.random() < 0.09)
            fiber = float(np.clip(rng.normal(6.8, 1.6), 1.0, 10.0))
        elif status == 1:
            age = float(np.clip(rng.normal(41.0, 13.0), 18, 78))
            bmi = float(np.clip(rng.normal(22.8, 3.6), 16.5, 35.0))
            abx = int(rng.random() < 0.36)
            fiber = float(np.clip(rng.normal(4.5, 1.7), 1.0, 10.0))
        else:
            age = float(np.clip(rng.normal(47.0, 12.0), 18, 80))
            bmi = float(np.clip(rng.normal(31.8, 3.9), 23.5, 46.0))
            abx = int(rng.random() < 0.16)
            fiber = float(np.clip(rng.normal(3.9, 1.5), 1.0, 10.0))

        seq_depth = int(np.clip(rng.normal(48000, 14000), 12000, 120000))
        alpha = alpha_profiles[status].copy()
        if abx == 1:
            alpha[:6] *= 0.58
            alpha[12:18] *= 1.65
        alpha[:6] *= max(0.65, 1.0 + 0.04 * (fiber - 5.0))

        vals = rng.gamma(alpha)
        for j, t_name in enumerate(ALL_TAXA):
            drop_p = 0.0
            if t_name == "clostridioides_difficile":
                drop_p = 0.45 if status == 1 else 0.80
            elif t_name == "fusobacterium_nucleatum":
                drop_p = 0.12 if status == 1 else 0.42
            elif t_name == "klebsiella_pneumoniae":
                drop_p = 0.08 if status == 1 else 0.30
            elif t_name in DECOY_TAXA:
                drop_p = 0.25
            if rng.random() < drop_p:
                vals[j] = 0.0

        vals = vals / vals.sum()
        row = {
            "sample_id": f"MB_{i + 1:04d}",
            "age": round(age, 1),
            "bmi": round(bmi, 2),
            "antibiotic_recent": abx,
            "diet_fiber_score": round(fiber, 2),
            "sequencing_depth": seq_depth,
        }
        for t_name, v in zip(ALL_TAXA, vals):
            row[t_name] = float(v)
        row["status"] = status
        row["status_label"] = CLASS_LABELS[status]
        rows.append(row)

    return pd.DataFrame(rows)


if REAL_DATA_PATH is not None and Path(REAL_DATA_PATH).exists():
    raw_df = pd.read_csv(REAL_DATA_PATH)
    print(f"Harici veri yüklendi: {REAL_DATA_PATH} -> {raw_df.shape}")
elif DEFAULT_DATA_PATH.exists():
    raw_df = pd.read_csv(DEFAULT_DATA_PATH)
    print(f"Depodaki veri seti yüklendi: {DEFAULT_DATA_PATH} -> {raw_df.shape}")
else:
    raw_df = simulate_microbiome_cohort(n_samples=1200, seed=RANDOM_SEED)
    print(f"Sentetik mikrobiyom kohortu oluşturuldu: {raw_df.shape}")

row_sums = raw_df[ALL_TAXA].sum(axis=1)
print(f"Satır toplamları -> min={row_sums.min():.6f}, max={row_sums.max():.6f}")
print("\nSınıf Dağılımı:")
for idx, lbl in enumerate(CLASS_LABELS):
    cnt = int((raw_df["status"] == idx).sum())
    print(f"  {idx} ({lbl}): {cnt} (%{cnt / len(raw_df) * 100:.1f})")

print("\nYakın Tarihli Antibiyotik Kullanım Oranları:")
print(raw_df.groupby("status_label")["antibiotic_recent"].mean().mul(100).round(1))
raw_df.head()


# --- Bölüm 3 (mb-07-feat) ---

EPS = 1e-6


class CLRTransformer(BaseEstimator, TransformerMixin):
    """Kompozisyonel bolluk matrisi için satır bazlı Centered Log-Ratio dönüşümü."""

    def __init__(self, eps: float = 1e-6):
        self.eps = eps

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float)
        arr_pos = np.clip(arr, 0.0, None) + self.eps
        log_arr = np.log(arr_pos)
        geo_mean_log = log_arr.mean(axis=1, keepdims=True)
        return log_arr - geo_mean_log


def add_ecological_features(df_in: pd.DataFrame) -> pd.DataFrame:
    """Etiket bilgisi kullanmadan mikrobiyom ekoloji ve disbiyozis indekslerini üretir."""
    out = df_in.copy()
    taxa_mat = np.clip(out[ALL_TAXA].to_numpy(dtype=float), 0.0, None)

    # Shannon entropisi
    safe_p = np.where(taxa_mat > 0, taxa_mat, 1.0)
    shannon = -np.where(taxa_mat > 0, taxa_mat * np.log(safe_p), 0.0).sum(axis=1)
    simpson = 1.0 - np.sum(taxa_mat ** 2, axis=1)
    richness = np.sum(taxa_mat > 0.001, axis=1)

    scfa_sum = out[SCFA_TAXA].sum(axis=1)
    patho_sum = out[PATHOBIONT_TAXA].sum(axis=1)
    firm_sum = out[FIRMICUTES_TAXA].sum(axis=1)
    bact_sum = out[BACTEROIDETES_TAXA].sum(axis=1)

    out["shannon_entropy"] = shannon
    out["simpson_index"] = simpson
    out["richness_observed"] = richness
    out["scfa_producer_sum"] = scfa_sum
    out["pathobiont_sum"] = patho_sum
    out["fb_log_ratio"] = np.log((firm_sum + EPS) / (bact_sum + EPS))
    out["dysbiosis_index"] = np.log((patho_sum + EPS) / (scfa_sum + EPS))
    return out


df = add_ecological_features(raw_df)
ECOLOGY_FEATURES = [
    "shannon_entropy",
    "simpson_index",
    "richness_observed",
    "scfa_producer_sum",
    "pathobiont_sum",
    "fb_log_ratio",
    "dysbiosis_index",
]
CONTEXT_FEATURES = ["age", "bmi", "antibiotic_recent", "diet_fiber_score"]

# Kruskal-Wallis istatistiksel testi (sınıflar arası alfa çeşitlilik ve disbiyozis farkı)
print("=== Sınıflar Arası Kruskal-Wallis Testleri ===")
for col in ["shannon_entropy", "simpson_index", "dysbiosis_index", "fb_log_ratio"]:
    groups = [df.loc[df["status"] == c, col].values for c in (0, 1, 2)]
    stat, pval = kruskal(*groups)
    print(f"  {col:<20s} -> H = {stat:7.2f}, p = {pval:.3e}")

df.to_csv(OUTPUT_DIR / "gut_microbiome_features.csv", index=False)
df[["sample_id", "status_label"] + ECOLOGY_FEATURES].head()


# --- Bölüm 4 (mb-09-eda) ---

# 5.1 Sınıf ve antibiyotik dağılımı
fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
sns.countplot(
    data=df, x="status_label", order=CLASS_LABELS, palette=PALETTE, ax=axes[0]
)
axes[0].set_title("Mikrobiyom Kohort Sınıf Dağılımı (n=1200)")
axes[0].set_xlabel("Klinik Durum")
axes[0].set_ylabel("Örnek Sayısı")
for p in axes[0].patches:
    h = int(p.get_height())
    axes[0].annotate(
        f"{h}\n(%{h / len(df) * 100:.1f})",
        (p.get_x() + p.get_width() / 2.0, h),
        ha="center",
        va="bottom",
        fontsize=9,
    )
axes[0].set_ylim(0, df["status_label"].value_counts().max() * 1.22)

abx_rate = (
    df.groupby("status_label")["antibiotic_recent"].mean().reindex(CLASS_LABELS) * 100
)
axes[1].bar(
    CLASS_LABELS,
    abx_rate.values,
    color=[PALETTE[c] for c in CLASS_LABELS],
    alpha=0.88,
)
for i, val in enumerate(abx_rate.values):
    axes[1].text(i, val + 1.2, f"%{val:.1f}", ha="center", fontsize=9.5)
axes[1].set_ylim(0, abx_rate.max() + 10)
axes[1].set_title("Yakın Tarihli Antibiyotik Kullanım Oranı (%)")
axes[1].set_xlabel("Klinik Durum")
axes[1].set_ylabel("Antibiyotik Kullanımı (%)")
plt.tight_layout()
plt.savefig(FIG_DIR / "01_eda_class_and_antibiotics.png")
plt.close("all")

# 5.2 Alfa çeşitlilik ve disbiyozis kutu grafikleri
fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
for ax, col, title in zip(
    axes,
    ["shannon_entropy", "dysbiosis_index", "fb_log_ratio"],
    ["Shannon Entropisi (Alfa Çeşitlilik)", "Disbiyozis İndeksi (log Patobiyont/SCFA)", "log(Firmicutes / Bacteroidetes)"],
):
    sns.boxplot(
        data=df, x="status_label", y=col, order=CLASS_LABELS, palette=PALETTE, ax=ax
    )
    ax.set_title(title)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=12)
plt.tight_layout()
plt.savefig(FIG_DIR / "02_eda_alpha_diversity_boxplots.png")
plt.close("all")

# 5.3 Sınıfa göre ortalama takson bolluk ısı haritası (log10 skala okunaklılığı)
taxa_means = df.groupby("status_label")[ALL_TAXA].mean().reindex(CLASS_LABELS) * 100
fig, ax = plt.subplots(figsize=(15.5, 4.3))
sns.heatmap(
    taxa_means,
    annot=True,
    fmt=".1f",
    cmap="YlGnBu",
    cbar_kws={"label": "Ortalama Göreli Bolluk (%)"},
    ax=ax,
)
ax.set_title("Klinik Durumlara Göre Ortalama Takson Bollukları (%)")
ax.set_xlabel("Taksonlar (sağdaki 2 sütun nötr kontrol)")
ax.set_ylabel("Klinik Durum")
plt.xticks(rotation=38, ha="right")
plt.tight_layout()
plt.savefig(FIG_DIR / "03_eda_taxa_abundance_heatmap.png")
plt.close("all")

# 5.4 Aitchison (CLR + PCA) beta çeşitlilik projeksiyonu
X_clr = CLRTransformer(eps=EPS).fit_transform(df[ALL_TAXA].values)
X_clr_std = StandardScaler().fit_transform(X_clr)
pca = PCA(n_components=2, random_state=RANDOM_SEED)
coords = pca.fit_transform(X_clr_std)

fig, ax = plt.subplots(figsize=(8.2, 5.8))
for lbl in CLASS_LABELS:
    idx = df["status_label"] == lbl
    ax.scatter(
        coords[idx, 0],
        coords[idx, 1],
        label=lbl,
        color=PALETTE[lbl],
        alpha=0.58,
        s=30,
        edgecolors="none",
    )
ax.set_title("Aitchison (CLR + PCA) Beta-Çeşitlilik Projeksiyonu")
ax.set_xlabel(f"PC1 (%{pca.explained_variance_ratio_[0] * 100:.1f} varyans)")
ax.set_ylabel(f"PC2 (%{pca.explained_variance_ratio_[1] * 100:.1f} varyans)")
ax.legend(title="Klinik Durum")
plt.tight_layout()
plt.savefig(FIG_DIR / "04_eda_aitchison_pca.png")
plt.close("all")


# --- Bölüm 5 (mb-11-cv) ---

FEATURE_COLUMNS = ALL_TAXA + ECOLOGY_FEATURES + CONTEXT_FEATURES
X = df[FEATURE_COLUMNS].copy()
y = df["status"].values
abx_all = df["antibiotic_recent"].values

X_train, X_test, y_train, y_test, abx_train, abx_test = train_test_split(
    X, y, abx_all, test_size=0.20, stratify=y, random_state=RANDOM_SEED
)
print(f"Eğitim seti: {X_train.shape} | Test seti: {X_test.shape}")


def build_clr_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    taxa_pipe = Pipeline(
        [
            ("clr", CLRTransformer(eps=EPS)),
            ("scaler", StandardScaler() if scale_numeric else "passthrough"),
        ]
    )
    other_cols = ECOLOGY_FEATURES + CONTEXT_FEATURES
    other_pipe = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        transformers=[
            ("taxa_clr", taxa_pipe, ALL_TAXA),
            ("meta_eco", other_pipe, other_cols),
        ]
    )


def get_candidate_models() -> dict:
    models = {
        "Dummy (Stratified)": Pipeline(
            [
                ("prep", build_clr_preprocessor(scale_numeric=False)),
                ("clf", DummyClassifier(strategy="stratified", random_state=RANDOM_SEED)),
            ]
        ),
        "Logistic Regression": Pipeline(
            [
                ("prep", build_clr_preprocessor(scale_numeric=True)),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000, class_weight="balanced", random_state=RANDOM_SEED
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("prep", build_clr_preprocessor(scale_numeric=False)),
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
                ("prep", build_clr_preprocessor(scale_numeric=False)),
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
                ("prep", build_clr_preprocessor(scale_numeric=False)),
                ("clf", GradientBoostingClassifier(random_state=RANDOM_SEED)),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            [
                ("prep", build_clr_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        class_weight="balanced", random_state=RANDOM_SEED
                    ),
                ),
            ]
        ),
        "SVC (RBF)": Pipeline(
            [
                ("prep", build_clr_preprocessor(scale_numeric=True)),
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
                ("prep", build_clr_preprocessor(scale_numeric=False)),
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
scoring = {"f1_macro": "f1_macro", "accuracy": "accuracy", "balanced_acc": "balanced_accuracy"}

# 6.1 Ana model karşılaştırması (CLR + Ekoloji + Bağlam)
candidate_models = get_candidate_models()
cv_rows = []
for name, pipe in candidate_models.items():
    scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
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
    pd.DataFrame(cv_rows).sort_values("CV_Macro_F1_Mean", ascending=False).reset_index(drop=True)
)
cv_results_df.to_csv(OUTPUT_DIR / "model_comparison_cv.csv", index=False)
print("=== 5-Katlı Tabakalı CV Sonuçları (CLR + Ekoloji + Bağlam) ===")
print(cv_results_df.round(4))

# 6.2 Ablasyon: Ham Takson vs CLR Takson vs CLR + Ekoloji + Bağlam (Logistic Regression ile)
ablation_configs = {
    "Ham Takson (20)": Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_SEED)),
        ]
    ),
    "CLR Takson (20)": Pipeline(
        [
            ("clr", CLRTransformer(eps=EPS)),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_SEED)),
        ]
    ),
    "CLR + Ekoloji (27)": Pipeline(
        [
            (
                "prep",
                ColumnTransformer(
                    [
                        ("clr", Pipeline([("c", CLRTransformer(eps=EPS)), ("s", StandardScaler())]), ALL_TAXA),
                        ("eco", StandardScaler(), ECOLOGY_FEATURES),
                    ]
                ),
            ),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_SEED)),
        ]
    ),
    "CLR + Ekoloji + Bağlam (31)": candidate_models["Logistic Regression"],
}

ablation_rows = []
for cfg_name, pipe in ablation_configs.items():
    cols_use = ALL_TAXA if "Takson (20)" in cfg_name else (ALL_TAXA + ECOLOGY_FEATURES if "Bağlam" not in cfg_name else FEATURE_COLUMNS)
    sc = cross_validate(pipe, X_train[cols_use], y_train, cv=cv, scoring="f1_macro", n_jobs=-1)
    ablation_rows.append(
        {
            "Temsil": cfg_name,
            "Ozellik_Sayisi": len(cols_use),
            "CV_Macro_F1_Mean": sc["test_score"].mean(),
            "CV_Macro_F1_Std": sc["test_score"].std(),
        }
    )

ablation_df = pd.DataFrame(ablation_rows)
ablation_df.to_csv(OUTPUT_DIR / "representation_ablation.csv", index=False)
print("\n=== Temsil Ablasyonu (Logistic Regression, 5-Kat CV) ===")
print(ablation_df.round(4))

# Karşılaştırma grafikleri
fig, axes = plt.subplots(1, 2, figsize=(14, 4.9))
plot_df = cv_results_df.sort_values("CV_Macro_F1_Mean", ascending=True)
colors = ["#2C7BB6" if m != plot_df.iloc[-1]["Model"] else "#D95F02" for m in plot_df["Model"]]
axes[0].barh(plot_df["Model"], plot_df["CV_Macro_F1_Mean"], xerr=plot_df["CV_Macro_F1_Std"], color=colors, capsize=3)
axes[0].set_xlim(0, 1.08)
axes[0].set_xlabel("CV Macro F1 (± std)")
axes[0].set_title("Model Karşılaştırması (5-Kat CV)")

axes[1].bar(ablation_df["Temsil"], ablation_df["CV_Macro_F1_Mean"], yerr=ablation_df["CV_Macro_F1_Std"], color="#2E8B57", capsize=4, alpha=0.88)
axes[1].set_ylim(0, 1.08)
axes[1].set_ylabel("CV Macro F1 (± std)")
axes[1].set_title("Temsil Ablasyonu: Ham vs CLR vs Ekoloji")
axes[1].tick_params(axis="x", rotation=18)

plt.tight_layout()
plt.savefig(FIG_DIR / "05_model_comparison_and_ablation.png")
plt.close("all")


# --- Bölüm 6 (mb-13-tune) ---

PARAM_GRIDS = {
    "Logistic Regression": {"clf__C": [0.05, 0.2, 0.5, 1.0, 2.5, 5.0]},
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

top2_names = [m for m in cv_results_df["Model"].tolist() if "Dummy" not in m][:2]
tuned_rows = []
tuned_estimators = {}

for name in top2_names:
    grid = GridSearchCV(
        clone(candidate_models[name]),
        param_grid=PARAM_GRIDS[name],
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    grid.fit(X_train, y_train)
    before = float(cv_results_df.loc[cv_results_df["Model"] == name, "CV_Macro_F1_Mean"].iloc[0])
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


# --- Bölüm 7 (mb-15-eval) ---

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

# 8.1 Karmaşıklık Matrisleri
fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.7))
ConfusionMatrixDisplay(
    confusion_matrix(y_test, y_pred), display_labels=CLASS_LABELS
).plot(ax=axes[0], cmap="Greens", colorbar=False)
axes[0].set_title(f"{best_model_name} — Karmaşıklık Matrisi (Adet)")

ConfusionMatrixDisplay(
    confusion_matrix(y_test, y_pred, normalize="true"), display_labels=CLASS_LABELS
).plot(ax=axes[1], cmap="Greens", values_format=".2f", colorbar=False)
axes[1].set_title(f"{best_model_name} — Normalize (Satır = Gerçek)")

plt.tight_layout()
plt.savefig(FIG_DIR / "06_confusion_matrix.png")
plt.close("all")

# 8.2 ROC & Precision-Recall Eğrileri
fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8))
for i, lbl in enumerate(CLASS_LABELS):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_proba[:, i])
    auc_i = roc_auc_score(y_test_bin[:, i], y_proba[:, i])
    axes[0].plot(fpr, tpr, color=PALETTE[lbl], lw=2, label=f"{lbl} (AUC={auc_i:.3f})")

    prec, rec, _ = precision_recall_curve(y_test_bin[:, i], y_proba[:, i])
    ap_i = average_precision_score(y_test_bin[:, i], y_proba[:, i])
    axes[1].plot(rec, prec, color=PALETTE[lbl], lw=2, label=f"{lbl} (AP={ap_i:.3f})")

axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.55)
axes[0].set_title("One-vs-Rest ROC Eğrileri")
axes[0].set_xlabel("FPR")
axes[0].set_ylabel("TPR")
axes[0].legend(loc="lower right")

axes[1].set_title("One-vs-Rest Precision-Recall Eğrileri")
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].legend(loc="lower left")

plt.tight_layout()
plt.savefig(FIG_DIR / "07_roc_and_pr_curves.png")
plt.close("all")


# --- Bölüm 8 (mb-17-xai) ---

# 9.1 Permütasyon Önemi
perm = permutation_importance(
    best_model, X_test, y_test, scoring="f1_macro", n_repeats=15, random_state=RANDOM_SEED, n_jobs=-1
)
perm_df = (
    pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
            "is_decoy": [f in DECOY_TAXA for f in FEATURE_COLUMNS],
        }
    )
    .sort_values("importance_mean", ascending=False)
    .reset_index(drop=True)
)
perm_df.to_csv(OUTPUT_DIR / "permutation_importance.csv", index=False)

top15 = perm_df.head(15).sort_values("importance_mean", ascending=True)
fig, ax = plt.subplots(figsize=(9.5, 5.8))
bar_colors = ["#999999" if d else "#2C7BB6" for d in top15["is_decoy"]]
ax.barh(top15["feature"], top15["importance_mean"], xerr=top15["importance_std"], color=bar_colors, capsize=3)
ax.set_title(f"{best_model_name} — Permütasyon Önemi (İlk 15 Öznitelik)")
ax.set_xlabel("Macro F1 Skorundaki Ortalama Düşüş")
plt.tight_layout()
plt.savefig(FIG_DIR / "08_permutation_importance.png")
plt.close("all")

print("Nötr kontrol taksonlarının permütasyon önemi (0'a yakın olması beklenir):")
print(perm_df[perm_df["is_decoy"]].round(5))

# 9.2 SHAP (isteğe bağlı)
if HAS_SHAP:
    try:
        prep_step = best_model.named_steps["prep"]
        clf_step = best_model.named_steps["clf"]
        X_test_tx = prep_step.transform(X_test)
        tx_names = list(ALL_TAXA) + list(ECOLOGY_FEATURES) + list(CONTEXT_FEATURES)

        if isinstance(clf_step, (RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier)) or (
            HAS_XGB and isinstance(clf_step, XGBClassifier)
        ):
            explainer = shap.TreeExplainer(clf_step)
            sv = explainer.shap_values(X_test_tx)
        elif isinstance(clf_step, LogisticRegression):
            X_train_tx = prep_step.transform(X_train)
            explainer = shap.LinearExplainer(clf_step, X_train_tx)
            sv = explainer.shap_values(X_test_tx)
        else:
            sv = None
            print(f"{best_model_name} için hızlı SHAP desteklenmiyor; permütasyon önemi kullanıldı.")

        if sv is not None:
            if isinstance(sv, list):
                mean_abs = np.mean([np.abs(a).mean(axis=0) for a in sv], axis=0)
            else:
                arr = np.asarray(sv)
                mean_abs = np.abs(arr).mean(axis=(0, 2)) if arr.ndim == 3 else np.abs(arr).mean(axis=0)
            shap_df = (
                pd.DataFrame({"feature": tx_names, "mean_abs_shap": mean_abs})
                .sort_values("mean_abs_shap", ascending=False)
                .head(15)
                .sort_values("mean_abs_shap", ascending=True)
            )
            fig, ax = plt.subplots(figsize=(9.5, 5.5))
            ax.barh(shap_df["feature"], shap_df["mean_abs_shap"], color="#2E8B57")
            ax.set_title(f"{best_model_name} — SHAP Ortalama |Katkı| (İlk 15)")
            ax.set_xlabel("Ortalama |SHAP Değeri|")
            plt.tight_layout()
            plt.savefig(FIG_DIR / "09_shap_importance.png")
            plt.close("all")
    except Exception as exc:
        print(f"SHAP hesaplaması atlandı ({exc}).")
else:
    print("SHAP kurulu değil; permütasyon önemi sonuçları üretildi.")

# 9.3 Antibiyotik Karıştırıcı (Confounder) Analizi
conf_rows = []
for abx_val, grp_label in [(0, "Antibiyotik Yok"), (1, "Yakın Tarihli Antibiyotik")]:
    mask = abx_test == abx_val
    conf_rows.append(
        {
            "Alt_Grup": grp_label,
            "Test_Ornek": int(mask.sum()),
            "Accuracy": accuracy_score(y_test[mask], y_pred[mask]),
            "Macro_F1": f1_score(y_test[mask], y_pred[mask], average="macro", zero_division=0),
            "Hata_Orani_%": (y_test[mask] != y_pred[mask]).mean() * 100,
        }
    )
conf_df = pd.DataFrame(conf_rows)
conf_df.to_csv(OUTPUT_DIR / "antibiotic_confounder_analysis.csv", index=False)
print("\n=== Antibiyotik Kullanımına Göre Test Performansı ===")
print(conf_df.round(4))

fig, ax = plt.subplots(figsize=(7.5, 4.0))
x_pos = np.arange(len(conf_df))
w = 0.34
ax.bar(x_pos - w / 2, conf_df["Accuracy"], w, label="Accuracy", color="#2C7BB6")
ax.bar(x_pos + w / 2, conf_df["Macro_F1"], w, label="Macro F1", color="#D95F02")
for i, r in conf_df.iterrows():
    ax.text(i - w / 2, r["Accuracy"] + 0.015, f"{r['Accuracy']:.3f}", ha="center", fontsize=9)
    ax.text(i + w / 2, r["Macro_F1"] + 0.015, f"{r['Macro_F1']:.3f}", ha="center", fontsize=9)
ax.set_xticks(x_pos)
ax.set_xticklabels(conf_df["Alt_Grup"])
ax.set_ylim(0, 1.12)
ax.set_title("Confounder Analizi: Antibiyotik Kullanımının Model Performansına Etkisi")
ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "10_antibiotic_confounder_analysis.png")
plt.close("all")


# --- Bölüm 9 (mb-19-infer) ---

def predict_microbiome_sample(taxa_weights: dict, age: float = 38.0, bmi: float = 23.5, antibiotic_recent: int = 0, diet_fiber_score: float = 6.0) -> dict:
    """Yeni bir mikrobiyom takson profili için hastalık sınıfı olasılıklarını tahmin eder."""
    row = {t: 0.0 for t in ALL_TAXA}
    row.update({k: float(v) for k, v in taxa_weights.items() if k in row})
    total = sum(row.values())
    if total <= 0:
        raise ValueError("En az bir takson bolluğu > 0 olmalıdır.")
    for t in ALL_TAXA:
        row[t] = row[t] / total
    row.update(
        {
            "age": float(age),
            "bmi": float(bmi),
            "antibiotic_recent": int(antibiotic_recent),
            "diet_fiber_score": float(diet_fiber_score),
        }
    )
    sample_df = add_ecological_features(pd.DataFrame([row]))[FEATURE_COLUMNS]
    probs = best_model.predict_proba(sample_df)[0]
    pred_idx = int(np.argmax(probs))
    return {
        "tahmin": CLASS_LABELS[pred_idx],
        "olasiliklar": {CLASS_LABELS[i]: round(float(probs[i]), 3) for i in range(3)},
        "shannon_entropy": round(float(sample_df["shannon_entropy"].iloc[0]), 3),
        "dysbiosis_index": round(float(sample_df["dysbiosis_index"].iloc[0]), 3),
    }


demo_profiles = {
    "Örnek 1 — Yüksek Lifli Sağlıklı Profil": dict(
        taxa_weights={
            "faecalibacterium_prausnitzii": 0.22,
            "roseburia_intestinalis": 0.12,
            "eubacterium_rectale": 0.11,
            "akkermansia_muciniphila": 0.10,
            "bifidobacterium_longum": 0.08,
            "bacteroides_thetaiotaomicron": 0.12,
            "bacteroides_vulgatus": 0.13,
            "blautia_obeum": 0.06,
            "prevotella_copri": 0.04,
            "escherichia_shigella": 0.02,
        },
        age=32, bmi=22.4, antibiotic_recent=0, diet_fiber_score=8.2,
    ),
    "Örnek 2 — Patobiyont Baskın IBD Adayı": dict(
        taxa_weights={
            "faecalibacterium_prausnitzii": 0.03,
            "roseburia_intestinalis": 0.02,
            "bacteroides_vulgatus": 0.11,
            "escherichia_shigella": 0.24,
            "fusobacterium_nucleatum": 0.14,
            "klebsiella_pneumoniae": 0.16,
            "ruminococcus_gnavus": 0.17,
            "veillonella_parvula": 0.11,
            "clostridioides_difficile": 0.02,
        },
        age=36, bmi=21.0, antibiotic_recent=1, diet_fiber_score=3.5,
    ),
    "Örnek 3 — Düşük Akkermansia / Yüksek VKİ Profili": dict(
        taxa_weights={
            "faecalibacterium_prausnitzii": 0.10,
            "roseburia_intestinalis": 0.07,
            "akkermansia_muciniphila": 0.01,
            "blautia_obeum": 0.18,
            "prevotella_copri": 0.17,
            "ruminococcus_bromii": 0.14,
            "bacteroides_vulgatus": 0.13,
            "ruminococcus_gnavus": 0.10,
            "escherichia_shigella": 0.06,
            "bacteroides_thetaiotaomicron": 0.04,
        },
        age=49, bmi=33.5, antibiotic_recent=0, diet_fiber_score=3.2,
    ),
}

for title, kwargs in demo_profiles.items():
    res = predict_microbiome_sample(**kwargs)
    print(f"\n--- {title} ---")
    print(f"Tahmin         : {res['tahmin']}")
    print(f"Olasılıklar    : {res['olasiliklar']}")
    print(f"Shannon / Disb.: {res['shannon_entropy']} / {res['dysbiosis_index']}")

summary = {
    "dataset": "sentetik_gut_microbiome_kohortu",
    "n_samples": int(len(df)),
    "n_taxa": int(len(ALL_TAXA)),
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
    "top_5_features_by_permutation": perm_df.head(5)[["feature", "importance_mean"]].to_dict(orient="records"),
}
with open(OUTPUT_DIR / "metrics_summary.json", "w", encoding="utf-8") as fh:
    json.dump(summary, fh, ensure_ascii=False, indent=2)

print("\n[Uyarı] Bu sonuçlar sentetik eğitim verisiyle üretilmiştir; klinik karar için kullanılamaz.")
print("Kaydedilen dosyalar:", len(list(OUTPUT_DIR.rglob("*"))))
