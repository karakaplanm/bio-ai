"""HIrisPlex-S literatür tabanlı sentetik Adli DNA Fenotipleme (FDP) veri üreticisi.

Bu modül, adli genetikte yaygın olarak kullanılan 18 SNP'lik temsili bir
HIrisPlex-S paneli (göz, saç ve ten rengi belirteçleri) için popülasyon bazlı
sentetik genotip ve fenotip veri seti üretir.

Önemli Not:
    Üretilen veriler gerçek bireylere ait değildir. Alel frekansları ve
    genotip-fenotip etkileri, HIrisPlex-S (Walsh et al., 2017; Chaitanya et al.,
    2018) ve 1000 Genomes literatüründeki genel eğilimlerden esinlenerek
    eğitim ve model karşılaştırma amacıyla modellenmiştir.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

RANDOM_STATE = 42

# Paneldeki 18 temsili SNP: (rsID, gen, kromozom, efekt_aleli, referans_aleli, ana_özellik)
# Kodlama: 0 = 0 efekt aleli, 1 = heterozigot (1 efekt aleli), 2 = 2 efekt aleli
SNP_PANEL: List[Tuple[str, str, int, str, str, str]] = [
    # Göz rengi (IrisPlex çekirdek 6 SNP)
    ("rs12913832", "HERC2", 15, "G", "A", "eye"),
    ("rs1800407", "OCA2", 15, "T", "C", "eye"),
    ("rs12896399", "SLC24A4", 14, "T", "G", "eye"),
    ("rs16891982", "SLC45A2", 5, "G", "C", "eye_hair_skin"),
    ("rs1393350", "TYR", 11, "A", "G", "eye_hair"),
    ("rs12203592", "IRF4", 6, "T", "C", "eye_hair_skin"),
    # Saç rengi (ek HIrisPlex SNP'leri)
    ("rs1805007", "MC1R", 16, "T", "C", "hair"),
    ("rs1805008", "MC1R", 16, "T", "C", "hair"),
    ("rs1805005", "MC1R", 16, "T", "G", "hair"),
    ("rs11547464", "MC1R", 16, "A", "G", "hair"),
    ("rs12821256", "KITLG", 12, "C", "T", "hair"),
    ("rs28777", "SLC45A2", 5, "A", "C", "hair_skin"),
    # Ten rengi (ek HIrisPlex-S SNP'leri)
    ("rs1426654", "SLC24A5", 15, "A", "G", "skin"),
    ("rs1042602", "TYR", 11, "A", "C", "skin"),
    ("rs1800414", "OCA2", 15, "C", "T", "skin"),
    ("rs885479", "MC1R", 16, "A", "G", "skin_hair"),
    ("rs6119471", "ASIP", 20, "C", "G", "skin"),
    ("rs1126809", "TYR", 11, "A", "G", "skin_eye"),
]

SNP_COLUMNS: List[str] = [row[0] for row in SNP_PANEL]

# Popülasyon gruplarına göre yaklaşık efekt aleli frekansları (0.0 - 1.0)
POPULATION_ALLELE_FREQS: Dict[str, Dict[str, float]] = {
    "EUR": {
        "rs12913832": 0.65,
        "rs1800407": 0.11,
        "rs12896399": 0.42,
        "rs16891982": 0.94,
        "rs1393350": 0.25,
        "rs12203592": 0.17,
        "rs1805007": 0.10,
        "rs1805008": 0.08,
        "rs1805005": 0.13,
        "rs11547464": 0.02,
        "rs12821256": 0.15,
        "rs28777": 0.95,
        "rs1426654": 0.98,
        "rs1042602": 0.37,
        "rs1800414": 0.01,
        "rs885479": 0.05,
        "rs6119471": 0.02,
        "rs1126809": 0.28,
    },
    "AFR": {
        "rs12913832": 0.02,
        "rs1800407": 0.01,
        "rs12896399": 0.04,
        "rs16891982": 0.04,
        "rs1393350": 0.02,
        "rs12203592": 0.01,
        "rs1805007": 0.01,
        "rs1805008": 0.01,
        "rs1805005": 0.02,
        "rs11547464": 0.005,
        "rs12821256": 0.01,
        "rs28777": 0.08,
        "rs1426654": 0.08,
        "rs1042602": 0.02,
        "rs1800414": 0.005,
        "rs885479": 0.02,
        "rs6119471": 0.78,
        "rs1126809": 0.01,
    },
    "EAS": {
        "rs12913832": 0.01,
        "rs1800407": 0.01,
        "rs12896399": 0.14,
        "rs16891982": 0.03,
        "rs1393350": 0.02,
        "rs12203592": 0.01,
        "rs1805007": 0.01,
        "rs1805008": 0.01,
        "rs1805005": 0.01,
        "rs11547464": 0.005,
        "rs12821256": 0.01,
        "rs28777": 0.10,
        "rs1426654": 0.04,
        "rs1042602": 0.02,
        "rs1800414": 0.63,
        "rs885479": 0.62,
        "rs6119471": 0.06,
        "rs1126809": 0.01,
    },
    "SAS": {
        "rs12913832": 0.10,
        "rs1800407": 0.03,
        "rs12896399": 0.18,
        "rs16891982": 0.18,
        "rs1393350": 0.06,
        "rs12203592": 0.04,
        "rs1805007": 0.01,
        "rs1805008": 0.01,
        "rs1805005": 0.03,
        "rs11547464": 0.005,
        "rs12821256": 0.03,
        "rs28777": 0.45,
        "rs1426654": 0.68,
        "rs1042602": 0.14,
        "rs1800414": 0.04,
        "rs885479": 0.12,
        "rs6119471": 0.25,
        "rs1126809": 0.05,
    },
}

EYE_CLASSES = ["Brown", "Intermediate", "Blue"]
HAIR_CLASSES = ["Black", "Brown", "Blond", "Red"]
SKIN_CLASSES = ["Dark", "Intermediate", "Light"]


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)


def _sample_categories(probs: np.ndarray, labels: List[str], rng: np.random.Generator) -> np.ndarray:
    cdf = np.cumsum(probs, axis=1)
    u = rng.random((probs.shape[0], 1))
    idx = (u > cdf).sum(axis=1)
    idx = np.clip(idx, 0, len(labels) - 1)
    return np.array([labels[i] for i in idx])


def generate_snp_panel_table() -> pd.DataFrame:
    """SNP panel metadatasını DataFrame olarak döndürür."""
    return pd.DataFrame(
        SNP_PANEL,
        columns=["rs_id", "gene", "chromosome", "effect_allele", "ref_allele", "primary_trait"],
    )


def generate_synthetic_cohort(
    n_per_population: int = 750,
    missing_rate: float = 0.025,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Dengeli 4 popülasyonlu sentetik FDP veri seti üretir.

    Parameters
    ----------
    n_per_population : int
        Her popülasyon grubu için üretilecek birey sayısı (toplam = 4 * n).
    missing_rate : float
        Simüle edilen allelik dropout / eksik SNP oranı.
    random_state : int
        Tekrarlanabilirlik tohumu.
    """
    rng = np.random.default_rng(random_state)
    frames: List[pd.DataFrame] = []

    for pop, freqs in POPULATION_ALLELE_FREQS.items():
        data: Dict[str, np.ndarray] = {"ancestry": np.repeat(pop, n_per_population)}
        for snp in SNP_COLUMNS:
            p = freqs[snp]
            # Hardy-Weinberg dengesi varsayımıyla diploid genotip (0, 1, 2)
            data[snp] = rng.binomial(2, p, size=n_per_population)
        frames.append(pd.DataFrame(data))

    df = pd.concat(frames, ignore_index=True)

    # Genotip etkileşimlerini içeren biyolojik olarak anlamlı olasılık modelleri
    herc2 = df["rs12913832"].to_numpy()
    oca2_eye = df["rs1800407"].to_numpy()
    slc24a4 = df["rs12896399"].to_numpy()
    slc45a2_eye = df["rs16891982"].to_numpy()
    tyr_eye = df["rs1393350"].to_numpy()
    irf4 = df["rs12203592"].to_numpy()

    mc1r_r1 = df["rs1805007"].to_numpy()
    mc1r_r2 = df["rs1805008"].to_numpy()
    mc1r_r3 = df["rs11547464"].to_numpy()
    mc1r_v = df["rs1805005"].to_numpy()
    mc1r_load = mc1r_r1 + mc1r_r2 + mc1r_r3  # majör kızıl saç varyant yükü
    kitlg = df["rs12821256"].to_numpy()
    slc45a2_hair = df["rs28777"].to_numpy()

    slc24a5 = df["rs1426654"].to_numpy()
    tyr_skin = df["rs1042602"].to_numpy()
    oca2_eas = df["rs1800414"].to_numpy()
    mc1r_skin = df["rs885479"].to_numpy()
    asip = df["rs6119471"].to_numpy()
    tyr_pale = df["rs1126809"].to_numpy()

    # 1) Göz rengi: HERC2 homozigot G/G (2) mavi/açık göz olasılığını güçlü şekilde artırır
    herc2_gg = (herc2 == 2).astype(float)
    herc2_ag = (herc2 == 1).astype(float)
    eye_logit_brown = 3.2 - 2.9 * herc2_gg - 0.9 * herc2_ag - 0.45 * slc45a2_eye - 0.35 * oca2_eye
    eye_logit_inter = (
        0.5
        + 1.3 * herc2_ag
        + 0.7 * herc2_gg
        + 0.9 * oca2_eye
        + 0.45 * slc24a4
        + 0.35 * tyr_eye
        + 0.25 * irf4
    )
    eye_logit_blue = (
        -2.2
        + 3.9 * herc2_gg
        + 0.6 * slc24a4
        + 0.55 * slc45a2_eye
        + 0.5 * tyr_eye
        + 0.45 * irf4
        + 0.2 * oca2_eye
    )
    eye_probs = _softmax(np.column_stack([eye_logit_brown, eye_logit_inter, eye_logit_blue]))
    df["eye_color"] = _sample_categories(eye_probs, EYE_CLASSES, rng)

    # 2) Saç rengi: MC1R resesif etkisi (load >= 2 -> kızıl saç); KITLG + SLC45A2 -> sarı/açık
    mc1r_two_plus = (mc1r_load >= 2).astype(float)
    mc1r_one = (mc1r_load == 1).astype(float)
    hair_logit_black = 2.6 - 1.4 * slc45a2_hair - 0.7 * herc2_gg - 0.8 * kitlg - 1.0 * mc1r_two_plus
    hair_logit_brown = (
        0.9
        + 0.8 * slc45a2_hair
        + 0.35 * slc45a2_eye
        + 0.4 * irf4
        + 0.25 * mc1r_one
        - 0.6 * mc1r_two_plus
    )
    hair_logit_blond = (
        -2.5
        + 1.35 * kitlg
        + 0.95 * slc45a2_hair
        + 0.85 * herc2_gg
        + 0.45 * tyr_eye
        + 0.25 * slc24a4
        - 0.8 * mc1r_two_plus
    )
    hair_logit_red = (
        -4.2
        + 4.6 * mc1r_two_plus
        + 1.8 * mc1r_one
        + 0.75 * mc1r_v
        + 0.55 * irf4
        + 0.35 * tyr_pale
    )
    hair_probs = _softmax(
        np.column_stack([hair_logit_black, hair_logit_brown, hair_logit_blond, hair_logit_red])
    )
    df["hair_color"] = _sample_categories(hair_probs, HAIR_CLASSES, rng)

    # 3) Ten rengi: SLC24A5 + SLC45A2 + ASIP + OCA2 (Doğu Asya varyantı)
    skin_logit_dark = 2.5 + 1.5 * asip - 1.65 * slc24a5 - 1.0 * slc45a2_hair - 0.9 * oca2_eas
    skin_logit_inter = (
        0.6
        + 0.7 * slc24a5
        + 0.85 * oca2_eas
        + 0.55 * mc1r_skin
        + 0.35 * tyr_skin
        - 0.55 * asip
    )
    skin_logit_light = (
        -2.6
        + 1.75 * slc24a5
        + 1.25 * slc45a2_hair
        + 0.85 * tyr_skin
        + 0.7 * tyr_pale
        + 0.55 * irf4
        + 0.55 * oca2_eas
        + 0.35 * mc1r_skin
        - 1.3 * asip
    )
    skin_probs = _softmax(np.column_stack([skin_logit_dark, skin_logit_inter, skin_logit_light]))
    df["skin_color"] = _sample_categories(skin_probs, SKIN_CLASSES, rng)

    # Simüle edilmiş küçük miktarda biyolojik gürültü ve allelik dropout (eksik veri)
    df.insert(0, "sample_id", [f"FDP_{i:04d}" for i in range(1, len(df) + 1)])

    # İsteğe bağlı eksik SNP değerleri (adli DNA degradasyonu simülasyonu)
    if missing_rate > 0:
        snp_values = df[SNP_COLUMNS].to_numpy(dtype=float)
        mask = rng.random(snp_values.shape) < missing_rate
        snp_values[mask] = np.nan
        df[SNP_COLUMNS] = snp_values

    return df


def save_dataset(output_dir: str | Path | None = None) -> Tuple[Path, Path]:
    """Sentetik kohortu ve SNP panel metadata tablosunu CSV olarak kaydeder."""
    base_dir = Path(output_dir) if output_dir else Path(__file__).parent / "data"
    base_dir.mkdir(parents=True, exist_ok=True)

    cohort_path = base_dir / "fdp_synthetic_cohort.csv"
    panel_path = base_dir / "hirisplex_s_panel.csv"

    cohort_df = generate_synthetic_cohort()
    panel_df = generate_snp_panel_table()

    cohort_df.to_csv(cohort_path, index=False)
    panel_df.to_csv(panel_path, index=False)
    return cohort_path, panel_path


if __name__ == "__main__":
    cohort_file, panel_file = save_dataset()
    print(f"Veri seti oluşturuldu: {cohort_file}")
    print(f"SNP panel bilgisi kaydedildi: {panel_file}")
