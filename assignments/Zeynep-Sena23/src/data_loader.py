"""UCI Mushroom veri setini indirme, temizleme ve eğitim/test ayırma modülü."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATASET_ID = 73
TARGET_COL = "poisonous"
STALK_ROOT_COL = "stalk-root"
ODOR_COL = "odor"
MISSING_CATEGORY = "missing"
TEST_SIZE = 0.2
RANDOM_STATE = 42


@dataclass(frozen=True)
class DatasetBundle:
    """Eğitim, test ve veri seti özet istatistiklerini taşır."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    total_rows: int
    total_features: int
    class_counts: dict[str, int]
    train_class_counts: dict[str, int]
    test_class_counts: dict[str, int]
    missing_counts_before: dict[str, int]
    stalk_root_missing_count: int
    stalk_root_counts_before: dict[str, int]
    stalk_root_counts_after: dict[str, int]
    constant_columns: list[str]
    test_size: float
    random_state: int


def download_mushroom_dataset(csv_path: Path) -> pd.DataFrame:
    """UCI Mushroom veri setini (id=73) ucimlrepo ile indirip CSV olarak kaydeder."""
    from ucimlrepo import fetch_ucirepo

    mushroom = fetch_ucirepo(id=DATASET_ID)
    features = mushroom.data.features.copy()
    targets = mushroom.data.targets.copy()

    if TARGET_COL not in targets.columns:
        raise ValueError(
            f"Expected target column '{TARGET_COL}' not found. Available: {list(targets.columns)}"
        )

    df = pd.concat([features, targets[[TARGET_COL]]], axis=1)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False, encoding="utf-8")
    return df


def load_raw_dataset(csv_path: Path, force_download: bool = False) -> tuple[pd.DataFrame, str]:
    """Yerel CSV varsa okur; yoksa veya force_download=True ise ucimlrepo ile indirir."""
    if csv_path.exists() and not force_download:
        df = pd.read_csv(csv_path, encoding="utf-8", keep_default_na=True)
        return df, f"Loaded local CSV ({csv_path.name})"

    df = download_mushroom_dataset(csv_path)
    return df, f"Downloaded via ucimlrepo (id={DATASET_ID}) and saved to {csv_path.name}"


def prepare_data(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> DatasetBundle:
    """Eksik stalk-root değerlerini 'missing' yapar ve veriyi katmanlı (%80/%20) böler."""
    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not found in dataset.")
    if STALK_ROOT_COL not in df.columns:
        raise ValueError(f"Column '{STALK_ROOT_COL}' not found in dataset.")
    if ODOR_COL not in df.columns:
        raise ValueError(f"Column '{ODOR_COL}' not found in dataset.")

    X = df.drop(columns=[TARGET_COL]).copy()
    y = df[TARGET_COL].astype(str).str.strip()

    # Eksik değer istatistiklerini doldurma öncesinde kaydet (hem NaN hem '?' kontrol edilir)
    missing_counts_before: dict[str, int] = {}
    for col in X.columns:
        series = X[col]
        is_missing = series.isna() | (series.astype(str).str.strip() == "?")
        count = int(is_missing.sum())
        if count > 0:
            missing_counts_before[col] = count

    raw_stalk_root = X[STALK_ROOT_COL].copy()
    stalk_root_is_missing = raw_stalk_root.isna() | (
        raw_stalk_root.astype(str).str.strip() == "?"
    )
    stalk_root_missing_count = int(stalk_root_is_missing.sum())
    stalk_root_counts_before = {
        ("NaN" if pd.isna(k) else str(k)): int(v)
        for k, v in raw_stalk_root.value_counts(dropna=False).items()
    }

    # Eksik stalk-root değerlerini 'missing' kategorisine ata
    cleaned_stalk_root = raw_stalk_root.astype(object)
    cleaned_stalk_root[stalk_root_is_missing] = MISSING_CATEGORY
    X[STALK_ROOT_COL] = cleaned_stalk_root.astype(str).str.strip()

    # Tüm özellik sütunlarını tutarlı metin kategorilerine dönüştür
    for col in X.columns:
        if X[col].isna().any():
            raise ValueError(
                f"Unfilled missing values remain in column '{col}': {int(X[col].isna().sum())}"
            )
        X[col] = X[col].astype(str).str.strip()

    stalk_root_counts_after = {
        str(k): int(v) for k, v in X[STALK_ROOT_COL].value_counts(dropna=False).items()
    }

    constant_columns = [col for col in X.columns if X[col].nunique(dropna=False) <= 1]

    class_counts = {str(k): int(v) for k, v in y.value_counts().sort_index().items()}

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    train_class_counts = {str(k): int(v) for k, v in y_train.value_counts().sort_index().items()}
    test_class_counts = {str(k): int(v) for k, v in y_test.value_counts().sort_index().items()}

    return DatasetBundle(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        total_rows=int(len(df)),
        total_features=int(X.shape[1]),
        class_counts=class_counts,
        train_class_counts=train_class_counts,
        test_class_counts=test_class_counts,
        missing_counts_before=missing_counts_before,
        stalk_root_missing_count=stalk_root_missing_count,
        stalk_root_counts_before=stalk_root_counts_before,
        stalk_root_counts_after=stalk_root_counts_after,
        constant_columns=constant_columns,
        test_size=test_size,
        random_state=random_state,
    )
