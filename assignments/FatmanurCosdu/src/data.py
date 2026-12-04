"""Veri yükleme."""
import numpy as np
import pandas as pd


def load(path):
    """CuMiDa CSV'sini oku. `samples` özellik değildir, `type` hedeftir."""
    df = pd.read_csv(path)
    y = df["type"].to_numpy()
    X = df.drop(columns=["samples", "type"])
    return X.to_numpy(dtype=np.float32), y, X.columns.to_numpy(), df["samples"].to_numpy()


def short_names(classes):
    """Grafiklerde okunabilir kısa sınıf adları."""
    return [c.replace("B-CELL_ALL_", "").replace("B-CELL_ALL", "B-ALL(other)") for c in classes]
