"""Bağırsak Mikrobiyomu Hastalık Sınıflandırması — Doğrulama ve Duman Testleri.

Çalıştırma (assignments/berivancelebi/ klasöründe):
    python -m unittest discover -s tests -v
veya:
    pytest -v
"""

import ast
import csv
import json
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "gut_microbiome_cohort.csv"
NOTEBOOK_PATH = BASE_DIR / "gut_microbiome_classifier.ipynb"
SCRIPT_PATH = BASE_DIR / "gut_microbiome_classifier.py"
REQUIREMENTS_PATH = BASE_DIR / "requirements.txt"

ALL_TAXA = [
    "faecalibacterium_prausnitzii",
    "roseburia_intestinalis",
    "eubacterium_rectale",
    "akkermansia_muciniphila",
    "bifidobacterium_longum",
    "bacteroides_thetaiotaomicron",
    "bacteroides_vulgatus",
    "blautia_obeum",
    "prevotella_copri",
    "ruminococcus_bromii",
    "alistipes_putredinis",
    "parabacteroides_distasonis",
    "escherichia_shigella",
    "fusobacterium_nucleatum",
    "klebsiella_pneumoniae",
    "ruminococcus_gnavus",
    "veillonella_parvula",
    "clostridioides_difficile",
    "lactococcus_ctrl",
    "halomonas_ctrl",
]
EXPECTED_COLUMNS = (
    ["sample_id", "age", "bmi", "antibiotic_recent", "diet_fiber_score", "sequencing_depth"]
    + ALL_TAXA
    + ["status", "status_label"]
)
STATUS_MAP = {"0": "Saglikli", "1": "IBD", "2": "Obezite_Metabolik"}


def _load_rows():
    with open(DATA_PATH, mode="r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


class TestMicrobiomeDatasetIntegrity(unittest.TestCase):
    """Kompozisyonel mikrobiyom veri seti bütünlük testleri."""

    def setUp(self):
        self.assertTrue(DATA_PATH.exists(), f"Veri dosyası eksik: {DATA_PATH}")
        self.rows = _load_rows()

    def test_row_count_and_schema(self):
        self.assertEqual(len(self.rows), 1200)
        self.assertEqual(list(self.rows[0].keys()), EXPECTED_COLUMNS)

    def test_unique_ids_and_no_missing_values(self):
        ids = [r["sample_id"] for r in self.rows]
        self.assertEqual(len(ids), len(set(ids)))
        for row in self.rows:
            for col, val in row.items():
                self.assertNotEqual(val.strip(), "", f"Boş değer: {row['sample_id']}.{col}")

    def test_compositional_sum_to_one_invariant(self):
        for row in self.rows:
            vals = [float(row[t]) for t in ALL_TAXA]
            for v in vals:
                self.assertGreaterEqual(v, 0.0)
                self.assertLessEqual(v, 1.0)
            self.assertAlmostEqual(sum(vals), 1.0, places=4)

    def test_metadata_ranges_and_label_consistency(self):
        counts = {"0": 0, "1": 0, "2": 0}
        for row in self.rows:
            age = float(row["age"])
            bmi = float(row["bmi"])
            fiber = float(row["diet_fiber_score"])
            depth = int(row["sequencing_depth"])
            self.assertTrue(18.0 <= age <= 80.0)
            self.assertTrue(16.0 <= bmi <= 47.0)
            self.assertTrue(1.0 <= fiber <= 10.0)
            self.assertTrue(12000 <= depth <= 120000)
            self.assertIn(row["antibiotic_recent"], {"0", "1"})
            self.assertIn(row["status"], STATUS_MAP)
            self.assertEqual(row["status_label"], STATUS_MAP[row["status"]])
            counts[row["status"]] += 1
        for k, cnt in counts.items():
            self.assertGreater(cnt, 200, f"Sınıf {k} çok az örnek içeriyor: {cnt}")


class TestProjectArtifacts(unittest.TestCase):
    """Notebook, Python betiği ve sızıntısızlık kontrolleri."""

    def test_required_files_exist(self):
        for p in (NOTEBOOK_PATH, SCRIPT_PATH, REQUIREMENTS_PATH, DATA_PATH):
            self.assertTrue(p.exists(), f"Dosya eksik: {p.name}")

    def test_notebook_json_valid(self):
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertGreaterEqual(len(nb.get("cells", [])), 18)

    def test_script_syntax_valid(self):
        ast.parse(SCRIPT_PATH.read_text(encoding="utf-8"))

    def test_no_target_leakage_in_feature_columns(self):
        source = SCRIPT_PATH.read_text(encoding="utf-8")
        self.assertNotIn('"status_label"', source.split("FEATURE_COLUMNS =")[1].split("\n")[0])
        self.assertNotIn('"status"', source.split("FEATURE_COLUMNS =")[1].split("\n")[0])
        self.assertNotIn("sequencing_depth", source.split("FEATURE_COLUMNS =")[1].split("\n")[0])


class TestCLRAndPipelineSmoke(unittest.TestCase):
    """scikit-learn kuruluysa CLR dönüşümü ve uçtan uca eğitim duman testi."""

    def test_clr_and_logistic_smoke(self):
        try:
            import numpy as np
            import pandas as pd
            from sklearn.linear_model import LogisticRegression
            from sklearn.metrics import f1_score
            from sklearn.model_selection import train_test_split
            from sklearn.pipeline import Pipeline
            from sklearn.preprocessing import StandardScaler
        except ImportError as exc:
            self.skipTest(f"Opsiyonel ML bağımlılığı kurulu değil: {exc}")

        df = pd.read_csv(DATA_PATH)
        X = np.log(np.clip(df[ALL_TAXA].to_numpy(dtype=float), 0.0, None) + 1e-6)
        X = X - X.mean(axis=1, keepdims=True)
        # CLR satır toplamı matematiksel olarak 0 olmalıdır
        self.assertTrue(np.allclose(X.sum(axis=1), 0.0, atol=1e-9))

        y = df["status"].values
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=2026)
        pipe = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(max_iter=1500, random_state=2026))])
        pipe.fit(X_tr, y_tr)
        preds = pipe.predict(X_te)
        self.assertGreater(f1_score(y_te, preds, average="macro"), 0.65)


if __name__ == "__main__":
    unittest.main()
