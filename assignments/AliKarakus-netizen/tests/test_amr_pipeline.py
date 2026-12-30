"""Antibiyotik Direnci (AMR) Projesi — Doğrulama ve Duman Testleri.

Çalıştırma (assignments/AliKarakus-netizen/ klasöründe):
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
DATA_PATH = BASE_DIR / "data" / "amr_ecoli_cohort.csv"
NOTEBOOK_PATH = BASE_DIR / "amr_resistance_prediction.ipynb"
SCRIPT_PATH = BASE_DIR / "amr_resistance_prediction.py"
REQUIREMENTS_PATH = BASE_DIR / "requirements.txt"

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
TARGET_COLUMNS = [
    "res_beta_lactam",
    "res_fluoroquinolone",
    "res_aminoglycoside",
    "res_tetracycline",
    "n_resistant_classes",
    "amr_profile",
]
VALID_SOURCES = {"Klinik_Hastane", "Klinik_Ayaktan", "Cevre_Su", "Gida_Hayvan"}
EXPECTED_COLUMNS = (
    ["isolate_id", "isolation_source", "gc_content", "plasmid_count", "integron_detected"]
    + AMR_GENES
    + DECOY_GENES
    + TARGET_COLUMNS
)


def _load_rows():
    with open(DATA_PATH, mode="r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


class TestDatasetIntegrity(unittest.TestCase):
    """data/amr_ecoli_cohort.csv dosyasının şema ve biyolojik tutarlılık testleri."""

    def setUp(self):
        self.assertTrue(DATA_PATH.exists(), f"Veri dosyası eksik: {DATA_PATH}")
        self.rows = _load_rows()

    def test_row_count_and_columns(self):
        self.assertEqual(len(self.rows), 1500)
        self.assertEqual(list(self.rows[0].keys()), EXPECTED_COLUMNS)

    def test_unique_ids_and_no_missing_values(self):
        ids = [r["isolate_id"] for r in self.rows]
        self.assertEqual(len(ids), len(set(ids)))
        for row in self.rows:
            for col, val in row.items():
                self.assertNotEqual(val.strip(), "", f"Boş hücre: {row['isolate_id']}.{col}")

    def test_value_ranges_and_categories(self):
        binary_cols = ["integron_detected"] + AMR_GENES + DECOY_GENES + TARGET_COLUMNS[:4]
        for row in self.rows:
            self.assertIn(row["isolation_source"], VALID_SOURCES)
            gc = float(row["gc_content"])
            self.assertGreaterEqual(gc, 48.5)
            self.assertLessEqual(gc, 53.2)
            plas = int(row["plasmid_count"])
            self.assertGreaterEqual(plas, 0)
            self.assertLessEqual(plas, 6)
            for col in binary_cols:
                self.assertIn(row[col], {"0", "1"})

    def test_label_consistency_and_class_presence(self):
        counts = {0: 0, 1: 0, 2: 0}
        for row in self.rows:
            n_res = (
                int(row["res_beta_lactam"])
                + int(row["res_fluoroquinolone"])
                + int(row["res_aminoglycoside"])
                + int(row["res_tetracycline"])
            )
            self.assertEqual(n_res, int(row["n_resistant_classes"]))
            expected_profile = 0 if n_res == 0 else (1 if n_res <= 2 else 2)
            prof = int(row["amr_profile"])
            self.assertEqual(prof, expected_profile)
            counts[prof] += 1
        # Her sınıf (S, SR, MDR) anlamlı sayıda örnek içermeli
        for cls_id, cnt in counts.items():
            self.assertGreater(cnt, 50, f"Sınıf {cls_id} çok az örnek içeriyor: {cnt}")


class TestProjectArtifacts(unittest.TestCase):
    """Notebook, Python betiği ve requirements.txt yapısal doğrulama testleri."""

    def test_required_files_exist(self):
        for p in (NOTEBOOK_PATH, SCRIPT_PATH, REQUIREMENTS_PATH, DATA_PATH):
            self.assertTrue(p.exists(), f"Beklenen dosya bulunamadı: {p.name}")

    def test_notebook_json_and_cells(self):
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertGreaterEqual(len(nb.get("cells", [])), 20)
        cell_types = {c["cell_type"] for c in nb["cells"]}
        self.assertEqual(cell_types, {"markdown", "code"})

    def test_script_python_syntax(self):
        source = SCRIPT_PATH.read_text(encoding="utf-8")
        ast.parse(source)  # Söz dizimi hatası varsa SyntaxError fırlatır

    def test_no_target_leakage_in_feature_columns(self):
        source = SCRIPT_PATH.read_text(encoding="utf-8")
        tree = ast.parse(source)
        numeric_list = None
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "NUMERIC_FEATURES":
                        # Yalnızca doğrudan yazılan string sabitlerini kontrol et
                        numeric_list = [
                            elt.value
                            for elt in ast.walk(node.value)
                            if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                        ]
        self.assertIsNotNone(numeric_list, "NUMERIC_FEATURES tanımı bulunamadı")
        for forbidden in TARGET_COLUMNS + ["isolate_id"]:
            self.assertNotIn(forbidden, numeric_list, f"Veri sızıntısı riski: {forbidden}")


class TestEndToEndPipelineSmoke(unittest.TestCase):
    """scikit-learn kuruluysa küçük bir sızıntısız eğitim/tahmin duman testi."""

    def test_pipeline_fit_and_predict_probabilities(self):
        try:
            import numpy as np
            import pandas as pd
            from sklearn.compose import ColumnTransformer
            from sklearn.linear_model import LogisticRegression
            from sklearn.metrics import f1_score
            from sklearn.model_selection import train_test_split
            from sklearn.pipeline import Pipeline
            from sklearn.preprocessing import OneHotEncoder, StandardScaler
        except ImportError as exc:
            self.skipTest(f"Opsiyonel ML bağımlılığı kurulu değil: {exc}")

        df = pd.read_csv(DATA_PATH)
        df["beta_lactamase_count"] = (
            df["bla_tem"] + df["bla_ctxm"] + df["bla_ndm"] + df["ampc_promoter"]
        )
        df["fq_target_mut_count"] = df["gyra_s83l"] + df["parc_s80i"]
        df["efflux_porin_score"] = (
            df["acrab_efflux"] + df["ompf_loss"] + df["mara_overexp"]
        )
        df["total_amr_gene_burden"] = df[AMR_GENES].sum(axis=1)
        df["mobile_risk_index"] = df["plasmid_count"] * (1 + df["integron_detected"])

        num_cols = (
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
        cat_cols = ["isolation_source"]
        X = df[num_cols + cat_cols]
        y = df["amr_profile"].values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, stratify=y, random_state=42
        )
        pipe = Pipeline(
            [
                (
                    "prep",
                    ColumnTransformer(
                        [
                            ("num", StandardScaler(), num_cols),
                            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
                        ]
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(max_iter=1500, class_weight="balanced", random_state=42),
                ),
            ]
        )
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)
        preds = pipe.predict(X_test)

        self.assertEqual(proba.shape, (len(X_test), 3))
        self.assertTrue(np.allclose(proba.sum(axis=1), 1.0, atol=1e-6))
        # Model rastgele tahminden (~0.33 Macro F1) belirgin şekilde iyi olmalı
        self.assertGreater(f1_score(y_test, preds, average="macro"), 0.55)


if __name__ == "__main__":
    unittest.main()
