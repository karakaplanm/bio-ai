from pathlib import Path
import numpy as np
import pandas as pd
from ibdresp.harmonize import collapse_probes_highest_mean
from ibdresp.qc import standardize_within_cohort

ROOT = Path(__file__).resolve().parents[1]

def test_probe_collapse_highest_mean():
    expr = pd.DataFrame({"S1": [2.0, 8.0, 5.0], "S2": [3.0, 9.0, 4.0]}, index=["P1", "P2", "P3"])
    mapping = {"P1": "OSM", "P2": "OSM", "P3": "IL13RA2"}
    out = collapse_probes_highest_mean(expr, mapping)
    assert list(out.index) == ["OSM", "IL13RA2"]
    assert np.isclose(out.loc["OSM", "S1"], 8.0)

def test_within_cohort_standardization_no_leakage():
    rng = np.random.RandomState(42)
    expr = pd.DataFrame(np.vstack([rng.normal(10, 2, (20, 5)), rng.normal(50, 10, (15, 5))]), columns=[f"G{i}" for i in range(5)])
    cohorts = pd.Series(["Train"] * 20 + ["External"] * 15, index=expr.index)
    z = standardize_within_cohort(expr, cohorts)
    expr_perturbed = expr.copy()
    expr_perturbed.iloc[20:] *= 100.0
    z_perturbed = standardize_within_cohort(expr_perturbed, cohorts)
    assert np.allclose(z.iloc[:20].values, z_perturbed.iloc[:20].values)

def test_outputs_and_consort_consistency():
    consort = pd.read_csv(ROOT / "results" / "consort_sample_counts.csv")
    assert consort["Baseline_Active"].sum() == 212
    assert (ROOT / "results" / "model_validation_metrics.csv").exists()
    assert (ROOT / "figures" / "fig1_qc_and_pca_batch.png").exists()
    assert (ROOT / "figures" / "fig2_roc_and_calibration.png").exists()
    assert (ROOT / "figures" / "fig3_stability_and_pathways.png").exists()
