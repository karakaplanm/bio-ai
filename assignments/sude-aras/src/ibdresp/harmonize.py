from __future__ import annotations
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from ibdresp.download import fetch_series_matrix, fetch_platform_annotation


def collapse_probes_highest_mean(expr_df: pd.DataFrame, probe_to_sym: dict[str, str]) -> pd.DataFrame:
    """Log2-transform if needed and collapse multiple probes per HGNC symbol using highest mean expression."""
    df = expr_df.copy()
    df.index = df.index.astype(str).str.strip()
    df = df[df.index.isin(probe_to_sym)].copy()
    if df.values.max() > 100:
        df = np.log2(df.clip(lower=1.0))
    df["symbol"] = df.index.map(probe_to_sym)
    df["mean_expr"] = df.drop(columns=["symbol"]).mean(axis=1)
    return (
        df.sort_values("mean_expr", ascending=False)
        .drop_duplicates("symbol")
        .drop(columns=["mean_expr"])
        .set_index("symbol")
    )


def run_step01_harmonization(root_dir: Path) -> pd.DataFrame:
    """Execute full Step 01 data ingestion, filtering, overlap audit, and cross-platform harmonization."""
    cfg = yaml.safe_load((root_dir / "config" / "cohorts.yaml").read_text(encoding="utf-8"))
    raw_dir = root_dir / "data" / "raw"
    proc_dir = root_dir / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    maps = {gpl: fetch_platform_annotation(gpl, raw_dir) for gpl in ["GPL570", "GPL13158", "GPL6244"]}
    consort_rows = []

    m1, e1 = fetch_series_matrix("GSE16879", raw_dir)
    n_tot_1 = len(m1)
    s1 = m1[m1["before_or_after_first_infliximab_treatment"] == "Before first infliximab treatment"].copy()
    s1["cohort"], s1["drug"] = "GSE16879_IFX", "Infliximab"
    s1["y"] = (s1["response_to_infliximab"] == "Yes").astype(int)
    s1["subtype"] = s1["disease"] + "_" + s1["tissue"]
    consort_rows.append({"Cohort": "GSE16879_IFX", "Total_GEO": n_tot_1, "Baseline_Active": len(s1), "Unique_Patients": s1["title"].nunique(), "Responders": int(s1["y"].sum()), "Non_Responders": int((1 - s1["y"]).sum())})

    m2, e2 = fetch_series_matrix("GSE23597", raw_dir)
    n_tot_2 = len(m2)
    s2_base = m2[m2["time"] == "W0"].copy()
    s2 = s2_base[s2_base["dose"] != "placebo"].copy()
    s2["cohort"], s2["drug"] = "GSE23597_IFX", "Infliximab"
    s2["y"] = (s2["wk8_response"] == "Yes").astype(int)
    s2["subtype"] = "UC_Colon_" + s2["dose"]
    consort_rows.append({"Cohort": "GSE23597_IFX", "Total_GEO": n_tot_2, "Baseline_Active": len(s2), "Unique_Patients": s2["subject"].nunique(), "Responders": int(s2["y"].sum()), "Non_Responders": int((1 - s2["y"]).sum())})

    m3, e3 = fetch_series_matrix("GSE92415", raw_dir)
    n_tot_3 = len(m3)
    s3 = m3[(m3["visit"] == "Week 0") & (m3["treatment"] == "golimumab")].copy()
    s3["cohort"], s3["drug"] = "GSE92415_GLM", "Golimumab"
    s3["y"] = (s3["wk6response"] == "Yes").astype(int)
    s3["subtype"] = "UC_Colon"
    consort_rows.append({"Cohort": "GSE92415_GLM", "Total_GEO": n_tot_3, "Baseline_Active": len(s3), "Unique_Patients": s3["subject"].nunique(), "Responders": int(s3["y"].sum()), "Non_Responders": int((1 - s3["y"]).sum())})

    m4, e4 = fetch_series_matrix("GSE73661", raw_dir)
    subj_col = [c for c in m4.columns if "individual" in c][0]
    w_col = [c for c in m4.columns if "week" in c][0]
    tx_col = [c for c in m4.columns if "induction" in c][0]
    mayo_col = [c for c in m4.columns if "mayo" in c][0]

    post4 = m4[~m4[w_col].astype(str).isin(["0", "W0", "w0"]) & (m4[tx_col] != "CO")].copy()
    post4["mayo_num"] = pd.to_numeric(post4[mayo_col], errors="coerce")
    heal_map = (post4.groupby(subj_col)["mayo_num"].min() <= 1).astype(int)

    overlap_gsms = set(s1["gsm"]) & set(m4["gsm"])
    overlap_titles = set(s1["title"]) & set(m4["title"])
    print(f"Leuven Overlap Audit (GSE16879 vs GSE73661): GSM overlap={len(overlap_gsms)}, Title overlap={len(overlap_titles)}")

    s4_base = m4[m4[w_col].astype(str).isin(["0", "W0", "w0"])].copy()
    for cohort_name, arms, drug_name in [
        ("GSE73661_IFX", ["IFX"], "Infliximab"),
        ("GSE73661_VDZ", ["vdz4w", "vdz_vdz4w", "vdz_vdz8w"], "Vedolizumab"),
    ]:
        sub = s4_base[s4_base[tx_col].isin(arms)].copy()
        sub["y"] = sub[subj_col].map(heal_map)
        sub = sub.dropna(subset=["y"]).copy()
        sub["y"] = sub["y"].astype(int)
        sub["cohort"], sub["drug"] = cohort_name, drug_name
        sub["subtype"] = "UC_Colon_" + sub[tx_col]
        consort_rows.append({"Cohort": cohort_name, "Total_GEO": len(m4[m4[tx_col].isin(arms)]), "Baseline_Active": len(sub), "Unique_Patients": sub[subj_col].nunique(), "Responders": int(sub["y"].sum()), "Non_Responders": int((1 - sub["y"]).sum())})
        if cohort_name == "GSE73661_IFX":
            s4_ifx = sub
        else:
            s4_vdz = sub

    cohorts_data = {
        "GSE16879_IFX": (s1, collapse_probes_highest_mean(e1[s1["gsm"]], maps["GPL570"])),
        "GSE23597_IFX": (s2, collapse_probes_highest_mean(e2[s2["gsm"]], maps["GPL570"])),
        "GSE92415_GLM": (s3, collapse_probes_highest_mean(e3[s3["gsm"]], maps["GPL13158"])),
        "GSE73661_IFX": (s4_ifx, collapse_probes_highest_mean(e4[s4_ifx["gsm"]], maps["GPL6244"])),
        "GSE73661_VDZ": (s4_vdz, collapse_probes_highest_mean(e4[s4_vdz["gsm"]], maps["GPL6244"])),
    }

    common_genes = sorted(set.intersection(*(set(g.index) for _, g in cohorts_data.values())))
    print(f"Common unambiguous HGNC genes across GPL570, GPL13158, GPL6244: {len(common_genes)}")

    meta_cols = ["gsm", "title", "platform", "cohort", "drug", "subtype", "y"]
    for cname, (meta_df, expr_df) in cohorts_data.items():
        meta_out = meta_df[meta_cols].set_index("gsm")
        expr_out = expr_df.loc[common_genes].T
        meta_out.to_csv(proc_dir / f"{cname}_meta.csv")
        expr_out.to_parquet(proc_dir / f"{cname}_expr.parquet")

    consort_df = pd.DataFrame(consort_rows)
    consort_df.to_csv(root_dir / "results" / "consort_sample_counts.csv", index=False)
    print("\n=== CONSORT SAMPLE SELECTION TABLE ===")
    print(consort_df.to_string(index=False))
    return consort_df


if __name__ == "__main__":
    run_step01_harmonization(Path(__file__).resolve().parents[2])


