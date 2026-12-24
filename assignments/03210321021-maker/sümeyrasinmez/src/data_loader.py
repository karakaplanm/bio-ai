"""Data loading and integrity checks for the Doench et al. (2016) Azimuth dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

VALID_BASES = set("ACGT")
EXPECTED_COLUMNS = [
    "30mer",
    "Target gene",
    "Percent Peptide",
    "Amino Acid Cut position",
    "score_drug_gene_rank",
    "score_drug_gene_threshold",
    "drug",
    "predictions",
]


def load_azimuth_dataset(csv_path: str | Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the Doench 2016 FC+RES CSV and return (clean_df, quality_report).

    Notes
    -----
    - Does NOT drop columns destructively.
    - The ``predictions`` column contains published Azimuth predictions and is
      strictly reserved as an external reference benchmark (never used as an
      input feature).
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")

    df = pd.read_csv(path)
    if "Unnamed: 0" in df.columns:
        df = df.rename(columns={"Unnamed: 0": "row_id"})

    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns: {missing_cols}")

    raw_rows = len(df)
    null_counts = {k: int(v) for k, v in df[EXPECTED_COLUMNS].isna().sum().items()}

    # Sequence validation
    df["30mer"] = df["30mer"].astype(str).str.strip().str.upper()
    valid_len = df["30mer"].str.len() == 30
    valid_chars = df["30mer"].map(lambda s: set(s).issubset(VALID_BASES))
    valid_seq_mask = valid_len & valid_chars

    # Target validation
    target_present = df["score_drug_gene_rank"].notna() & df["score_drug_gene_threshold"].notna()
    keep_mask = valid_seq_mask & target_present

    clean_df = df.loc[keep_mask].copy().reset_index(drop=True)
    clean_df["score_drug_gene_threshold"] = clean_df["score_drug_gene_threshold"].astype(int)

    # Duplicate checks (informational — same sgRNA can be assayed under different conditions)
    dup_seq_rows = int(clean_df["30mer"].duplicated(keep=False).sum())
    dup_seq_unique = int(clean_df.loc[clean_df["30mer"].duplicated(keep=False), "30mer"].nunique())
    unique_seqs = int(clean_df["30mer"].nunique())
    dup_seq_drug = int(clean_df.duplicated(subset=["30mer", "drug"], keep=False).sum())

    # Check PAM compliance (positions 25-26, 0-indexed, in 30-mer should be GG for SpCas9)
    pam_series = clean_df["30mer"].str.slice(24, 27)
    ngg_fraction = float(pam_series.str.endswith("GG").mean())

    # Check gene-sharing across duplicate sequences
    seq_gene_counts = clean_df.groupby("30mer")["Target gene"].nunique()
    cross_gene_seqs = int((seq_gene_counts > 1).sum())

    report: dict[str, Any] = {
        "raw_rows": raw_rows,
        "kept_rows": len(clean_df),
        "dropped_invalid_rows": int((~keep_mask).sum()),
        "invalid_length_rows": int((~valid_len).sum()),
        "invalid_char_rows": int((~valid_chars).sum()),
        "null_counts_raw": null_counts,
        "unique_30mers": unique_seqs,
        "duplicate_30mer_rows": dup_seq_rows,
        "duplicate_30mer_unique": dup_seq_unique,
        "duplicate_30mer_drug_rows": dup_seq_drug,
        "cross_gene_duplicate_30mers": cross_gene_seqs,
        "n_genes": int(clean_df["Target gene"].nunique()),
        "genes": sorted(clean_df["Target gene"].unique().tolist()),
        "n_drugs": int(clean_df["drug"].nunique()),
        "drug_counts": {str(k): int(v) for k, v in clean_df["drug"].value_counts().items()},
        "ngg_pam_fraction": ngg_fraction,
        "pam_top5": {str(k): int(v) for k, v in pam_series.value_counts().head(5).items()},
        "target_mean": float(clean_df["score_drug_gene_rank"].mean()),
        "target_std": float(clean_df["score_drug_gene_rank"].std()),
        "target_min": float(clean_df["score_drug_gene_rank"].min()),
        "target_max": float(clean_df["score_drug_gene_rank"].max()),
        "positive_class_rate": float(clean_df["score_drug_gene_threshold"].mean()),
    }
    return clean_df, report
