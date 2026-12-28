"""Scan a target DNA sequence for SpCas9 (NGG PAM) sgRNA candidates and rank them.

Usage:
    python predict_candidates.py
    python predict_candidates.py --dna ATGCGT...
    python predict_candidates.py --fasta my_gene.fasta --top 10

Note: Fits lightweight scikit-learn models directly on the included Doench (2016)
training CSV so no forbidden binary model weight files (.pt/.h5/.onnx) are needed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.data_loader import load_azimuth_dataset
from src.features import build_features, max_homopolymer_run

COMP = str.maketrans("ACGT", "TGCA")


def revcomp(seq: str) -> str:
    return seq.translate(COMP)[::-1]


def find_30mer_candidates(dna_seq: str) -> list[dict]:
    """Find all 30-mer contexts [4-nt up | 20-nt spacer | NGG | 3-nt dn] on both strands."""
    seq = dna_seq.upper().replace("\n", "").replace(" ", "").strip()
    candidates: list[dict] = []

    for strand, s in [("+", seq), ("-", revcomp(seq))]:
        for i in range(0, len(s) - 29):
            mer30 = s[i : i + 30]
            if not set(mer30).issubset({"A", "C", "G", "T"}):
                continue
            if mer30[25:27] == "GG":
                spacer = mer30[4:24]
                pam = mer30[24:27]
                gc_pct = (spacer.count("G") + spacer.count("C")) / 20.0 * 100.0
                warnings = []
                if "TTTT" in spacer:
                    warnings.append("Pol-III_TTTT")
                if gc_pct < 35 or gc_pct > 75:
                    warnings.append("Extreme_GC")
                if max_homopolymer_run(spacer) >= 4:
                    warnings.append("Homopolymer>=4")
                candidates.append({
                    "strand": strand,
                    "start_pos": i if strand == "+" else len(seq) - (i + 30),
                    "spacer_20nt": spacer,
                    "pam": pam,
                    "30mer": mer30,
                    "gc_pct": round(gc_pct, 1),
                    "warnings": ", ".join(warnings) if warnings else "None",
                })
    return candidates


def fit_sequence_ensemble(data_path: Path):
    df, _ = load_azimuth_dataset(data_path)
    bundle = build_features(df)
    y = df["score_drug_gene_rank"].to_numpy(dtype=np.float64)

    ridge = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1500.0))])
    gbr = GradientBoostingRegressor(
        n_estimators=180,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=20,
        subsample=0.8,
        max_features="sqrt",
        random_state=42,
    )
    ridge.fit(bundle.X_seq_full, y)
    gbr.fit(bundle.X_seq_full, y)
    return ridge, gbr


def main() -> None:
    parser = argparse.ArgumentParser(description="Score SpCas9 sgRNA candidates from a DNA sequence.")
    parser.add_argument("--dna", type=str, default=None, help="Raw DNA sequence (at least 30 nt).")
    parser.add_argument("--fasta", type=str, default=None, help="Path to a FASTA file.")
    parser.add_argument("--top", type=int, default=10, help="Number of top sgRNAs to show.")
    args = parser.parse_args()

    if args.fasta:
        lines = Path(args.fasta).read_text(encoding="utf-8").splitlines()
        dna = "".join(ln.strip() for ln in lines if not ln.startswith(">"))
    elif args.dna:
        dna = args.dna
    else:
        # Short illustrative exon-like demo DNA sequence (120 nt)
        dna = (
            "ATGCCCGACCTGGAGCTGAAGATCGGCTTCGTGACCAAGCTGGAGCAGGCCAAGAAC"
            "CTGATCGTGGACCAGGGCAAGTTCCAGCACCGCGAGGGCAAGTACGTGAAGGCCATCGAGTGA"
        )
        print("No --dna/--fasta supplied; scoring built-in 120-nt demo sequence.\n")

    cands = find_30mer_candidates(dna)
    if not cands:
        print("No valid SpCas9 NGG 30-mer candidate sites found in the input sequence.")
        return

    cand_df = pd.DataFrame(cands)
    # Dummy peptide context columns so build_features returns X_seq_full cleanly
    cand_df["Percent Peptide"] = 50.0
    cand_df["Amino Acid Cut position"] = 100.0
    cand_bundle = build_features(cand_df)

    ridge, gbr = fit_sequence_ensemble(PROJECT_DIR / "data" / "azimuth_fc_plus_res.csv")
    preds = 0.5 * ridge.predict(cand_bundle.X_seq_full) + 0.5 * gbr.predict(cand_bundle.X_seq_full)
    cand_df["predicted_score"] = np.clip(preds, 0.0, 1.0)

    out_cols = ["strand", "start_pos", "spacer_20nt", "pam", "gc_pct", "predicted_score", "warnings"]
    ranked = cand_df.sort_values("predicted_score", ascending=False)[out_cols].head(args.top)
    print(f"Found {len(cand_df)} candidate NGG sites. Top {len(ranked)} sgRNAs:")
    print(ranked.to_string(index=False))


if __name__ == "__main__":
    main()
