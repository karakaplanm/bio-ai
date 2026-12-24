"""Biologically informed feature engineering for 30-mer SpCas9 sgRNAs.

30-mer coordinate convention (Doench et al., 2016):
    indices  0..3  -> Upstream flank (-4 to -1 relative to spacer)
    indices  4..23 -> 20-nt spacer/protospacer (positions 1..20; seed ~ 13..20)
    indices 24..26 -> 3-nt PAM (N at 24, G at 25, G at 26)
    indices 27..29 -> Downstream flank (+1 to +3 relative to PAM)
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd

BASES = ("A", "C", "G", "T")
BASE_TO_IDX = {b: i for i, b in enumerate(BASES)}
DINUCS = tuple("".join(p) for p in product(BASES, repeat=2))
DINUC_TO_IDX = {d: i for i, d in enumerate(DINUCS)}
TRINUCS = tuple("".join(p) for p in product(BASES, repeat=3))
TRINUC_TO_IDX = {t: i for i, t in enumerate(TRINUCS)}

# Simplified DNA-DNA nearest-neighbor melting temperature (kcal/mol / cal/(mol*K))
# SantaLucia (1998) unified parameters for duplex stability proxy
NN_DH = {
    "AA": -7.9, "TT": -7.9, "AT": -7.2, "TA": -7.2,
    "CA": -8.5, "TG": -8.5, "GT": -8.4, "AC": -8.4,
    "CT": -7.8, "AG": -7.8, "GA": -8.2, "TC": -8.2,
    "CG": -10.6, "GC": -9.8, "GG": -8.0, "CC": -8.0,
}
NN_DS = {
    "AA": -22.2, "TT": -22.2, "AT": -20.4, "TA": -21.3,
    "CA": -22.7, "TG": -22.7, "GT": -22.4, "AC": -22.4,
    "CT": -21.0, "AG": -21.0, "GA": -22.2, "TC": -22.2,
    "CG": -27.2, "GC": -24.4, "GG": -19.9, "CC": -19.9,
}


def position_label(idx: int) -> str:
    """Return a biologically meaningful label for 0-based index in the 30-mer."""
    if idx < 4:
        return f"up{idx - 4}"       # up-4 .. up-1
    if idx < 24:
        return f"sp{idx - 3}"       # sp1 .. sp20
    if idx < 27:
        return f"pam{idx - 23}"     # pam1 .. pam3
    return f"dn+{idx - 26}"         # dn+1 .. dn+3


def approx_tm_nn(seq: str) -> float:
    """Estimate DNA duplex melting temperature (°C) using SantaLucia NN proxy."""
    if len(seq) < 2:
        return 0.0
    dh = sum(NN_DH[seq[i : i + 2]] for i in range(len(seq) - 1)) * 1000.0
    ds = sum(NN_DS[seq[i : i + 2]] for i in range(len(seq) - 1))
    # Initiation parameters + standard 0.25 uM oligo, 50 mM Na+ proxy
    dh += 200.0
    ds += -5.7
    r_const = 1.987
    ct = 2.5e-7
    tm_k = dh / (ds + r_const * np.log(ct))
    return float(tm_k - 273.15)


def max_homopolymer_run(seq: str) -> int:
    """Length of the longest consecutive identical nucleotide run."""
    best = cur = 1
    for i in range(1, len(seq)):
        if seq[i] == seq[i - 1]:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 1
    return best


def encode_position_mononuc(seqs: list[str]) -> tuple[np.ndarray, list[str]]:
    """One-hot encode single nucleotides across all 30 positions (30 * 4 = 120)."""
    n = len(seqs)
    mat = np.zeros((n, 30 * 4), dtype=np.float32)
    for row, s in enumerate(seqs):
        for pos, ch in enumerate(s):
            mat[row, pos * 4 + BASE_TO_IDX[ch]] = 1.0
    names = [f"{position_label(pos)}_{b}" for pos in range(30) for b in BASES]
    return mat, names


def encode_position_dinuc(seqs: list[str]) -> tuple[np.ndarray, list[str]]:
    """One-hot encode adjacent dinucleotides across all 29 junctions (29 * 16 = 464)."""
    n = len(seqs)
    mat = np.zeros((n, 29 * 16), dtype=np.float32)
    for row, s in enumerate(seqs):
        for pos in range(29):
            mat[row, pos * 16 + DINUC_TO_IDX[s[pos : pos + 2]]] = 1.0
    names = [f"{position_label(pos)}_{d}" for pos in range(29) for d in DINUCS]
    return mat, names


def encode_spacer_trinucs(seqs: list[str]) -> tuple[np.ndarray, list[str]]:
    """Count 3-mers inside the 20-nt spacer (64 features)."""
    n = len(seqs)
    mat = np.zeros((n, 64), dtype=np.float32)
    for row, s in enumerate(seqs):
        spacer = s[4:24]
        for i in range(len(spacer) - 2):
            mat[row, TRINUC_TO_IDX[spacer[i : i + 3]]] += 1.0
    names = [f"k3_{t}" for t in TRINUCS]
    return mat, names


def encode_biophysical(seqs: list[str]) -> tuple[np.ndarray, list[str]]:
    """Extract global & sub-region composition and thermodynamic proxies."""
    rows: list[list[float]] = []
    for s in seqs:
        spacer = s[4:24]        # 20 nt
        distal = s[4:12]        # spacer 1..8
        middle = s[12:18]       # spacer 9..14
        seed = s[16:24]         # spacer 13..20 (PAM-proximal)
        prox3 = s[21:24]        # spacer 18..20

        gc_spacer = (spacer.count("G") + spacer.count("C")) / 20.0
        gc_distal = (distal.count("G") + distal.count("C")) / len(distal)
        gc_middle = (middle.count("G") + middle.count("C")) / len(middle)
        gc_seed = (seed.count("G") + seed.count("C")) / len(seed)
        gc_prox3 = (prox3.count("G") + prox3.count("C")) / len(prox3)

        cnt_a = spacer.count("A") / 20.0
        cnt_c = spacer.count("C") / 20.0
        cnt_g = spacer.count("G") / 20.0
        cnt_t = spacer.count("T") / 20.0
        purine_spacer = cnt_a + cnt_g
        purine_seed = (seed.count("A") + seed.count("G")) / len(seed)

        # Extreme GC penalty indicator (classic CRISPR rule: ideal 40-70%)
        gc_extreme = float(gc_spacer < 0.35 or gc_spacer > 0.75)
        gc_dist_from_opt = abs(gc_spacer - 0.55)

        # Nearest-neighbor Tm proxies
        tm_all = approx_tm_nn(spacer)
        tm_distal = approx_tm_nn(distal)
        tm_seed = approx_tm_nn(seed)
        tm_30 = approx_tm_nn(s)

        # Pol III termination / low-complexity motifs
        has_tttt = float("TTTT" in spacer)
        has_gggg = float("GGGG" in spacer)
        max_run = float(max_homopolymer_run(spacer))
        max_t_run = float(max((len(x) for x in spacer.replace("A", " ").replace("C", " ").replace("G", " ").split()), default=0))

        # Simple base-pair / reverse-complement self-match count (4-mers)
        comp = str.maketrans("ACGT", "TGCA")
        rc_spacer = spacer.translate(comp)[::-1]
        self_comp_hits = sum(
            1 for i in range(len(spacer) - 3) if spacer[i : i + 4] in rc_spacer
        )

        # PAM-adjacent context GC
        gc_flank_up = (s[:4].count("G") + s[:4].count("C")) / 4.0
        gc_flank_dn = (s[27:].count("G") + s[27:].count("C")) / 3.0

        rows.append([
            gc_spacer, gc_distal, gc_middle, gc_seed, gc_prox3,
            gc_extreme, gc_dist_from_opt,
            cnt_a, cnt_c, cnt_g, cnt_t,
            purine_spacer, purine_seed,
            tm_all, tm_distal, tm_seed, tm_30,
            has_tttt, has_gggg, max_run, max_t_run,
            float(self_comp_hits),
            gc_flank_up, gc_flank_dn,
        ])

    names = [
        "gc_spacer", "gc_distal", "gc_middle", "gc_seed", "gc_prox3",
        "gc_extreme", "gc_dist_from_opt",
        "frac_A", "frac_C", "frac_G", "frac_T",
        "purine_spacer", "purine_seed",
        "tm_spacer", "tm_distal", "tm_seed", "tm_30mer",
        "has_TTTT", "has_GGGG", "max_homopolymer", "max_T_run",
        "self_comp_4mer_hits",
        "gc_flank_up", "gc_flank_dn",
    ]
    return np.asarray(rows, dtype=np.float32), names


@dataclass
class FeatureBundle:
    """Container holding named feature blocks for ablation & interpretation."""

    X_mono: np.ndarray
    names_mono: list[str]
    X_seq_full: np.ndarray
    names_seq_full: list[str]
    X_seq_plus_ctx: np.ndarray
    names_seq_plus_ctx: list[str]
    bio_df: pd.DataFrame


def build_features(df: pd.DataFrame) -> FeatureBundle:
    """Compute all feature representations from the cleaned Doench 2016 DataFrame."""
    seqs = df["30mer"].tolist()

    X_mono, names_mono = encode_position_mononuc(seqs)
    X_dinuc, names_dinuc = encode_position_dinuc(seqs)
    X_k3, names_k3 = encode_spacer_trinucs(seqs)
    X_bio, names_bio = encode_biophysical(seqs)

    # Sequence-only full representation (no gene/peptide metadata)
    X_seq_full = np.hstack([X_mono, X_dinuc, X_k3, X_bio]).astype(np.float32)
    names_seq_full = names_mono + names_dinuc + names_k3 + names_bio

    # Peptide context features (Doench 2016 Rule Set 2 uses cut position & % peptide)
    pct_pep = df["Percent Peptide"].to_numpy(dtype=np.float32).reshape(-1, 1)
    aa_pos = np.log1p(np.maximum(df["Amino Acid Cut position"].to_numpy(dtype=np.float32), 0.0)).reshape(-1, 1)
    X_ctx = np.hstack([pct_pep, aa_pos])
    names_ctx = ["percent_peptide", "log1p_aa_cut_pos"]

    X_seq_plus_ctx = np.hstack([X_seq_full, X_ctx]).astype(np.float32)
    names_seq_plus_ctx = names_seq_full + names_ctx

    bio_df = pd.DataFrame(X_bio, columns=names_bio)
    return FeatureBundle(
        X_mono=X_mono,
        names_mono=names_mono,
        X_seq_full=X_seq_full,
        names_seq_full=names_seq_full,
        X_seq_plus_ctx=X_seq_plus_ctx,
        names_seq_plus_ctx=names_seq_plus_ctx,
        bio_df=bio_df,
    )
