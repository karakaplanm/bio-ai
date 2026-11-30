"""Chapter 3: Python for Biological Data

Listings from "Artificial Intelligence in Biology" (ai_in_biology.typ).
"""

# ----------------------------------------------------------------------
# 3.2 Sequences are strings
# ----------------------------------------------------------------------

dna = "ATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAG"

def reverse_complement(s):
    return s.translate(str.maketrans("ACGT", "TGCA"))[::-1]

def gc_content(s):
    return (s.count("G") + s.count("C")) / len(s)

print(len(dna), round(gc_content(dna), 3))
print(reverse_complement(dna))

from itertools import product
amino = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
code = {"".join(c): a for c, a in zip(product("TCAG", repeat=3), amino)}

def translate(s):
    protein = []
    for i in range(0, len(s) - 2, 3):
        aa = code[s[i:i+3]]
        if aa == "*":
            break
        protein.append(aa)
    return "".join(protein)

print(code["ATG"], code["TGG"], code["TAA"])
print(translate(dna))

# ----------------------------------------------------------------------
# 3.3 Counting k-mers
# ----------------------------------------------------------------------

from collections import Counter

def kmers(s, k):
    return Counter(s[i:i+k] for i in range(len(s) - k + 1))

print(kmers(dna, 3).most_common(4))

# ----------------------------------------------------------------------
# 3.4 NumPy: thinking in arrays
# ----------------------------------------------------------------------

import numpy as np

def one_hot(s, alphabet="ACGT"):
    idx = np.array([alphabet.index(c) for c in s])
    return np.eye(len(alphabet), dtype=int)[idx]

x = one_hot("ACGTT")
print(x.shape)
print(x)
print("base counts:", x.sum(axis=0))

# ----------------------------------------------------------------------
# 3.5 pandas: thinking in tables
# ----------------------------------------------------------------------

import pandas as pd
df = pd.DataFrame({
    "sample": ["s1", "s2", "s3", "s4", "s5", "s6"],
    "group":  ["ctrl", "ctrl", "ctrl", "drug", "drug", "drug"],
    "TP53":   [5.1, 4.8, 5.3, 8.9, 9.4, 8.7],
    "ACTB":   [12.0, 12.2, 11.9, 12.1, 12.0, 12.3],
})
means = df.groupby("group")[["TP53", "ACTB"]].mean().round(2)
print(means)
print((means.loc["drug"] - means.loc["ctrl"]).round(2))

# ----------------------------------------------------------------------
# 3.6 Biopython: do not parse files by hand
# ----------------------------------------------------------------------

from io import StringIO
from Bio import SeqIO
from Bio.Align import PairwiseAligner

fasta = StringIO(">a toy\nMKTAYIAKQR\n>b toy\nMKTAYLAKQK\n")
records = list(SeqIO.parse(fasta, "fasta"))
print([(r.id, str(r.seq)) for r in records])

aligner = PairwiseAligner(mode="global", match_score=1, mismatch_score=-1,
                          open_gap_score=-2, extend_gap_score=-0.5)
aln = aligner.align(records[0].seq, records[1].seq)[0]
print(aln.score)
print(aln)
