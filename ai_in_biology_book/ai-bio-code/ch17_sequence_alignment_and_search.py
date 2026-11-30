"""Chapter 17: Sequence Alignment and Search

Listings from "Artificial Intelligence in Biology" (ai_in_biology.typ).
"""

# ----------------------------------------------------------------------
# 17.1 Why aligning is hard, and why it is easy
# ----------------------------------------------------------------------

import numpy as np
def align(x, y, match=2, mismatch=-1, gap=2, local=False):
    n, m = len(x), len(y)
    F = np.zeros((n + 1, m + 1), int)
    if not local:
        F[:, 0] = -gap * np.arange(n + 1); F[0, :] = -gap * np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            s = match if x[i-1] == y[j-1] else mismatch
            F[i, j] = max(F[i-1, j-1] + s, F[i-1, j] - gap, F[i, j-1] - gap, 0 if local else -10**9)
    i, j = np.unravel_index(F.argmax(), F.shape) if local else (n, m)
    score, a, b = F[i, j], "", ""
    while (F[i, j] > 0) if local else (i > 0 or j > 0):
        s = match if i and j and x[i-1] == y[j-1] else mismatch
        if i and j and F[i, j] == F[i-1, j-1] + s:
            a, b, i, j = x[i-1] + a, y[j-1] + b, i - 1, j - 1
        elif i and F[i, j] == F[i-1, j] - gap:
            a, b, i = x[i-1] + a, "-" + b, i - 1
        else:
            a, b, j = "-" + a, y[j-1] + b, j - 1
    return score, a, b

for mode in (False, True):
    s, a, b = align("TTACGGATTACAGG", "CCGATTTACACC", local=mode)
    print("local " if mode else "global", "score", s); print("  ", a); print("  ", b)

from Bio.Align import PairwiseAligner
for mode in ("global", "local"):
    al = PairwiseAligner(mode=mode, match_score=2, mismatch_score=-1, gap_score=-2)
    print(mode, al.score("TTACGGATTACAGG", "CCGATTTACACC"))

# ----------------------------------------------------------------------
# 17.4 Indexes: mapping reads
# ----------------------------------------------------------------------

def bwt_index(text):
    text += "$"
    sa = sorted(range(len(text)), key=lambda i: text[i:])           # suffix array
    bwt = "".join(text[i - 1] for i in sa)
    first = {c: sum(x < c for x in text) for c in set(text)}
    occ = {c: np.concatenate([[0], np.cumsum([b == c for b in bwt])]) for c in set(text)}
    return sa, bwt, first, occ
def find(pattern, index):
    sa, bwt, first, occ = index
    lo, hi = 0, len(bwt)
    for c in reversed(pattern):                                     # extend to the left
        if c not in first: return []
        lo, hi = first[c] + occ[c][lo], first[c] + occ[c][hi]
        if lo >= hi: return []
    return sorted(sa[lo:hi])
genome = "ACGTTAGATTACACGATTACAGGATTA"
idx = bwt_index(genome)
print("BWT:", idx[1]); print("GATTACA at", find("GATTACA", idx), " GATTA at", find("GATTA", idx), " CCC at", find("CCC", idx))
