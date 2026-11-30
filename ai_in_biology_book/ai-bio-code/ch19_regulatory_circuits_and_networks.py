"""Chapter 19: Regulatory Circuits and Networks

Listings from "Artificial Intelligence in Biology" (ai_in_biology.typ).
"""

# ----------------------------------------------------------------------
# 19.2 Finding motifs by expectation maximization
# ----------------------------------------------------------------------

import numpy as np
rng = np.random.default_rng(3)
cons, W, L, n = "TGACTCAT", 8, 60, 120
S = rng.integers(0, 4, (n, L)); true_pos = rng.integers(0, L - W, n)
for i in range(n):
    m = np.array(["ACGT".index(c) for c in cons])
    mut = rng.random(W) < 0.12
    m[mut] = rng.integers(0, 4, mut.sum())
    S[i, true_pos[i]:true_pos[i] + W] = m
windows = np.stack([S[:, j:j + W] for j in range(L - W + 1)], 1)       # (n, positions, W)

def em(seed, iters=60):
    r = np.random.default_rng(seed)
    start = windows[r.integers(n), r.integers(L - W + 1)]              # seed with a real window
    P = np.full((W, 4), 0.15); P[np.arange(W), start] = 0.55
    for _ in range(iters):
        score = np.log(P / 0.25)[np.arange(W), windows].sum(2)         # log-odds of each window
        q = np.exp(score - score.max(1, keepdims=True)); q /= q.sum(1, keepdims=True)
        P = np.stack([(q[:, :, None] * (windows == b)).sum((0, 1)) for b in range(4)], 1) + 0.5
        P /= P.sum(1, keepdims=True)
    ll = (np.log(np.exp(score).mean(1))).sum()
    return ll, P, q
runs = sorted((em(s) for s in range(40)), key=lambda t: -t[0])
ll, P, q = runs[0]
print("best start:", "".join("ACGT"[b] for b in P.argmax(1)), " worst start:", "".join("ACGT"[b] for b in runs[-1][1].argmax(1)))
print("planted:   ", cons, " positions found exactly:", round((q.argmax(1) == true_pos).mean(), 2))

# ----------------------------------------------------------------------
# 19.3 Networks as matrices
# ----------------------------------------------------------------------

import networkx as nx
G = nx.planted_partition_graph(5, 40, 0.25, 0.02, seed=1)              # 5 modules of 40 genes
G = nx.convert_node_labels_to_integers(G)
module = np.repeat(np.arange(5), 40)
A = nx.to_numpy_array(G); P_ = A / A.sum(0, keepdims=True)
known = rng.choice(np.where(module == 2)[0], 6, replace=False)          # 6 known disease genes
hidden = np.setdiff1d(np.where(module == 2)[0], known)
r = np.zeros(200); r[known] = 1 / len(known)
p = r.copy()
for _ in range(100):
    p = 0.6 * P_ @ p + 0.4 * r
cand = np.setdiff1d(np.arange(200), known)
from sklearn.metrics import roc_auc_score
print("AUC, propagation:", round(roc_auc_score(np.isin(cand, hidden), p[cand]), 3),
      "  direct neighbors only:", round(roc_auc_score(np.isin(cand, hidden), A[cand][:, known].sum(1)), 3),
      "  degree alone:", round(roc_auc_score(np.isin(cand, hidden), A.sum(0)[cand]), 3))

# ----------------------------------------------------------------------
# 19.4 Inferring edges: correlation is too generous
# ----------------------------------------------------------------------

n = 2000
a = rng.normal(size=n); b = 0.8 * a + 0.6 * rng.normal(size=n); c = 0.8 * b + 0.6 * rng.normal(size=n)
M = np.column_stack([a, b, c])
C = np.corrcoef(M.T); K = np.linalg.inv(C)
partial = -K / np.sqrt(np.outer(np.diag(K), np.diag(K)))
print("correlation          A-B %.2f  B-C %.2f  A-C %.2f" % (C[0, 1], C[1, 2], C[0, 2]))
print("partial correlation  A-B %.2f  B-C %.2f  A-C %.2f" % (partial[0, 1], partial[1, 2], partial[0, 2]))
