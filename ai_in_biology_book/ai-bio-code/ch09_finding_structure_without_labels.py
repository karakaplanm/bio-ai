"""Chapter 9: Finding Structure Without Labels

Listings from "Artificial Intelligence in Biology" (ai_in_biology.typ).
"""

# ----------------------------------------------------------------------
# 9.1 PCA: directions of greatest variance
# ----------------------------------------------------------------------

import numpy as np
from sklearn.decomposition import PCA
rng = np.random.default_rng(4)
n_types, n_per, genes = 4, 150, 500
true = np.repeat(np.arange(n_types), n_per)
profile = rng.gamma(2.0, 1.0, size=(n_types, genes)) * 0.3 + 0.7 * rng.gamma(2.0, 1.0, size=genes)
depth = rng.lognormal(0, 0.4, size=(n_types * n_per, 1))          # cells differ in depth
counts = rng.poisson(profile[true] * depth)

cpm = counts / counts.sum(1, keepdims=True) * 1000                # depth normalization
X = np.log1p(cpm)                                                 # variance stabilization
for name, M in [("raw counts", counts), ("normalized", X)]:
    Z = PCA(10, random_state=0).fit_transform(M)
    r = abs(np.corrcoef(Z[:, 0], depth[:, 0])[0, 1])
    print(f"{name:11s} |corr(PC1, sequencing depth)| = {r:.2f}")

# ----------------------------------------------------------------------
# 9.2 Clustering
# ----------------------------------------------------------------------

from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
Z = PCA(10, random_state=0).fit_transform(X)
for k in range(2, 8):
    lab = KMeans(k, n_init=20, random_state=0).fit_predict(Z)
    print(f"k={k}  silhouette {silhouette_score(Z, lab):.3f}   ARI against truth {adjusted_rand_score(true, lab):.3f}")

# ----------------------------------------------------------------------
# 9.4 Testing thousands of hypotheses
# ----------------------------------------------------------------------

from scipy import stats
m, real = 10_000, 300
effect = np.zeros(m); effect[:real] = 1.5
A = rng.normal(0, 1, (m, 10)); B = rng.normal(0, 1, (m, 10)) + effect[:, None]
p = stats.ttest_ind(A, B, axis=1).pvalue

def bh(p, alpha=0.05):
    order = np.argsort(p)
    ok = p[order] <= alpha * np.arange(1, len(p) + 1) / len(p)
    k = np.where(ok)[0].max() + 1 if ok.any() else 0
    hit = np.zeros(len(p), bool); hit[order[:k]] = True
    return hit

for name, h in [("p < 0.05", p < 0.05), ("Bonferroni", p < 0.05 / m), ("BH, FDR 5%", bh(p))]:
    fp = h[real:].sum()
    print(f"{name:11s} found {h.sum():4d}  true {h[:real].sum():3d}  false {fp:3d}  false fraction {fp / max(h.sum(), 1):.2f}")
