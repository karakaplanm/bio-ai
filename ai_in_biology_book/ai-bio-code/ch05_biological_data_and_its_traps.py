"""Chapter 5: Biological Data and Its Traps

Listings from "Artificial Intelligence in Biology" (ai_in_biology.typ).
"""

# ----------------------------------------------------------------------
# 5.3 Batch effects: see one, remove one
# ----------------------------------------------------------------------

import numpy as np
from sklearn.decomposition import PCA
rng = np.random.default_rng(0)
n_per, genes = 30, 200
group = np.tile(np.repeat([0, 1], n_per), 2)
batch = np.repeat([0, 1], 2 * n_per)
effect = np.zeros(genes); effect[:15] = 1.5           # 15 real genes
shift = rng.normal(0, 1.2, genes)                     # batch shift on all genes
X = rng.normal(0, 1, (4 * n_per, genes)) + np.outer(group, effect) + np.outer(batch, shift)

def separation(Z, lab):                               # distance of means / pooled sd, PC1
    a, b = Z[lab == 0], Z[lab == 1]
    return abs(a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)

Z = PCA(2).fit_transform(X)
Xc = X.copy()
for b in (0, 1):
    Xc[batch == b] -= Xc[batch == b].mean(0)          # center each gene in each batch
Zc = PCA(2).fit_transform(Xc)
print("before: PC1 separates batch %.1f, group %.1f" % (separation(Z[:, 0], batch), separation(Z[:, 0], group)))
print("after:  PC1 separates batch %.1f, group %.1f" % (separation(Zc[:, 0], batch), separation(Zc[:, 0], group)))
