"""Chapter 21: Human Genetics: From GWAS to Mechanism

Listings from "Artificial Intelligence in Biology" (ai_in_biology.typ).
"""

# ----------------------------------------------------------------------
# 21.2 Genome-wide association
# ----------------------------------------------------------------------

import numpy as np
from scipy import stats
rng = np.random.default_rng(0)
n, m = 2000, 4000
pop = np.repeat([0, 1], n // 2)                                  # two ancestries
f0 = rng.uniform(.1, .9, m); F = 0.05                             # allele frequencies drift apart
freq = np.stack([rng.beta(f0 * (1 - F) / F, (1 - f0) * (1 - F) / F) for _ in range(2)]).clip(.02, .98)
G = rng.binomial(2, freq[pop]).astype(float)
causal = rng.choice(m, 10, replace=False)
Gs = (G - G.mean(0)) / G.std(0)
beta = rng.choice([-1, 1], 10) * 0.2
y = Gs[:, causal] @ beta + 1.0 * pop + rng.normal(0, 1, n)        # environment differs by population

def gwas(G, y, cov):                                              # regress out covariates, then test
    Q = np.linalg.qr(np.column_stack([np.ones(len(y)), cov]))[0] if cov is not None else np.ones((len(y), 1)) / np.sqrt(len(y))
    res = lambda a: a - Q @ (Q.T @ a)
    g, t = res(G), res(y)
    b = (g * t[:, None]).sum(0) / (g ** 2).sum(0)
    dof = len(y) - Q.shape[1] - 1
    se = np.sqrt(((t ** 2).sum() - b ** 2 * (g ** 2).sum(0)) / dof / (g ** 2).sum(0))
    return b, 2 * stats.t.sf(abs(b / se), dof)
def lam(p): return np.median(stats.chi2.isf(p, 1)) / stats.chi2.ppf(.5, 1)

PC = np.linalg.svd(Gs, full_matrices=False)[0][:, :5]
thr = 0.05 / m
for name, cov in [("no correction", None), ("5 principal components", PC)]:
    b, p = gwas(G, y, cov); hit = np.where(p < thr)[0]
    print(f"{name:23s} inflation {lam(p):5.2f}  hits {len(hit):4d}  true {np.isin(hit, causal).sum():2d} of 10")

# ----------------------------------------------------------------------
# 21.3 Polygenic scores
# ----------------------------------------------------------------------

idx = rng.permutation(n); tr, te = idx[:1400], idx[1400:]
b, p = gwas(G[tr], y[tr], PC[tr])
base = np.column_stack([np.ones(n), PC])
resid = y - base @ np.linalg.lstsq(base[tr], y[tr], rcond=None)[0]
for cut in (1e-5, 1e-3, 0.05, 1.0):
    k = p < cut
    score = (G[:, k] - G[tr][:, k].mean(0)) @ b[k]
    print(f"p < {cut:<7g} variants {k.sum():4d}  R2 in new people {np.corrcoef(score[te], resid[te])[0, 1] ** 2:.3f}")
print("variance explained by the causal variants:", round(np.corrcoef(Gs[te][:, causal] @ beta, resid[te])[0, 1] ** 2, 3))

# ----------------------------------------------------------------------
# 21.5 QTLs and Mendelian randomization
# ----------------------------------------------------------------------

N = 20000
g = rng.binomial(2, .3, N); u = rng.normal(size=N)                 # u: unmeasured confounder
exposure = 0.4 * g + u + rng.normal(size=N)
for true in (0.0, 0.3):
    disease = true * exposure + 1.0 * u + rng.normal(size=N)
    ols = np.polyfit(exposure, disease, 1)[0]
    ratio = np.polyfit(g, disease, 1)[0] / np.polyfit(g, exposure, 1)[0]
    print(f"true effect {true:.1f}   ordinary regression {ols:.2f}   Mendelian randomization {ratio:.2f}")
