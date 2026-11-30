"""Chapter 25: Interpretability and Causality

Listings from "Artificial Intelligence in Biology" (ai_in_biology.typ).
"""

# ----------------------------------------------------------------------
# 25.2 Shapley values
# ----------------------------------------------------------------------

import numpy as np
from itertools import permutations
rng = np.random.default_rng(0)
background = rng.normal(size=(2000, 3))
model = lambda X: 2 * X[:, 0] + X[:, 1] * X[:, 2]              # known function: we can check
def value(x, known):                                            # fix known features, average the rest
    Z = background.copy(); Z[:, list(known)] = x[list(known)]
    return model(Z).mean()
def shapley(x):
    phi = np.zeros(3); orders = list(permutations(range(3)))
    for o in orders:
        for k, j in enumerate(o):
            phi[j] += value(x, o[:k + 1]) - value(x, o[:k])
    return phi / len(orders)
x = np.array([1.0, 2.0, 1.5])
phi = shapley(x)
print("Shapley values:", phi.round(2), " sum:", round(phi.sum(), 2), " prediction minus average:", round(model(x[None])[0] - model(background).mean(), 2))

# ----------------------------------------------------------------------
# 25.4 Confounding, in ten lines
# ----------------------------------------------------------------------

from sklearn.linear_model import LogisticRegression
n = 20000
age = rng.normal(size=n)
gene = 0.8 * age + 0.6 * rng.normal(size=n)
disease = rng.random(n) < 1 / (1 + np.exp(-(-1 + 1.2 * age)))
treat = rng.random(n) < 0.5                                    # randomized knock-down of the gene
gene_rct = np.where(treat, gene - 2, gene)
disease_rct = rng.random(n) < 1 / (1 + np.exp(-(-1 + 1.2 * age)))
coef = lambda X: LogisticRegression(C=1e6).fit(X, disease).coef_[0][0]
print("gene alone, log odds ratio:        ", round(coef(gene[:, None]), 2))
print("adjusted for age:                  ", round(coef(np.column_stack([gene, age])), 2))
print("randomized: risk with knock-down %.3f, without %.3f" % (disease_rct[treat].mean(), disease_rct[~treat].mean()))

# ----------------------------------------------------------------------
# 25.5 When adjusting makes it worse
# ----------------------------------------------------------------------

a, b = rng.normal(size=(2, n))                                 # two independent causes
hospital = a + b + rng.normal(0, .5, n) > 1.5                  # either one leads to admission
print("all people: corr %.2f     hospital patients only: corr %.2f" % (np.corrcoef(a, b)[0, 1], np.corrcoef(a[hospital], b[hospital])[0, 1]))
