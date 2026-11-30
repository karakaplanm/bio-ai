"""Chapter 28: Doing Research

Listings from "Artificial Intelligence in Biology" (ai_in_biology.typ).
"""

# ----------------------------------------------------------------------
# 28.3 How many samples?
# ----------------------------------------------------------------------

import numpy as np
from scipy import stats
rng = np.random.default_rng(0)
def power(n, effect, sims=2000):
    a = rng.normal(0, 1, (sims, n)); b = rng.normal(effect, 1, (sims, n))
    return (stats.ttest_ind(a, b, axis=1).pvalue < 0.05).mean()
print("n per group    effect 0.5 sd    effect 1.0 sd")
for n in (5, 10, 20, 40, 80):
    print(f"{n:6d}             {power(n, 0.5):.2f}             {power(n, 1.0):.2f}")
