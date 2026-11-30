"""Chapter 23: Clinical and Population Data

Listings from "Artificial Intelligence in Biology" (ai_in_biology.typ).
"""

# ----------------------------------------------------------------------
# 23.2 Survival: when the event has not happened yet
# ----------------------------------------------------------------------

import numpy as np
rng = np.random.default_rng(0)
def km(time, event):
    ts = np.unique(time[event]); s, out = 1.0, [(0.0, 1.0)]
    for t in ts:
        s *= 1 - ((time == t) & event).sum() / (time >= t).sum()
        out.append((t, s))
    return np.array(out)
def arm(n, scale):
    T, C = rng.exponential(scale, n), rng.uniform(6, 36, n)           # true event, censoring (months)
    return np.minimum(T, C), T <= C, T
at = lambda c, t: c[c[:, 0] <= t][-1, 1]
tA, eA, TA = arm(300, 20); tB, eB, TB = arm(300, 32)
for name, t, e, T, sc in [("control", tA, eA, TA, 20), ("treated", tB, eB, TB, 32)]:
    c = km(t, e)
    print(f"{name}: true S(24) {np.exp(-24 / sc):.2f}   Kaplan-Meier {at(c, 24):.2f}   "
          f"dropping censored {(T[e] > 24).mean():.2f}   counting censored as event-free {1 - (e & (t <= 24)).mean():.2f}")

# ----------------------------------------------------------------------
# 23.3 Is it useful? Decision curves
# ----------------------------------------------------------------------

n = 5000
x = rng.normal(size=n); risk = 1 / (1 + np.exp(-(-2.5 + 1.2 * x)))
y = rng.random(n) < risk
logit = np.log(risk / (1 - risk))
over = 1 / (1 + np.exp(-(logit + 1.5)))                     # same ranking, risks too high
def nb(p, t): a = p >= t; return (a & y).mean() - (a & ~y).mean() * t / (1 - t)
from sklearn.metrics import roc_auc_score
print("AUC:", round(roc_auc_score(y, risk), 3), "and", round(roc_auc_score(y, over), 3))
print("threshold   calibrated   overestimating   treat all   treat none")
for t in (0.05, 0.1, 0.2, 0.3):
    print(f"   {t:.2f}        {nb(risk, t):+.3f}         {nb(over, t):+.3f}        {nb(np.ones(n), t):+.3f}       +0.000")
