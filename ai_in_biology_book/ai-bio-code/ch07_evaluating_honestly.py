"""Chapter 7: Evaluating Honestly

Listings from "Artificial Intelligence in Biology" (ai_in_biology.typ).
"""

# ----------------------------------------------------------------------
# 7.2 Imbalance changes everything
# ----------------------------------------------------------------------

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
rng = np.random.default_rng(1)
for prev in (0.5, 0.1, 0.01, 0.001):
    n = 400_000
    y = (rng.random(n) < prev).astype(int)
    s = rng.normal(0, 1, n) + 2.0 * y
    print(f"prevalence {prev:<6} ROC AUC {roc_auc_score(y, s):.3f}   average precision {average_precision_score(y, s):.3f}")

# ----------------------------------------------------------------------
# 7.3 Leakage: the most expensive bug
# ----------------------------------------------------------------------

from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score
X = rng.normal(size=(100, 5000))
y = rng.permutation(np.repeat([0, 1], 50))

X_sel = SelectKBest(f_classif, k=20).fit_transform(X, y)      # WRONG: sees all labels
wrong = cross_val_score(LogisticRegression(), X_sel, y, cv=5).mean()
pipe = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression())
right = cross_val_score(pipe, X, y, cv=5).mean()              # selection inside each fold
print(f"selection outside CV: {wrong:.2f}    selection inside CV: {right:.2f}")

# ----------------------------------------------------------------------
# 7.4 Calibration
# ----------------------------------------------------------------------

from sklearn.datasets import make_classification
from sklearn.naive_bayes import GaussianNB
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss
X, y = make_classification(6000, 20, n_informative=5, n_redundant=10,
                           class_sep=0.6, random_state=2)
Xa, ya, Xb, yb = X[:3000], y[:3000], X[3000:], y[3000:]
raw = GaussianNB().fit(Xa, ya)
cal = CalibratedClassifierCV(GaussianNB(), method="isotonic", cv=5).fit(Xa, ya)
for name, m in [("raw", raw), ("calibrated", cal)]:
    p = m.predict_proba(Xb)[:, 1]
    print(f"{name:11s} AUC {roc_auc_score(yb, p):.3f}   Brier score {brier_score_loss(yb, p):.3f}")

# ----------------------------------------------------------------------
# 7.5 Uncertainty of the metric itself
# ----------------------------------------------------------------------

p = cal.predict_proba(Xb)[:, 1]
def boot(n):
    idx = rng.choice(len(yb), size=(1000, n))
    a = [roc_auc_score(yb[i], p[i]) for i in idx]
    return np.percentile(a, [2.5, 97.5]).round(3)
for n in (50, 200, 3000):
    print(f"test size {n:5d}: 95% interval of the AUC {boot(n)}")
