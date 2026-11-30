"""Chapter 8: Trees and Ensembles

Listings from "Artificial Intelligence in Biology" (ai_in_biology.typ).
"""

# ----------------------------------------------------------------------
# 8.2 Many trees
# ----------------------------------------------------------------------

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(0)
def simulate(n):
    X = rng.normal(size=(n, 30))
    xor = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(float)
    logit = 3 * (xor - 0.5) + 1.0 * X[:, 2]
    return X, (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
X_tr, y_tr = simulate(2000)
X_te, y_te = simulate(5000)

models = {
    "logistic regression": LogisticRegression(),
    "single deep tree": DecisionTreeClassifier(random_state=0),
    "random forest": RandomForestClassifier(500, n_jobs=8, random_state=0),
    "gradient boosting": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                                       subsample=0.8, random_state=0, n_jobs=8),
}
for name, m in models.items():
    m.fit(X_tr, y_tr)
    print(f"{name:20s} test AUC {roc_auc_score(y_te, m.predict_proba(X_te)[:, 1]):.3f}")

# ----------------------------------------------------------------------
# 8.3 What importance does and does not mean
# ----------------------------------------------------------------------

from sklearn.inspection import permutation_importance
rf = models["random forest"]
r = permutation_importance(rf, X_te[:2000], y_te[:2000], scoring="roc_auc",
                           n_repeats=10, random_state=0, n_jobs=8)
for i in np.argsort(-r.importances_mean)[:5]:
    print(f"gene {i+1:2d}  drop in AUC {r.importances_mean[i]:+.3f} (sd {r.importances_std[i]:.3f})")

copy = lambda X: np.column_stack([X, X[:, 0] + rng.normal(0, 0.1, len(X))])
A, B = copy(X_tr), copy(X_te)
rf2 = RandomForestClassifier(500, n_jobs=8, random_state=0).fit(A, y_tr)
r2 = permutation_importance(rf2, B[:2000], y_te[:2000], scoring="roc_auc",
                            n_repeats=10, random_state=0, n_jobs=8)
print("AUC with copy:", round(roc_auc_score(y_te, rf2.predict_proba(B)[:, 1]), 3))
print("gene 1: %.3f   its copy: %.3f   gene 2: %.3f" % tuple(r2.importances_mean[[0, 30, 1]]))
