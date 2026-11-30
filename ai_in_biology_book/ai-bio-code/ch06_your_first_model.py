"""Chapter 6: Your First Model

Listings from "Artificial Intelligence in Biology" (ai_in_biology.typ).
"""

# ----------------------------------------------------------------------
# 6.1 The question and the data
# ----------------------------------------------------------------------

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

data = load_breast_cancer()
X, y = data.data, 1 - data.target            # 1 = malignant
print(X.shape, "malignant fraction:", round(y.mean(), 3))
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25,
                                          stratify=y, random_state=0)
print(X_tr.shape, X_te.shape)

# ----------------------------------------------------------------------
# 6.2 A baseline before anything clever
# ----------------------------------------------------------------------

from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
base = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
print("baseline accuracy:", round(accuracy_score(y_te, base.predict(X_te)), 3))

# ----------------------------------------------------------------------
# 6.3 Logistic regression
# ----------------------------------------------------------------------

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
model.fit(X_tr, y_tr)
p = model.predict_proba(X_te)[:, 1]
print("accuracy:", round(accuracy_score(y_te, p > 0.5), 3),
      " ROC AUC:", round(roc_auc_score(y_te, p), 3))

# ----------------------------------------------------------------------
# 6.4 Choosing settings without touching the test set
# ----------------------------------------------------------------------

from sklearn.model_selection import cross_val_score, StratifiedKFold
cv = StratifiedKFold(5, shuffle=True, random_state=0)
for C in (0.001, 0.01, 0.1, 1, 10, 100):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))
    s = cross_val_score(m, X_tr, y_tr, cv=cv, scoring="neg_log_loss")
    print(f"C={C:<7} log loss {-s.mean():.3f} (sd {s.std():.3f})")

# ----------------------------------------------------------------------
# 6.5 Looking inside
# ----------------------------------------------------------------------

w = model[-1].coef_[0]
for i in np.argsort(-abs(w))[:5]:
    print(f"{data.feature_names[i]:22s} {w[i]:+.2f}")
corr = np.corrcoef(X_tr.T)
names = list(data.feature_names)
print("corr(mean radius, mean perimeter) =",
      round(corr[names.index("mean radius"), names.index("mean perimeter")], 3))

# ----------------------------------------------------------------------
# 6.6 Looking at mistakes
# ----------------------------------------------------------------------

wrong = np.where((p > 0.5) != y_te)[0]
for i in wrong:
    print(f"case {i:3d}  truth {y_te[i]}  predicted probability {p[i]:.2f}")
