"""Chapter 10: Splits That Respect Biology

Listings from "Artificial Intelligence in Biology" (ai_in_biology.typ).
"""

# ----------------------------------------------------------------------
# 10.2 A demonstration
# ----------------------------------------------------------------------

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, GroupKFold, cross_val_score
rng = np.random.default_rng(0)
AA = 20
families, members, L = 60, 20, 80
fam_label = rng.permutation(np.repeat([0, 1], families // 2))
seqs, y, fam = [], [], []
for f in range(families):
    anc = rng.integers(0, AA, L)
    for _ in range(members):
        s = anc.copy()
        mut = rng.random(L) < 0.3                       # 30% of the sites mutate
        s[mut] = rng.integers(0, AA, mut.sum())
        seqs.append(s); y.append(fam_label[f]); fam.append(f)
seqs, y, fam = np.array(seqs), np.array(y), np.array(fam)

def dipeptides(s):                                      # 400 dipeptide counts
    v = np.zeros(AA * AA)
    np.add.at(v, s[:-1] * AA + s[1:], 1)
    return v
X = np.array([dipeptides(s) for s in seqs])
rf = RandomForestClassifier(300, n_jobs=8, random_state=0)
rand = cross_val_score(rf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring="roc_auc")
grp = cross_val_score(rf, X, y, groups=fam, cv=GroupKFold(5), scoring="roc_auc")
print(f"random split   AUC {rand.mean():.2f}")
print(f"family split   AUC {grp.mean():.2f}")
