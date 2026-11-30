"""Chapter 13: Convolutions: Reading DNA Motifs

Listings from "Artificial Intelligence in Biology" (ai_in_biology.typ).
"""

# ----------------------------------------------------------------------
# 13.2 Learning a planted motif
# ----------------------------------------------------------------------

import torch, torch.nn as nn, numpy as np
from sklearn.metrics import roc_auc_score
torch.manual_seed(0); rng = np.random.default_rng(0)
consensus = "GACACGTGAC"
def sample_motif():                      # each position is mutated with probability 0.08
    return np.array(["ACGT".index(c) if rng.random() > 0.08 else rng.integers(4) for c in consensus])
def simulate(n, L=200):
    S = rng.integers(0, 4, (n, L)); y = np.arange(n) % 2
    for i in np.where(y == 1)[0]:
        pos = rng.integers(0, L - len(consensus))
        S[i, pos:pos + len(consensus)] = sample_motif()
    X = torch.eye(4)[torch.tensor(S)].permute(0, 2, 1)         # (n, 4 channels, L)
    return X, torch.tensor(y, dtype=torch.float32), S
Xtr, ytr, _ = simulate(6000); Xva, yva, _ = simulate(1000); Xte, yte, Ste = simulate(2000)

class MotifNet(nn.Module):
    def __init__(self, filters=16, width=12):
        super().__init__()
        self.conv = nn.Conv1d(4, filters, width)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(filters, 1))
    def forward(self, x):
        h = torch.relu(self.conv(x)).max(dim=2).values         # best match anywhere
        return self.head(h)[:, 0]

net = MotifNet()
opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
lossf = nn.BCEWithLogitsLoss()
curve = []
for ep in range(25):
    net.train()
    for idx in torch.randperm(len(Xtr)).split(128):
        opt.zero_grad(); lossf(net(Xtr[idx]), ytr[idx]).backward(); opt.step()
    net.eval()
    with torch.no_grad():
        curve.append(roc_auc_score(yva, net(Xva)))
with torch.no_grad():
    print("validation AUC by epoch 1, 5, 25:", [round(curve[i], 3) for i in (0, 4, 24)])
    print("test AUC:", round(roc_auc_score(yte, net(Xte)), 3))

from sklearn.linear_model import LogisticRegression
def bag(X):
    s = X.argmax(1).numpy(); k = s[:, :-3] * 64 + s[:, 1:-2] * 16 + s[:, 2:-1] * 4 + s[:, 3:]
    return np.stack([np.bincount(r, minlength=256) for r in k])
lr = LogisticRegression(C=0.01, max_iter=2000).fit(bag(Xtr), ytr)
print("4-mer baseline test AUC:", round(roc_auc_score(yte, lr.predict_proba(bag(Xte))[:, 1]), 3))

# ----------------------------------------------------------------------
# 13.3 What did it learn?
# ----------------------------------------------------------------------

with torch.no_grad():
    act = torch.relu(net.conv(Xte))                            # (n, filters, positions)
    contrib = (act.max(2).values[yte == 1].mean(0) - act.max(2).values[yte == 0].mean(0)) * net.head[1].weight[0]
f = int(contrib.argmax())
a = act[:, f]; top = a.max(1)
rows = torch.argsort(top.values, descending=True)[:300].numpy()
win = np.stack([Ste[i, top.indices[i]:top.indices[i] + 12] for i in rows])
pwm = np.stack([(win == b).mean(0) for b in range(4)], 1)
info = 2 + (pwm * np.log2(pwm + 1e-9)).sum(1)
print("recovered:", "".join("ACGT"[b] if i > 0.8 else "." for b, i in zip(pwm.argmax(1), info)))
print("planted:  ", consensus, "  reverse complement:", consensus[::-1].translate(str.maketrans("ACGT", "TGCA")))
