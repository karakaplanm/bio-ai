"""Chapter 20: Genome Models and Variant Effects

Listings from "Artificial Intelligence in Biology" (ai_in_biology.typ).
"""

# ----------------------------------------------------------------------
# 20.3 In silico mutagenesis
# ----------------------------------------------------------------------

import torch, torch.nn as nn, numpy as np
torch.manual_seed(0); rng = np.random.default_rng(0)
motif = "GGAAGTGC"; W, L = len(motif), 100
def simulate(n):
    S = rng.integers(0, 4, (n, L)); y = np.arange(n) % 2; pos = rng.integers(0, L - W, n)
    for i in np.where(y)[0]:
        m = np.array(["ACGT".index(c) for c in motif]); k = rng.random(W) < 0.05
        m[k] = rng.integers(0, 4, k.sum()); S[i, pos[i]:pos[i] + W] = m
    return S, torch.tensor(y, dtype=torch.float32), pos
enc = lambda S: torch.eye(4)[torch.tensor(S)].permute(0, 2, 1)
class Net(nn.Module):
    def __init__(self):
        super().__init__(); self.c = nn.Conv1d(4, 24, 10); self.o = nn.Linear(24, 1)
    def forward(self, x): return self.o(torch.relu(self.c(x)).max(2).values)[:, 0]
S, y, _ = simulate(8000); X = enc(S)
net = Net(); opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
for ep in range(15):
    for idx in torch.randperm(len(X)).split(128):
        loss = nn.functional.binary_cross_entropy_with_logits(net(X[idx]), y[idx])
        opt.zero_grad(); loss.backward(); opt.step()
St, yt, pt = simulate(400)
def ism(s):
    ref = net(enc(s[None])).item(); D_ = np.zeros((4, L))
    for b in range(4):
        M = np.repeat(s[None], L, 0); M[np.arange(L), np.arange(L)] = b
        D_[b] = net(enc(M)).detach().numpy() - ref
    return D_
hits = []
for i in np.where(yt.numpy() == 1)[0][:100]:
    imp = -ism(St[i]).min(0)                          # worst loss at each position
    hits.append(np.isin(np.argsort(-imp)[:5], np.arange(pt[i], pt[i] + W)).mean())
print("share of the 5 most sensitive positions that lie in the motif:", round(float(np.mean(hits)), 2))
