"""Chapter 14: Attention and Transformers

Listings from "Artificial Intelligence in Biology" (ai_in_biology.typ).
"""

# ----------------------------------------------------------------------
# 14.1 Queries, keys and values
# ----------------------------------------------------------------------

import torch, torch.nn as nn, torch.nn.functional as F, math
def attention(Q, K, V):
    w = F.softmax(Q @ K.transpose(-2, -1) / math.sqrt(K.shape[-1]), dim=-1)
    return w @ V, w
torch.manual_seed(0)
x = torch.randn(1, 6, 8)                                  # 1 sequence, 6 positions, 8 numbers
out, w = attention(x, x, x)
print(out.shape, w.shape, "row sums:", w[0].sum(-1).round(decimals=3).tolist())
perm = torch.tensor([3, 1, 5, 0, 2, 4])
print("permuting the input only permutes the output:", torch.allclose(attention(x[:, perm], x[:, perm], x[:, perm])[0], out[:, perm], atol=1e-6))

# ----------------------------------------------------------------------
# 14.3 A small masked language model that discovers contacts
# ----------------------------------------------------------------------

import numpy as np
rng = np.random.default_rng(0)
L, MASK = 24, 4
pairs = [(2 + i, 21 - i) for i in range(6)]
def batch(n):
    s = rng.integers(0, 4, (n, L))
    for i, j in pairs:
        s[:, j] = 3 - s[:, i]                              # A-U and C-G with codes 0..3
    return torch.tensor(s)

class TinyBERT(nn.Module):
    def __init__(self, d=48, heads=2, layers=2):
        super().__init__()
        self.tok, self.pos = nn.Embedding(5, d), nn.Embedding(L, d)
        self.attn = nn.ModuleList(nn.MultiheadAttention(d, heads, batch_first=True) for _ in range(layers))
        self.mlp = nn.ModuleList(nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)) for _ in range(layers))
        self.n1 = nn.ModuleList(nn.LayerNorm(d) for _ in range(layers))
        self.n2 = nn.ModuleList(nn.LayerNorm(d) for _ in range(layers))
        self.out = nn.Linear(d, 4)
    def forward(self, s):
        h, maps = self.tok(s) + self.pos(torch.arange(L)), []
        for att, mlp, n1, n2 in zip(self.attn, self.mlp, self.n1, self.n2):
            z = n1(h); a, w = att(z, z, z, average_attn_weights=False)
            h = h + a; h = h + mlp(n2(h)); maps.append(w)
        return self.out(h), torch.stack(maps, 1)           # maps: (n, layers, heads, L, L)

torch.manual_seed(0)
net = TinyBERT()
opt = torch.optim.AdamW(net.parameters(), lr=2e-3)
for step in range(1500):
    s = batch(128); m = torch.rand(s.shape) < 0.15
    logits, _ = net(s.masked_fill(m, MASK))
    loss = F.cross_entropy(logits[m], s[m])
    opt.zero_grad(); loss.backward(); opt.step()

net.eval()
with torch.no_grad():
    s = batch(500); stem = [i for p in pairs for i in p]; loop = [i for i in range(L) if i not in stem]
    acc = {}
    for name, cols in (("stem", stem), ("unpaired", loop)):
        hit = []
        for c in cols:
            t = s.clone(); t[:, c] = MASK
            hit.append((net(t)[0][:, c].argmax(-1) == s[:, c]).float().mean().item())
        acc[name] = np.mean(hit)
print({k: round(float(v), 3) for k, v in acc.items()}, " chance = 0.25")

with torch.no_grad():
    A = torch.zeros(L, L)                                  # attention of the masked position
    for c in range(L):
        t = batch(200); t[:, c] = MASK
        A[c] = net(t)[1].mean(0)[:, :, c].amax((0, 1))     # strongest layer and head
partner = {i: j for i, j in pairs} | {j: i for i, j in pairs}
found = sum(int(A[i].argmax()) == j for i, j in partner.items())
print(f"strongest attention is on the true partner for {found} of {len(partner)} stem positions")
