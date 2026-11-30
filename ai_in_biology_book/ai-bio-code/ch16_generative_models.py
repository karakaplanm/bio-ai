"""Chapter 16: Generative Models

Listings from "Artificial Intelligence in Biology" (ai_in_biology.typ).
"""

# ----------------------------------------------------------------------
# 16.2 Language models as generators
# ----------------------------------------------------------------------

import numpy as np
from collections import defaultdict
rng = np.random.default_rng(0)
def real(L=300):
    return "".join(rng.choice(list("AG")) if i % 3 == 0 else rng.choice(list("ACGT")) for i in range(L))
train = [real() for _ in range(300)]
def fit(k):
    c = defaultdict(lambda: np.ones(4) * 0.1)
    for s in train:
        for i in range(k, len(s)):
            c[s[i-k:i]]["ACGT".index(s[i])] += 1
    return c
def generate(c, k, L=300):
    s = train[0][:k]
    while len(s) < L:
        p = c[s[-k:]] if k else c[""]
        s += "ACGT"[rng.choice(4, p=p / p.sum())]
    return s
def periodicity(seqs):                        # purine fraction in the best phase minus the others
    out = []
    for s in seqs:
        r = np.array([ch in "AG" for ch in s])
        f = sorted(r[p::3].mean() for p in range(3))
        out.append(f[2] - (f[0] + f[1]) / 2)
    return np.mean(out)
print("real      :", round(periodicity([real() for _ in range(100)]), 2))
for k in (0, 2, 5):
    c = fit(k)
    print(f"order k={k}:", round(periodicity([generate(c, k) for _ in range(100)]), 2))

# ----------------------------------------------------------------------
# 16.4 Diffusion, small enough to see
# ----------------------------------------------------------------------

import torch, torch.nn as nn
torch.manual_seed(0)
def spiral(n):
    t = 3 * np.pi * torch.sqrt(torch.rand(n)) + 1.0
    return torch.stack([t * torch.cos(t), t * torch.sin(t)], 1) / 6 + 0.02 * torch.randn(n, 2)
T = 100
beta = torch.linspace(1e-4, 0.08, T)
abar = torch.cumprod(1 - beta, 0)

def features(t):                              # sinusoidal time encoding
    f = 2.0 ** torch.arange(6) * np.pi
    a = (t[:, None] / T) * f
    return torch.cat([a.sin(), a.cos()], 1)
net = nn.Sequential(nn.Linear(14, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(),
                    nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 2))
opt = torch.optim.Adam(net.parameters(), lr=2e-3)
steps = 6000
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
for step in range(steps):
    x0 = spiral(512); t = torch.randint(0, T, (512,)); eps = torch.randn_like(x0)
    xt = abar[t, None].sqrt() * x0 + (1 - abar[t, None]).sqrt() * eps
    loss = ((net(torch.cat([xt, features(t.float())], 1)) - eps) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()

@torch.no_grad()
def sample(n):
    x = torch.randn(n, 2); snaps = {T: x}
    for t in reversed(range(T)):
        e = net(torch.cat([x, features(torch.full((n,), float(t)))], 1))
        x = (x - beta[t] / (1 - abar[t]).sqrt() * e) / (1 - beta[t]).sqrt()
        if t > 0:
            x = x + beta[t].sqrt() * torch.randn_like(x)
        snaps[t] = x
    return snaps
snaps = sample(600)
ref = spiral(5000)
dist = lambda a: torch.cdist(a, ref).min(1).values.median().item()
print(f"median distance to the spiral: noise {dist(snaps[T]):.3f}  t=25 {dist(snaps[25]):.3f}  t=8 {dist(snaps[8]):.3f}  final {dist(snaps[0]):.3f}")
