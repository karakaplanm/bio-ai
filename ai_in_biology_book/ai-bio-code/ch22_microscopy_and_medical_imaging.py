"""Chapter 22: Microscopy and Medical Imaging

Listings from "Artificial Intelligence in Biology" (ai_in_biology.typ).
"""

# ----------------------------------------------------------------------
# 22.2 Segmentation with a small U-Net
# ----------------------------------------------------------------------

import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
rng = np.random.default_rng(0); torch.manual_seed(0); N = 64
yy, xx = np.mgrid[:N, :N]
def image():
    mask = np.zeros((N, N), bool); img = np.zeros((N, N))
    for _ in range(rng.integers(4, 9)):
        cy, cx = rng.uniform(6, N - 6, 2); a, b = rng.uniform(4, 8, 2); th = rng.uniform(0, np.pi)
        u, v = (xx - cx) * np.cos(th) + (yy - cy) * np.sin(th), -(xx - cx) * np.sin(th) + (yy - cy) * np.cos(th)
        m = (u / a) ** 2 + (v / b) ** 2 < 1
        img[m] = np.maximum(img[m], rng.uniform(0.35, 0.9)); mask |= m
    tilt = rng.uniform(-1, 1, 2)                               # uneven background light
    light = 0.5 * (tilt[0] * xx + tilt[1] * yy) / N
    return img + light - light.min() + rng.normal(0, 0.18, (N, N)), mask
def batch(n):
    d = [image() for _ in range(n)]
    X = torch.tensor(np.stack([i for i, _ in d]), dtype=torch.float32)[:, None]
    X = (X - X.mean((2, 3), keepdim=True)) / X.std((2, 3), keepdim=True)
    return X, torch.tensor(np.stack([m for _, m in d]), dtype=torch.float32)[:, None]

def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
class UNet(nn.Module):
    def __init__(self, c=12):
        super().__init__()
        self.d1, self.d2, self.mid = block(1, c), block(c, 2 * c), block(2 * c, 4 * c)
        self.u2, self.u1, self.out = block(6 * c, 2 * c), block(3 * c, c), nn.Conv2d(c, 1, 1)
    def forward(self, x):
        a = self.d1(x); b = self.d2(F.max_pool2d(a, 2)); m = self.mid(F.max_pool2d(b, 2))
        b = self.u2(torch.cat([b, F.interpolate(m, scale_factor=2)], 1))      # skip connection
        return self.out(self.u1(torch.cat([a, F.interpolate(b, scale_factor=2)], 1)))

Xtr, Ytr = batch(300); Xte, Yte = batch(100)
net = UNet(); opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
for ep in range(15):
    net.train()
    for idx in torch.randperm(len(Xtr)).split(20):
        loss = F.binary_cross_entropy_with_logits(net(Xtr[idx]), Ytr[idx])
        opt.zero_grad(); loss.backward(); opt.step()
net.eval()
dice = lambda p, y: (2 * (p * y).sum((1, 2, 3)) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)))).mean().item()
with torch.no_grad():
    pred = (net(Xte) > 0).float()
best_t = max(np.linspace(-1, 2, 31), key=lambda t: dice((Xtr > t).float(), Ytr))
print(f"best global threshold: Dice {dice((Xte > best_t).float(), Yte):.3f}    small U-Net: Dice {dice(pred, Yte):.3f}")

# ----------------------------------------------------------------------
# 22.3 Shortcuts
# ----------------------------------------------------------------------

def scan(n, marker_rate_sick, marker_rate_well):
    y = rng.integers(0, 2, n); X = rng.normal(0, 1, (n, 1, 24, 24))
    X[y == 1, 0, 8:16, 8:16] += 0.35                                  # weak real sign
    mark = rng.random(n) < np.where(y == 1, marker_rate_sick, marker_rate_well)
    X[mark, 0, :3, :3] += 3                                           # scanner marker
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
from sklearn.metrics import roc_auc_score
def fit(X, y):
    torch.manual_seed(0)
    m = nn.Sequential(nn.Flatten(), nn.Linear(576, 1)); o = torch.optim.AdamW(m.parameters(), lr=1e-2, weight_decay=.1)
    for _ in range(200):
        l = F.binary_cross_entropy_with_logits(m(X)[:, 0], y); o.zero_grad(); l.backward(); o.step()
    return lambda Z: m(Z)[:, 0].detach()
Xa, ya = scan(3000, .9, .1)
same, other, flipped = scan(2000, .9, .1), scan(2000, .5, .5), scan(2000, .1, .9)
f = fit(Xa, ya)
masked = lambda X: torch.cat([torch.zeros_like(X[:, :, :3]), X[:, :, 3:]], 2)      # crop the top rows
g = fit(masked(Xa), ya)
for name, (X, y) in [("same hospital", same), ("other hospital", other), ("marker reversed", flipped)]:
    print(f"{name:16s} AUC {roc_auc_score(y, f(X)):.2f}    trained with the corner masked {roc_auc_score(y, g(masked(X))):.2f}")
