"""Chapter 12: PyTorch and the Craft of Training

Listings from "Artificial Intelligence in Biology" (ai_in_biology.typ).
"""

# ----------------------------------------------------------------------
# 12.1 Autograd
# ----------------------------------------------------------------------

import torch
w = torch.tensor([2.0, -1.0], requires_grad=True)
x = torch.tensor([3.0, 4.0])
loss = (w @ x - 1.0) ** 2
loss.backward()
print("loss", loss.item(), " gradient", w.grad.tolist())   # by hand: 2 * (w.x - 1) * x

# ----------------------------------------------------------------------
# 12.2 The standard loop
# ----------------------------------------------------------------------

import torch.nn as nn, numpy as np
torch.manual_seed(0)
def make(n):
    X = torch.randn(n, 20)
    y = torch.sin(2 * X[:, 0]) + X[:, 1] * X[:, 2] + 0.3 * torch.randn(n)
    return X, y
Xtr, ytr = make(800); Xva, yva = make(400); Xte, yte = make(2000)

def build(dropout):
    return nn.Sequential(nn.Linear(20, 128), nn.ReLU(), nn.Dropout(dropout),
                         nn.Linear(128, 128), nn.ReLU(), nn.Dropout(dropout),
                         nn.Linear(128, 1))

def train(dropout, weight_decay, epochs=150):
    torch.manual_seed(1)
    net = build(dropout)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=weight_decay)
    log, best, best_state = [], 1e9, None
    for ep in range(epochs):
        net.train()
        for idx in torch.randperm(len(Xtr)).split(32):
            opt.zero_grad()
            loss = ((net(Xtr[idx])[:, 0] - ytr[idx]) ** 2).mean()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            tr = ((net(Xtr)[:, 0] - ytr) ** 2).mean().item()
            va = ((net(Xva)[:, 0] - yva) ** 2).mean().item()
        log.append((tr, va))
        if va < best:                                 # early stopping: keep the best weights
            best, best_ep = va, ep
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
    last = ((net(Xte)[:, 0] - yte) ** 2).mean().item()
    net.load_state_dict(best_state)
    return log, best_ep, last, ((net(Xte)[:, 0] - yte) ** 2).mean().item()

print("test error of predicting the mean:", round(yte.var().item(), 2))
for d, wd in [(0.0, 0.0), (0.4, 0.1)]:
    log, ep, last, early = train(d, wd)
    print(f"dropout {d} decay {wd}: final train {log[-1][0]:.2f}, test at end {last:.2f}, "
          f"test at best epoch ({ep}) {early:.2f}")
