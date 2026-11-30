"""Chapter 18: Epigenomics and Hidden Markov Models

Listings from "Artificial Intelligence in Biology" (ai_in_biology.typ).
"""

# ----------------------------------------------------------------------
# 18.3 A small ChromHMM
# ----------------------------------------------------------------------

import numpy as np
from itertools import permutations
rng = np.random.default_rng(0)
marks = ["K4me3", "K27ac", "K4me1", "K36me3", "K27me3"]
names = ["promoter", "enhancer", "transcribed", "quiet"]
E = np.array([[.90, .80, .30, .05, .05],
              [.10, .70, .85, .05, .05],
              [.02, .05, .10, .80, .03],
              [.02, .02, .03, .02, .10]])
A = np.full((4, 4), 0.02); np.fill_diagonal(A, 0.94)
N = 6000
z = np.zeros(N, int)
for i in range(1, N):
    z[i] = rng.choice(4, p=A[z[i-1]])
X = (rng.random((N, 5)) < E[z]).astype(float)

def log_emission(X, E):
    return X @ np.log(E).T + (1 - X) @ np.log(1 - E).T

def forward_backward(X, A, E, pi):
    B = np.exp(log_emission(X, E)); n, K = B.shape
    f, b, c = np.zeros((n, K)), np.ones((n, K)), np.zeros(n)
    f[0] = pi * B[0]; c[0] = f[0].sum(); f[0] /= c[0]
    for i in range(1, n):
        f[i] = (f[i-1] @ A) * B[i]; c[i] = f[i].sum(); f[i] /= c[i]
    for i in range(n - 2, -1, -1):
        b[i] = (A @ (B[i+1] * b[i+1])) / c[i+1]
    xi = (f[:-1, :, None] * A * (B[1:] * b[1:])[:, None, :] / c[1:, None, None]).sum(0)
    return f * b, xi, np.log(c).sum()

def baum_welch(X, K, iters=60, seed=0):
    r = np.random.default_rng(seed)
    E = r.uniform(.2, .8, (K, X.shape[1])); A = np.full((K, K), .1 / (K - 1)); np.fill_diagonal(A, .9)
    pi = np.ones(K) / K
    for _ in range(iters):
        g, xi, ll = forward_backward(X, A, E, pi)
        E = np.clip((g.T @ X) / g.sum(0)[:, None], 1e-3, 1 - 1e-3)
        A = xi / xi.sum(1, keepdims=True); pi = g[0] / g[0].sum()
    return A, E, pi, ll
fits = [baum_welch(X, 4, seed=s) for s in range(6)]
print("log-likelihood of six random starts:", [int(f[3]) for f in fits])
A2, E2, pi2, _ = max(fits, key=lambda f: f[3])
g, _, _ = forward_backward(X, A2, E2, pi2)
lab = g.argmax(1)
best = max(permutations(range(4)), key=lambda p: (np.array(p)[lab] == z).mean())
print("agreement with the true states:", round((np.array(best)[lab] == z).mean(), 3))
inv = np.argsort(best)
print("learned emissions, state = most similar true state"); print(" " * 12, *[f"{m:>7s}" for m in marks])
for k in range(4):
    print(f"{names[k]:12s}", *[f"{v:7.2f}" for v in E2[inv[k]]])

alone = log_emission(X, E).argmax(1)
def viterbi(X, A, E, pi):
    L, lA = log_emission(X, E), np.log(A); n, K = L.shape
    v = np.log(pi) + L[0]; back = np.zeros((n, K), int)
    for i in range(1, n):
        m = v[:, None] + lA; back[i] = m.argmax(0); v = m.max(0) + L[i]
    path = [v.argmax()]
    for i in range(n - 1, 0, -1): path.append(back[i, path[-1]])
    return np.array(path[::-1])
vit = viterbi(X, A, E, np.ones(4) / 4)
print(f"true parameters: each bin alone {(alone == z).mean():.3f}, Viterbi path {(vit == z).mean():.3f}")
