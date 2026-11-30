"""Chapter 11: A Neural Network from Scratch

Listings from "Artificial Intelligence in Biology" (ai_in_biology.typ).
"""

# ----------------------------------------------------------------------
# 11.2 Backpropagation is the chain rule
# ----------------------------------------------------------------------

import numpy as np
rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, (400, 2))                   # activity of two genes
y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(float)[:, None]   # XOR phenotype

W1 = rng.normal(0, 0.5, (2, 16)); b1 = np.zeros(16)
W2 = rng.normal(0, 0.5, (16, 1)); b2 = np.zeros(1)

def forward(X):
    A1 = np.tanh(X @ W1 + b1)
    return A1, 1 / (1 + np.exp(-(A1 @ W2 + b2)))

lr, history = 1.0, []
for epoch in range(1501):
    A1, p = forward(X)
    loss = -np.mean(y * np.log(p + 1e-9) + (1 - y) * np.log(1 - p + 1e-9))
    history.append(loss)
    d2 = (p - y) / len(X)                          # gradient at the output
    d1 = (d2 @ W2.T) * (1 - A1 ** 2)               # pushed back through tanh
    W2 -= lr * A1.T @ d2;  b2 -= lr * d2.sum(0)
    W1 -= lr * X.T @ d1;   b1 -= lr * d1.sum(0)
    if epoch % 500 == 0:
        print(f"epoch {epoch:4d}  loss {loss:.3f}  accuracy {((p > .5) == y).mean():.3f}")

Xn = rng.uniform(-1, 1, (2000, 2))
yn = ((Xn[:, 0] > 0) ^ (Xn[:, 1] > 0))[:, None]
print("accuracy on new points:", round(((forward(Xn)[1] > .5) == yn).mean(), 3))

# ----------------------------------------------------------------------
# 11.3 Check your gradients
# ----------------------------------------------------------------------

def loss_of():
    p = forward(X)[1]
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
A1, p = forward(X)
analytic = (X.T @ (((p - y) / len(X) @ W2.T) * (1 - A1 ** 2)))[0, 3]
eps = 1e-5
W1[0, 3] += eps; up = loss_of()
W1[0, 3] -= 2 * eps; down = loss_of()
W1[0, 3] += eps
print(f"analytic {analytic:.8f}   numerical {(up - down) / (2 * eps):.8f}")
