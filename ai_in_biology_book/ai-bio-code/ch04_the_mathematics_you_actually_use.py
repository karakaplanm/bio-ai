"""Chapter 4: The Mathematics You Actually Use

Listings from "Artificial Intelligence in Biology" (ai_in_biology.typ).
"""

# ----------------------------------------------------------------------
# 4.1 Vectors and similarity
# ----------------------------------------------------------------------

import numpy as np
a = np.array([4.0, 0.0, 2.0])      # expression of three genes in cell A
b = np.array([8.0, 0.0, 4.0])      # same pattern, twice the depth
c = np.array([0.0, 5.0, 0.0])      # a different pattern

cos = lambda u, v: u @ v / (np.linalg.norm(u) * np.linalg.norm(v))
print("A-B:", round(cos(a, b), 3), " distance:", round(np.linalg.norm(a - b), 3))
print("A-C:", round(cos(a, c), 3), " distance:", round(np.linalg.norm(a - c), 3))

# ----------------------------------------------------------------------
# 4.3 Probability and Bayes
# ----------------------------------------------------------------------

def ppv(sens, spec, prev):
    true_pos = sens * prev
    false_pos = (1 - spec) * (1 - prev)
    return true_pos / (true_pos + false_pos)

for prev in (0.5, 0.1, 0.01, 0.001):
    print(f"prevalence {prev:6.3f}  ->  P(disease | positive) = {ppv(0.90, 0.95, prev):.3f}")

# ----------------------------------------------------------------------
# 4.6 Going downhill: gradient descent
# ----------------------------------------------------------------------

k, n = 7, 10
def grad(p):                      # derivative of the negative log-likelihood
    return -(k / p) + (n - k) / (1 - p)

p = 0.2
for step in range(1, 61):
    p -= 0.005 * grad(p)
    if step in (1, 5, 20, 60):
        print(f"step {step:2d}  p = {p:.4f}")

# ----------------------------------------------------------------------
# 4.7 Information: measuring surprise
# ----------------------------------------------------------------------

def entropy(p):
    p = np.asarray(p, float)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())

for name, col in [("uniform", [.25, .25, .25, .25]), ("purine", [.5, 0, .5, 0]),
                  ("mostly A", [.91, .03, .03, .03]), ("always A", [1, 0, 0, 0])]:
    print(f"{name:9s} entropy {abs(entropy(col)):.2f} bits   information {2 - entropy(col):.2f} bits")
