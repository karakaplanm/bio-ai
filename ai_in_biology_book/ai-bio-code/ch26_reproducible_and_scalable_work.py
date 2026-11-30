"""Chapter 26: Reproducible and Scalable Work

Listings from "Artificial Intelligence in Biology" (ai_in_biology.typ).
"""

# ----------------------------------------------------------------------
# 26.2 Data you can trust
# ----------------------------------------------------------------------

import hashlib, tempfile, pathlib
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
d = pathlib.Path(tempfile.mkdtemp()); p = d / "counts.csv"
p.write_text("gene,s1,s2\nACTB,120,98\n"); before = sha256(p)
p.write_text("gene,s1,s2\nACTB,120,99\n")
print(before[:16], sha256(p)[:16], "unchanged" if before == sha256(p) else "FILE CHANGED")

# ----------------------------------------------------------------------
# 26.5 Will it fit?
# ----------------------------------------------------------------------

def weights_gb(params, bytes_per=4, training=True):
    return params * bytes_per * (4 if training else 1) / 1e9       # weights + grads + 2 Adam states
for name, P in [("35 M", 35e6), ("650 M", 650e6), ("3 B", 3e9), ("15 B", 15e9)]:
    print(f"{name:6s} inference 16-bit {weights_gb(P, 2, False):6.1f} GB    full training 32-bit {weights_gb(P):6.1f} GB + activations")
