"""Chapter 15: Graphs, Molecules and Symmetry

Listings from "Artificial Intelligence in Biology" (ai_in_biology.typ).
"""

# ----------------------------------------------------------------------
# 15.2 A graph network in plain PyTorch
# ----------------------------------------------------------------------

import torch, torch.nn as nn, numpy as np, itertools
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen
RDLogger.DisableLog("rdApp.*")
cores = ["c1ccc({a})cc1{b}", "c1cc({a})ncc1{b}", "C1CCN({a})CC1{b}", "c1cc({a})sc1{b}", "C1CC({a})OC1{b}"]
subs = ["C", "CC", "C(C)C", "CO", "C(=O)O", "C(=O)N", "CCl", "C(F)(F)F", "CC#N", "CCO", "CCN", "c9ccccc9", "C9CC9", "CSC", "CCCC", "C(=O)C"]
smiles = sorted({Chem.CanonSmiles(c.format(a=a, b=b)) for c in cores for a, b in itertools.product(subs, subs)})
mols = [Chem.MolFromSmiles(s) for s in smiles]
y = torch.tensor([Crippen.MolLogP(m) for m in mols], dtype=torch.float32)
print(len(mols), "molecules, e.g.", smiles[10], " logP range %.1f to %.1f" % (y.min(), y.max()))

elements = ["C", "N", "O", "S", "F", "Cl"]
def atom_features(a):
    return [a.GetSymbol() == e for e in elements] + [a.GetIsAromatic(), a.GetTotalNumHs() / 3, a.GetDegree() / 4]
def collate(ms):
    feats, src, dst, gid, off = [], [], [], [], 0
    for g, m in enumerate(ms):
        feats += [atom_features(a) for a in m.GetAtoms()]
        for b in m.GetBonds():
            i, j = b.GetBeginAtomIdx() + off, b.GetEndAtomIdx() + off
            src += [i, j]; dst += [j, i]
        gid += [g] * m.GetNumAtoms(); off += m.GetNumAtoms()
    return (torch.tensor(feats, dtype=torch.float32), torch.tensor(src), torch.tensor(dst), torch.tensor(gid), len(ms))

class GNN(nn.Module):
    def __init__(self, d=48, rounds=3):
        super().__init__()
        self.inp = nn.Linear(len(elements) + 3, d)
        self.msg = nn.ModuleList(nn.Linear(2 * d, d) for _ in range(rounds))
        self.upd = nn.ModuleList(nn.Linear(2 * d, d) for _ in range(rounds))
        self.out = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
    def forward(self, x, src, dst, gid, n):
        h = torch.relu(self.inp(x))
        for M, U in zip(self.msg, self.upd):
            m = torch.relu(M(torch.cat([h[src], h[dst]], 1)))
            agg = torch.zeros_like(h).index_add(0, dst, m)          # sum over neighbors
            h = h + torch.relu(U(torch.cat([h, agg], 1)))
        return torch.zeros(n, 1).index_add(0, gid, self.out(h))[:, 0]  # sum over atoms

test_core = Chem.MolFromSmarts("c1cccs1")                             # thiophenes held out
is_test = np.array([m.HasSubstructMatch(test_core) for m in mols])
tr, te = np.where(~is_test)[0], np.where(is_test)[0]
torch.manual_seed(0); rng = np.random.default_rng(0)
net = GNN(); opt = torch.optim.AdamW(net.parameters(), lr=2e-3)
mu = y[tr].mean()
for ep in range(60):
    for idx in np.array_split(rng.permutation(tr), len(tr) // 32):
        loss = ((net(*collate([mols[i] for i in idx])) - (y[idx] - mu)) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
def rmse(idx):
    with torch.no_grad():
        return ((net(*collate([mols[i] for i in idx])) + mu - y[idx]) ** 2).mean().sqrt().item()
print(f"train {len(tr)} RMSE {rmse(tr):.2f}   new scaffold {len(te)} RMSE {rmse(te):.2f}   "
      f"predicting the mean {((y[te] - mu) ** 2).mean().sqrt():.2f}")

# ----------------------------------------------------------------------
# 15.3 Permutation invariance, checked
# ----------------------------------------------------------------------

m = mols[10]
order = list(np.random.default_rng(1).permutation(m.GetNumAtoms()))
shuffled = Chem.RenumberAtoms(m, [int(i) for i in order])
with torch.no_grad():
    a, b = net(*collate([m])).item(), net(*collate([shuffled])).item()
print("same prediction after renumbering the atoms:", abs(a - b) < 1e-4)
