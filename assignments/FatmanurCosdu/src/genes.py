"""Alt tip başına bire-karşı-diğerleri prob sıralaması ve (varsa) prob -> gen sembolü eşlemesi.

NOT: Bu sıralama TÜM veri üzerindedir ve yalnızca biyolojik yorum içindir; model performansı buradan raporlanmaz.
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata


def one_vs_rest_auc(X, y, cls):
    """Her prob için `cls` ile diğerleri arasındaki AUC (Mann-Whitney U / (n1*n0))."""
    ranks = rankdata(X, axis=0)
    m = y == cls
    n1, n0 = m.sum(), (~m).sum()
    u = ranks[m].sum(axis=0) - n1 * (n1 + 1) / 2
    return u / (n1 * n0)


def rank_table(X, y, probes, classes, top=10, sel_freq=None):
    rows = []
    for c in classes:
        auc = one_vs_rest_auc(X, y, c)
        m = y == c
        diff = X[m].mean(axis=0) - X[~m].mean(axis=0)  # log2 ölçekte ortalama fark = log2 fold change
        order = np.argsort(-np.abs(auc - 0.5))[:top]
        for r, i in enumerate(order, 1):
            rows.append(
                {
                    "subtype": c,
                    "rank": r,
                    "probe": probes[i],
                    "auc_vs_rest": round(float(auc[i]), 4),
                    "direction": "up" if auc[i] > 0.5 else "down",
                    "log2_diff": round(float(diff[i]), 3),
                    "cv_selection_freq": None if sel_freq is None else round(float(sel_freq[i]), 3),
                }
            )
    return pd.DataFrame(rows)


def load_annotation(path):
    """GEO GPL96 annot / soft tablosunu veya basit bir ID-Gene Symbol CSV'sini oku."""
    import gzip

    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", errors="ignore") as f:
        lines = [ln for ln in f if not ln.startswith(("^", "!", "#"))]
    from io import StringIO

    text = "".join(lines)
    sep = "\t" if text.count("\t") > text.count(",") else ","
    df = pd.read_csv(StringIO(text), sep=sep, low_memory=False)
    id_col = next(c for c in df.columns if c.strip().lower() in ("id", "probe set id", "probeset id", "probe"))
    sym_col = next(c for c in df.columns if "gene symbol" in c.strip().lower() or c.strip().lower() == "symbol")
    ann = df[[id_col, sym_col]].rename(columns={id_col: "probe", sym_col: "gene_symbol"})
    ann["gene_symbol"] = ann["gene_symbol"].fillna("").astype(str)
    loc_col = next((c for c in df.columns if c.strip().lower() == "chromosome location"), None)
    if loc_col is not None:
        ann["chr_loc"] = df[loc_col].fillna("").astype(str).values
    return ann


def add_symbols(table, ann):
    out = table.merge(ann, on="probe", how="left")
    out["gene_symbol"] = out["gene_symbol"].fillna("")
    out.loc[out["gene_symbol"] == "", "gene_symbol"] = "(anotasyonsuz)"
    return out


def stable_table(X, y, probes, classes, sel_freq, min_freq=0.9, top=30):
    """Modelin gerçekten kullandığı problar: CV katlarının >= min_freq'inde seçilenler (ANOVA F'e göre sıralı).
    `best_subtype`: o probun en güçlü bire-karşı-diğerleri ayrımı yaptığı alt tip."""
    from sklearn.feature_selection import f_classif

    f, _ = f_classif(X, y)
    aucs = np.vstack([one_vs_rest_auc(X, y, c) for c in classes])  # (sınıf, prob)
    dev = np.abs(aucs - 0.5)
    best = dev.argmax(axis=0)
    keep = np.where(sel_freq >= min_freq)[0]
    keep = keep[np.argsort(-f[keep])][:top]
    rows = [
        {
            "probe": probes[i],
            "anova_F_full_data": round(float(f[i]), 1),
            "cv_selection_freq": round(float(sel_freq[i]), 3),
            "best_subtype": classes[best[i]],
            "auc_vs_rest_best_subtype": round(float(aucs[best[i], i]), 4),
        }
        for i in keep
    ]
    return pd.DataFrame(rows), int((sel_freq >= min_freq).sum())


def _chrom(loc):
    import re

    m = re.match(r"^(\d+|X|Y)(?=[pq]|$)", str(loc).strip())
    return m.group(1) if m else None


def chromosome_enrichment(X, y, probes, classes, ann, top=50):
    """KESIFSEL: her alt tip ve yon (up/down) icin ilk `top` probun hangi kromozomda toplandigi (Fisher, tek tarafli).
    Birim probtur (ayni gen birden fazla probla temsil edilebilir, bagimsizlik varsayimi tam degildir).
    Bonferroni: tum alt tip x yon x kromozom testleri uzerinden."""
    from scipy.stats import fisher_exact

    a = ann.copy()
    a["chr"] = a["chr_loc"].map(_chrom)
    idx = {p: i for i, p in enumerate(probes)}
    a = a[a.probe.isin(idx)].dropna(subset=["chr"]).copy()
    a["i"] = a.probe.map(idx)
    chroms = [str(c) for c in range(1, 23)] + ["X", "Y"]
    bg_total = len(a)
    bg_chr = a["chr"].value_counts().to_dict()
    n_tests = len(classes) * 2 * len(chroms)
    rows = []
    for c in classes:
        auc = one_vs_rest_auc(X, y, c)
        for direction, order in (("up", np.argsort(-(auc - 0.5))[:top]), ("down", np.argsort(auc - 0.5)[:top])):
            sel = a[a.i.isin(order)]
            n = len(sel)
            for ch in chroms:
                k = int((sel["chr"] == ch).sum())
                K = bg_chr.get(ch, 0)
                if k < 2:
                    continue
                p = fisher_exact([[k, n - k], [K - k, bg_total - K - (n - k)]], alternative="greater")[1]
                rows.append({"subtype": c, "direction": direction, "chromosome": ch, "k_in_top": k, "n_top": n,
                             "background_fraction": round(K / bg_total, 4), "p_value": p,
                             "p_bonferroni": min(1.0, p * n_tests)})
    return pd.DataFrame(rows).sort_values("p_value").reset_index(drop=True)


def positive_controls(X, y, probes, classes, ann, cls, genes):
    """Onceden bilinen alt tip genlerinin bire-karsi-digerleri AUC'si ve 22.283 prob icindeki sirasi (|AUC-0.5|)."""
    auc = one_vs_rest_auc(X, y, cls)
    rank = pd.Series(np.abs(auc - 0.5)).rank(ascending=False).to_numpy()
    idx = {p: i for i, p in enumerate(probes)}
    rows = []
    for _, r in ann.iterrows():
        syms = str(r.gene_symbol).split("///")
        for g in genes:
            if g in syms and r.probe in idx:
                i = idx[r.probe]
                rows.append({"subtype": cls, "gene": g, "probe": r.probe, "auc_vs_rest": round(float(auc[i]), 3),
                             "rank_of_22283": int(rank[i])})
    return pd.DataFrame(rows).sort_values(["gene", "rank_of_22283"])
