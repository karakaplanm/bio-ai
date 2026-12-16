from __future__ import annotations
from __future__ import annotations
from pathlib import Path
import re
import gzip
import io
import requests
import pandas as pd

HEADERS = {"User-Agent": "Mozilla/5.0"}


def fetch_series_matrix(gse: str, raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download and cache a GEO series_matrix.txt.gz file, returning metadata and expression matrix."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache_path = raw_dir / f"{gse}_series_matrix.txt.gz"

    if not cache_path.exists():
        base = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{gse[:-3]}nnn/{gse}/matrix/"
        r = requests.get(base, headers=HEADERS, timeout=60)
        r.raise_for_status()
        fname = [
            x for x in re.findall(r'href="([^"?/][^"]*)"', r.text)
            if x.endswith("series_matrix.txt.gz")
        ][0]
        resp = requests.get(base + fname, headers=HEADERS, timeout=600)
        resp.raise_for_status()
        cache_path.write_bytes(resp.content)

    txt = gzip.decompress(cache_path.read_bytes()).decode("utf-8", "replace")
    lines = txt.splitlines()
    rows: dict[str, list[list[str]]] = {}
    tbl_start = 0

    for i, line in enumerate(lines):
        if line.startswith("!series_matrix_table_begin"):
            tbl_start = i + 1
            break
        if line.startswith("!Sample_"):
            p = [x.strip('"') for x in line.split("\t")]
            rows.setdefault(p[0], []).append(p[1:])

    meta = pd.DataFrame({
        "gsm": rows["!Sample_geo_accession"][0],
        "title": rows["!Sample_title"][0],
        "platform": rows["!Sample_platform_id"][0],
    })
    for vals in rows.get("!Sample_characteristics_ch1", []):
        key = vals[0].split(":")[0].strip().lower().replace(" ", "_")
        meta[key] = [v.split(":", 1)[-1].strip() for v in vals]

    tbl_end = next(
        i for i in range(tbl_start, len(lines))
        if lines[i].startswith("!series_matrix_table_end")
    )
    expr = pd.read_csv(
        io.StringIO("\n".join(lines[tbl_start:tbl_end])), sep="\t", index_col=0
    )
    expr.columns = [c.strip('"') for c in expr.columns]
    return meta, expr


def fetch_platform_annotation(gpl: str, raw_dir: Path) -> dict[str, str]:
    """Download and cache GEO platform annotation (.annot.gz) and return unambiguous probe-to-HGNC map."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache_path = raw_dir / f"{gpl}.annot.gz"

    if not cache_path.exists():
        base = f"https://ftp.ncbi.nlm.nih.gov/geo/platforms/{gpl[:-3]}nnn/{gpl}/annot/"
        r = requests.get(base, headers=HEADERS, timeout=60)
        r.raise_for_status()
        fname = [
            x for x in re.findall(r'href="([^"?/][^"]*)"', r.text)
            if x.endswith(".annot.gz")
        ][0]
        resp = requests.get(base + fname, headers=HEADERS, timeout=600)
        resp.raise_for_status()
        cache_path.write_bytes(resp.content)

    txt = gzip.decompress(cache_path.read_bytes()).decode("utf-8", "replace")
    lines = [l for l in txt.splitlines() if not l.startswith(("#", "^", "!"))]
    annot = pd.read_csv(io.StringIO("\n".join(lines)), sep="\t", low_memory=False)
    sym_col = [c for c in annot.columns if "gene symbol" in c.lower()][0]

    sub = annot[["ID", sym_col]].dropna().copy()
    sub["ID"] = sub["ID"].astype(str).str.strip()
    sub = sub[~sub[sym_col].astype(str).str.contains("///", regex=False)]
    sub["symbol"] = sub[sym_col].astype(str).str.strip()
    sub = sub[(sub["symbol"] != "") & (sub["symbol"] != "---")]
    return dict(zip(sub["ID"], sub["symbol"]))


