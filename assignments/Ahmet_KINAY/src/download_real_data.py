"""
Real COI Dataset Builder (NCBI GenBank)
=======================================
Downloads REAL mitochondrial COI (cox1) barcode sequences for six insect orders
from NCBI GenBank via the public E-utilities API and writes:

    data/insect_phylogeny_data.csv
    data/insect_coi_sequences.fasta

Quality control applied to every record:
  1. The NCBI taxonomic lineage must contain the requested order.
  2. Only identified species (no "sp.", "cf.", "aff.", BOLD bins, hybrids).
  3. Length 600-700 bp after removing gaps; <= 1% ambiguous bases (N, R, Y ...).
  4. Must translate without internal stop codons in at least one forward frame
     using the invertebrate mitochondrial code (NCBI table 5). Sequences that
     fail are likely NUMTs (nuclear pseudogenes) or sequencing errors.
  5. Identical sequences are removed.
  6. Diversity caps: max 3 sequences per species and 12 per genus, so that a
     few heavily sequenced genera (e.g. Drosophila, Anopheles) do not dominate.

Usage:
    python src/download_real_data.py                 # default: 200 per order
    python src/download_real_data.py --per-order 150
"""

import os
import sys
import time
import random
import argparse
import urllib.parse
import urllib.request
from io import StringIO

import pandas as pd
from Bio import SeqIO
from Bio.Seq import Seq

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
TOOL = "bio_ai_coi_classifier"

ORDERS = ["Coleoptera", "Diptera", "Lepidoptera", "Hymenoptera", "Hemiptera", "Odonata"]

QUERY = ('"{order}"[Organism] AND (COI[Gene] OR COX1[Gene] OR CO1[Gene]) '
         'AND 600:700[SLEN] AND mitochondrion[filter]')

MAX_PER_SPECIES = 3
MAX_PER_GENUS = 12
BAD_NAME_TOKENS = (" sp.", " cf.", " aff.", " nr.", "BOLD:", " x ", "environmental", "unclassified")


def _get(url, params, retries=4):
    params = dict(params, tool=TOOL)
    data = urllib.parse.urlencode(params).encode()
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=120) as r:
                return r.read().decode("utf-8", errors="replace")
        except Exception as e:  # network hiccup / NCBI throttling
            wait = 2 * (attempt + 1)
            print(f"    ! request failed ({e}); retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"NCBI request failed after {retries} attempts: {url}")


def search_ids(order, retmax):
    import json
    txt = _get(f"{EUTILS}/esearch.fcgi", {
        "db": "nuccore", "term": QUERY.format(order=order),
        "retmax": retmax, "retmode": "json"})
    res = json.loads(txt)["esearchresult"]
    return res["idlist"], int(res["count"])


def fetch_genbank(ids, batch=200):
    records = []
    for i in range(0, len(ids), batch):
        chunk = ids[i:i + batch]
        txt = _get(f"{EUTILS}/efetch.fcgi", {
            "db": "nuccore", "id": ",".join(chunk), "rettype": "gb", "retmode": "text"})
        records.extend(SeqIO.parse(StringIO(txt), "genbank"))
        time.sleep(0.4)  # stay under NCBI's 3 requests/second limit
    return records


def clean_sequence(seq):
    return str(seq).upper().replace("-", "").replace(" ", "")


def has_open_frame(seq):
    """True if some forward frame translates (code 5) without internal stops."""
    s = "".join(c if c in "ACGT" else "N" for c in seq)
    for frame in range(3):
        sub = s[frame:]
        sub = sub[: len(sub) - len(sub) % 3]
        prot = str(Seq(sub).translate(table=5))
        if "*" not in prot[:-1]:
            return True
    return False


def passes_qc(rec, order):
    organism = rec.annotations.get("organism", "")
    lineage = rec.annotations.get("taxonomy", [])
    if order not in lineage:
        return None, "wrong lineage"
    if any(tok in organism for tok in BAD_NAME_TOKENS) or len(organism.split()) < 2:
        return None, "unidentified species"
    seq = clean_sequence(rec.seq)
    if not 600 <= len(seq) <= 700:
        return None, "length"
    ambiguous = sum(1 for c in seq if c not in "ACGT")
    if ambiguous / len(seq) > 0.01:
        return None, "ambiguous bases"
    if not has_open_frame(seq):
        return None, "stop codons (possible NUMT)"

    family = next((t for t in lineage if t.endswith("idae")), "")
    genus, species_ep = organism.split()[:2]
    return {
        "sample_id": rec.id,
        "order": order,
        "family": family,
        "genus": genus,
        "species": f"{genus} {species_ep}",
        "gene": "COI (cox1)",
        "length_bp": len(seq),
        "gc_percent": round((seq.count("G") + seq.count("C")) / len(seq) * 100, 2),
        "source": "NCBI GenBank",
        "sequence": seq,
    }, "ok"


def build_order(order, per_order, n_ids, rng):
    ids, total = search_ids(order, n_ids)
    print(f"\n[{order}] {total:,} matching GenBank records; sampling {len(ids)} IDs")
    rng.shuffle(ids)

    kept, seen_seq = [], set()
    per_species, per_genus = {}, {}
    reasons = {}
    pos = 0
    while len(kept) < per_order and pos < len(ids):
        batch = ids[pos:pos + 400]
        pos += len(batch)
        for rec in fetch_genbank(batch):
            row, why = passes_qc(rec, order)
            if row is None:
                reasons[why] = reasons.get(why, 0) + 1
                continue
            if row["sequence"] in seen_seq:
                reasons["duplicate"] = reasons.get("duplicate", 0) + 1
                continue
            if per_species.get(row["species"], 0) >= MAX_PER_SPECIES or \
               per_genus.get(row["genus"], 0) >= MAX_PER_GENUS:
                reasons["diversity cap"] = reasons.get("diversity cap", 0) + 1
                continue
            seen_seq.add(row["sequence"])
            per_species[row["species"]] = per_species.get(row["species"], 0) + 1
            per_genus[row["genus"]] = per_genus.get(row["genus"], 0) + 1
            kept.append(row)
            if len(kept) >= per_order:
                break
        print(f"    fetched {pos} records -> kept {len(kept)}")

    print(f"    kept {len(kept)} | {len(per_species)} species, {len(per_genus)} genera | rejected: {reasons}")
    return kept


def build_dataset(per_order=200, n_ids=3000, output_dir="data", seed=42):
    rng = random.Random(seed)
    rows = []
    for order in ORDERS:
        rows.extend(build_order(order, per_order, n_ids, rng))

    df = pd.DataFrame(rows)
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "insect_phylogeny_data.csv")
    fasta_path = os.path.join(output_dir, "insect_coi_sequences.fasta")
    df.to_csv(csv_path, index=False)
    with open(fasta_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(f">{r['sample_id']}|{r['order']}|{r['species'].replace(' ', '_')}|"
                    f"{r['gc_percent']}%GC|len={r['length_bp']}\n{r['sequence']}\n")

    print(f"\n[+] Saved {len(df)} real COI sequences")
    print(df.groupby("order").agg(n=("sample_id", "size"), species=("species", "nunique"),
                                  genera=("genus", "nunique"), gc_mean=("gc_percent", "mean")).round(2))
    print(f"[+] CSV  : {csv_path}\n[+] FASTA: {fasta_path}")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Download real insect COI sequences from NCBI GenBank")
    ap.add_argument("--per-order", type=int, default=200)
    ap.add_argument("--ids", type=int, default=3000, help="GenBank IDs to sample per order")
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    build_dataset(args.per_order, args.ids, os.path.join(here, "..", "data"))
