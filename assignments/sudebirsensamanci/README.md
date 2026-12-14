# Random DNA Sequence Generation, GC Content, and Hamming Similarity Analysis

> **Course:** Artificial Intelligence in Biology — Midterm Assignment  
> **Student Name:** Sude Birsen SAMANCI  
> **Student ID:** 03200321030  
> **Runtime Environment:** Pure HTML5, CSS3, and Vanilla JavaScript (No Python or external installation required)

---

## 1. Project Overview

This project implements an interactive, self-contained bioinformatics web application for the **Artificial Intelligence in Biology** midterm assignment. Without requiring any compiler, package manager, or server setup, opening [`index.html`](index.html) directly in any modern web browser performs the following tasks:

1. **Random DNA Generation:** Generates **10 equal-length random DNA sequences** from $\Sigma = \{A, T, G, C\}$ with uniform probability ($p = 0.25$; default length $L = 50\text{ bp}$, deterministic `Seed = 2026`).
2. **Nucleotide & GC/AT Analysis:** Computes the counts of **Adenine ($A$), Thymine ($T$), Guanine ($G$), and Cytosine ($C$)** along with the **GC content (%)** and **AT content (%)** of each sequence.
3. **Pairwise Hamming Similarity & Distance:** Computes the **Hamming distance ($d_H$)** and **Hamming similarity score ($S_H$)** across all $10 \times 10$ sequence pairs ($45$ unique off-diagonal pairs).
4. **Visualization & Export:** Displays interactive colorful charts (exportable as PNG), color-coded tables (exportable as CSV), and an interactive base-by-base pairwise alignment inspector.

---

## 2. Repository Structure

```text
├── index.html                             # Main web application (opens directly in any browser)
├── README.md                              # Project documentation, formulas, tables, and visuals
├── .gitignore                             # Ignore rules for clean GitHub repository delivery
├── src/
│   ├── styles.css                         # UI layout, dark scientific theme, and responsive styling
│   └── app.js                             # DNA generator, GC/Hamming calculations, and Canvas charts
├── data/
│   ├── dna_sequences_gc.csv               # 10 DNA sequences with base counts and GC/AT ratios
│   ├── hamming_similarity_matrix.csv      # 10x10 pairwise Hamming similarity score (%) matrix
│   └── hamming_distance_matrix.csv        # 10x10 pairwise Hamming distance (d_H) matrix
└── reports/
    ├── gc_content_chart.png               # Colorful bar chart of GC (%) ratios
    ├── nucleotide_distribution_chart.png  # Stacked bar chart of A, T, G, C composition (%)
    ├── hamming_similarity_heatmap.png     # 10x10 Hamming similarity heatmap
    └── summary_report.md                  # Executive summary report of experimental findings
```

---

## 3. System Architecture & Workflow

```mermaid
flowchart TD
    A["User Parameters<br/>(Sequence Length L, Seed)"] --> B["src/app.js • Mulberry32 PRNG<br/>Generate 10 Random DNA Sequences"]
    B --> C["Per-Sequence Analysis<br/>N_A, N_T, N_G, N_C, GC%, AT%"]
    B --> D["Pairwise Comparison<br/>10x10 Hamming Distance & Similarity"]
    C --> E["data/dna_sequences_gc.csv<br/>& Interactive Table"]
    D --> F["data/hamming_*.csv<br/>& Base-by-Base Alignment"]
    C --> G["reports/gc_content_chart.png<br/>reports/nucleotide_distribution_chart.png"]
    D --> H["reports/hamming_similarity_heatmap.png"]
```

---

## 4. Mathematical Model & Formulas

### 4.1. Random DNA Sequence Model

Each DNA sequence $S_i$ of length $L$ is sampled independently and uniformly from the four-nucleotide alphabet $\Sigma = \{A, T, G, C\}$:

$$S_i = (S_{i,1}, S_{i,2}, \dots, S_{i,L}), \quad S_{i,k} \in \{A, T, G, C\}, \quad P(S_{i,k} = b) = \frac{1}{4}$$

### 4.2. GC Content and AT Content

Let $N_A, N_T, N_G, N_C$ denote the counts of each nucleotide in sequence $S_i$ ($N_A + N_T + N_G + N_C = L$):

$$\text{GC Content (\%)} = \frac{N_G + N_C}{L} \times 100$$

$$\text{AT Content (\%)} = \frac{N_A + N_T}{L} \times 100 = 100 - \text{GC Content (\%)}$$

- **Theoretical Expectation:** Since $P(G \text{ or } C) = \frac{2}{4} = 0.50$, the expected GC content for uniform random DNA is $E[\text{GC}] = 50.0\%$.

### 4.3. Hamming Distance ($d_H$)

For two equal-length ($L$) DNA sequences $S_i$ and $S_j$, the Hamming distance counts the number of positions at which the corresponding nucleotides differ:

$$d_H(S_i, S_j) = \sum_{k=1}^{L} \mathbb{I}(S_{i,k} \neq S_{j,k})$$

$$\mathbb{I}(S_{i,k} \neq S_{j,k}) = \begin{cases} 1, & \text{if } S_{i,k} \neq S_{j,k} \\ 0, & \text{if } S_{i,k} = S_{j,k} \end{cases}$$

### 4.4. Hamming Similarity Score ($S_H$)

The Hamming similarity score normalizes the number of matching positions into a percentage:

$$S_H(S_i, S_j) = \left(1 - \frac{d_H(S_i, S_j)}{L}\right) \times 100 = \frac{\sum_{k=1}^{L} \mathbb{I}(S_{i,k} = S_{j,k})}{L} \times 100$$

- **Theoretical Expectation:** For two independent uniform random DNA sequences, the probability that two nucleotides match at a given position is $\sum_{b \in \{A,T,G,C\}} (1/4)^2 = \frac{1}{4} = 25.0\%$.

### 4.5. Sample Mean and Standard Deviation

For the GC content values $\{g_1, g_2, \dots, g_N\}$ across $N = 10$ sequences:

$$\mu_{\text{GC}} = \frac{1}{N} \sum_{i=1}^{N} g_i, \qquad \sigma_{\text{GC}} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} (g_i - \mu_{\text{GC}})^2}$$

---

## 5. Visual Analysis Outputs

### 5.1. GC Content (%) of DNA Sequences

![DNA Sequence GC Content Chart](reports/gc_content_chart.png)

### 5.2. Nucleotide Composition Distribution (A, T, G, C)

![Nucleotide Distribution Chart](reports/nucleotide_distribution_chart.png)

### 5.3. 10 × 10 Hamming Similarity Heatmap

![Hamming Similarity Heatmap](reports/hamming_similarity_heatmap.png)

---

## 6. Experimental Results & Data Tables (`Seed = 2026`, `L = 50 bp`)

> Raw CSV datasets are stored in [`data/`](data/), and the summary analytical report is available at [`reports/summary_report.md`](reports/summary_report.md).

### 6.1. Summary Statistics

| Metric | Observed Value | Notes |
| :--- | :---: | :--- |
| **Generated Sequences ($N$)** | `10 Sequences` | `50 bp` each (`500 bp` total) |
| **Mean GC Content ($\mu_{\text{GC}}$)** | `47.60%` | 238 G/C bases out of 500 (Theoretical: `50.00%`) |
| **GC Standard Deviation ($\sigma_{\text{GC}}$)** | `±7.26%` | Spread across the 10 sequences |
| **Highest / Lowest GC** | `60.0%` / `38.0%` | Max: `DNA-02` (`30/50`) • Min: `DNA-08` (`19/50`) |
| **Mean Hamming Similarity** | `24.89%` | Mean across 45 unique pairs (Theoretical: `25.00%`) |
| **Most Similar Pair** | `DNA-02` & `DNA-10` | `38.0%` similarity ($19/50$ matches, $d_H = 31$) |
| **Most Distant Pairs** | `DNA-01 & DNA-06`, `DNA-02 & DNA-08`, `DNA-03 & DNA-08` | `14.0%` similarity ($7/50$ matches, $d_H = 43$) |

### 6.2. Generated 10 DNA Sequences & GC/AT Table ([`data/dna_sequences_gc.csv`](data/dna_sequences_gc.csv))

| Seq ID | DNA Sequence (5' → 3') | Length | A | T | G | C | G+C | GC Content (%) | AT Content (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DNA-01** | `TTGGAAGCTAAGTAATTCGAATCCCCTTTTGCTCAATCGTCGGTACACCT` | 50 bp | 12 | 16 | 9 | 13 | 22 | **44.0%** | 56.0% |
| **DNA-02** | `TACGCCGTGCCGGCTAAACCAATGTCCACGCAGGACCCCACCTTAACCGA` | 50 bp | 13 | 7 | 10 | 20 | 30 | **60.0%** | 40.0% |
| **DNA-03** | `ATCCATGCAGCAGAGGAATACTATTCCGGTATAAACACCAAATCATAGGC` | 50 bp | 19 | 10 | 9 | 12 | 21 | **42.0%** | 58.0% |
| **DNA-04** | `TGGGCGTGGATTTAATATTAATGGTAACCCGATTCGTCTTGCCACAATAA` | 50 bp | 14 | 16 | 11 | 9 | 20 | **40.0%** | 60.0% |
| **DNA-05** | `ATAGTAGATATTTGGCTTAGCCGTGGAGGGACGGGGGCTTGCACGATCGC` | 50 bp | 10 | 12 | 19 | 9 | 28 | **56.0%** | 44.0% |
| **DNA-06** | `CCCTTGATGTCTAGCCAGAGACGGGCTTCCCGCCCAAGAATAGACGTGAA` | 50 bp | 13 | 9 | 13 | 15 | 28 | **56.0%** | 44.0% |
| **DNA-07** | `GGCCTTCTTTTAGTAAGGTTCGCAGGAATCGTACGCGCGAAAAGCTGGTA` | 50 bp | 12 | 13 | 15 | 10 | 25 | **50.0%** | 50.0% |
| **DNA-08** | `CTTTTAGTGATCCTACCTGTATGCGTCTTTAGTCCGTATTTGCATTCTTA` | 50 bp | 8 | 23 | 8 | 11 | 19 | **38.0%** | 62.0% |
| **DNA-09** | `AAAGCACCATAAGGGACTATCCGTCTCTCGTAGCTGCTACTAATAGACCC` | 50 bp | 15 | 11 | 9 | 15 | 24 | **48.0%** | 52.0% |
| **DNA-10** | `GTTGGCTCCATTCCTTACCTTATTTTTACGTTAGGGCCGAGAACATACAA` | 50 bp | 12 | 17 | 9 | 12 | 21 | **42.0%** | 58.0% |

### 6.3. 10 × 10 Hamming Similarity Score Matrix ([`data/hamming_similarity_matrix.csv`](data/hamming_similarity_matrix.csv))

| Sequence | DNA-01 | DNA-02 | DNA-03 | DNA-04 | DNA-05 | DNA-06 | DNA-07 | DNA-08 | DNA-09 | DNA-10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DNA-01** | 100.0% | 24.0% | 26.0% | 34.0% | 24.0% | 14.0% | 16.0% | 34.0% | 24.0% | 24.0% |
| **DNA-02** | 24.0% | 100.0% | 34.0% | 28.0% | 20.0% | 24.0% | 18.0% | 14.0% | 28.0% | **38.0%** |
| **DNA-03** | 26.0% | 34.0% | 100.0% | 16.0% | 26.0% | 16.0% | 32.0% | 14.0% | 26.0% | 28.0% |
| **DNA-04** | 34.0% | 28.0% | 16.0% | 100.0% | 30.0% | 28.0% | 20.0% | 36.0% | 16.0% | 30.0% |
| **DNA-05** | 24.0% | 20.0% | 26.0% | 30.0% | 100.0% | 20.0% | 22.0% | 28.0% | 36.0% | 30.0% |
| **DNA-06** | 14.0% | 24.0% | 16.0% | 28.0% | 20.0% | 100.0% | 26.0% | 32.0% | 24.0% | 16.0% |
| **DNA-07** | 16.0% | 18.0% | 32.0% | 20.0% | 22.0% | 26.0% | 100.0% | 24.0% | 20.0% | 28.0% |
| **DNA-08** | 34.0% | 14.0% | 14.0% | 36.0% | 28.0% | 32.0% | 24.0% | 100.0% | 22.0% | 20.0% |
| **DNA-09** | 24.0% | 28.0% | 26.0% | 16.0% | 36.0% | 24.0% | 20.0% | 22.0% | 100.0% | 30.0% |
| **DNA-10** | 24.0% | **38.0%** | 28.0% | 30.0% | 30.0% | 16.0% | 28.0% | 20.0% | 30.0% | 100.0% |

### 6.4. Base-by-Base Alignment of the Most Similar Pair (`DNA-02` vs `DNA-10`)

```text
DNA-02 : TACGCCGTGCCGGCTAAACCAATGTCCACGCAGGACCCCACCTTAACCGA
Match  : ×××|×|×××××××||×|×|××||×|××|||×××|××||×|××××|××|×|
DNA-10 : GTTGGCTCCATTCCTTACCTTATTTTTACGTTAGGGCCGAGAACATACAA
```

- **Matching Positions:** `19 / 50` • **Hamming Distance ($d_H$):** `31` • **Hamming Similarity Score ($S_H$):** `38.00%`

---

## 7. Usage Guide

1. Clone or download the repository:
   ```bash
   git clone <repo-url>
   ```
2. **Double-click** [`index.html`](index.html) to open it directly in Microsoft Edge, Google Chrome, Firefox, or Safari (also compatible with GitHub Pages static hosting).
3. Interactive controls available in the web interface:
   - Click **Generate New Random Sequences** to create 10 fresh DNA sequences with a new seed.
   - Customize **Sequence Length (10–200 bp)** and **Random Seed**, then click **Recalculate with Seed**.
   - Switch the matrix view between `Similarity (%)`, `Distance (d_H)`, and `Both`, or click any cell to inspect the base-by-base alignment.
   - Use **Download PNG** and **Download CSV** to save charts and numeric results locally.
````
