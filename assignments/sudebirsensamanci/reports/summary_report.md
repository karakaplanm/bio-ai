# Summary Analysis Report — DNA GC Content and Hamming Similarity

- **Course:** Artificial Intelligence in Biology (Midterm Assignment)
- **Student Name:** Sude Birsen SAMANCI
- **Student ID:** 03200321030
- **Experiment Parameters:** $N = 10$ random DNA sequences, Length $L = 50\text{ bp}$, Random Seed `2026`
- **Data Sources:** [`dna_sequences_gc.csv`](../data/dna_sequences_gc.csv) | [`hamming_similarity_matrix.csv`](../data/hamming_similarity_matrix.csv) | [`hamming_distance_matrix.csv`](../data/hamming_distance_matrix.csv)

---

## 1. Executive Summary

This report summarizes the nucleotide composition analysis and pairwise similarity comparison of **10 synthetic random DNA sequences**, each **50 base pairs (bp)** in length, generated uniformly from the nucleotide alphabet $\Sigma = \{A, T, G, C\}$ ($p = 0.25$).

| Metric | Observed Result | Theoretical Expectation / Notes |
| :--- | :---: | :--- |
| **Total Bases Analyzed** | `500 bp` | $10 \text{ sequences} \times 50 \text{ bp}$ |
| **Mean GC Content ($\mu_{\text{GC}}$)** | `47.60%` | Theoretical: `50.00%` ($238 / 500$ G+C bases) |
| **GC Content Std. Dev. ($\sigma_{\text{GC}}$)** | `±7.26%` | Highest: `DNA-02` (`60.0%`), Lowest: `DNA-08` (`38.0%`) |
| **Mean Hamming Similarity ($\bar{S}_H$)** | `24.89%` | Theoretical: `25.00%` (45 unique pairwise comparisons) |
| **Most Similar Pair** | `DNA-02` ↔ `DNA-10` | Similarity: `38.0%` ($d_H = 31$, $19/50$ matching bases) |
| **Most Distant Pairs** | `DNA-01 & DNA-06`, `DNA-02 & DNA-08`, `DNA-03 & DNA-08` | Similarity: `14.0%` ($d_H = 43$, $7/50$ matching bases) |

---

## 2. Visual Outputs

### 2.1. GC Content (%) of DNA Sequences

![GC Content Chart](gc_content_chart.png)

- `DNA-02` (`60.0%`), `DNA-05` (`56.0%`), `DNA-06` (`56.0%`), `DNA-07` (`50.0%`), and `DNA-09` (`48.0%`) exceed the sample mean GC content (`47.60%`).
- `DNA-08` exhibits the lowest GC content at `38.0%` (`62.0%` AT-rich, containing 23 Thymine bases).

### 2.2. Nucleotide Composition Distribution (A, T, G, C)

![Nucleotide Distribution Chart](nucleotide_distribution_chart.png)

### 2.3. 10 × 10 Hamming Similarity Heatmap

![Hamming Similarity Heatmap](hamming_similarity_heatmap.png)

---

## 3. Conclusion

The observed sample mean GC content (`47.60%`) and mean pairwise Hamming similarity score (`24.89%`) closely align with the theoretical expectations (`50.0%` and `25.0%`, respectively) for independent, uniformly distributed random DNA sequences.
