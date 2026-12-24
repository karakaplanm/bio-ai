# 🧬 CRISPR/Cas9 Rehber RNA (sgRNA) Verimlilik Tahmini

**Öğrenci:** Sümeyra Sinmez (`03210321021-maker`)  
**Ders:** Artificial Intelligence in Biology (Bio-AI)  
**Konu:** SpCas9 30-mer DNA dizilerinden sgRNA kesim verimliliği tahmini, biyolojik veri sızıntısı denetimi ve pozisyon-özgü motif yorumlaması.

> [!NOTE]
> `assignment-guard` kuralına uygun olarak tüm proje dosyaları `assignments/03210321021-maker/sümeyrasinmez/` altında yer almaktadır. Bu proje `.h5`, `.pt`, `.onnx` veya MD çıktı dosyaları içermez.

---

## 1. Biyolojik Problem ve Amaç

CRISPR/Cas9 genom düzenlemesinde başarının en kritik belirleyicilerinden biri, seçilen **20 nükleotitlik rehber RNA (sgRNA / spacer)** dizisinin hedef DNA'yı ne kadar verimli kestiğidir. Bu projede gerçek deneysel veriler üzerinde:

1. 30-mer DNA bağlamından (`4-nt flank + 20-nt spacer + 3-nt PAM (NGG) + 3-nt flank`) **biyolojik ve termodinamik özellikler** üretilir,
2. Lineer motif modellerinden ağaç topluluklarına ve yapay sinir ağına kadar **10 farklı regresyon yaklaşımı** ve **4 sınıflandırıcı** karşılaştırılır,
3. Ders kitabının **10. Bölümü (*Splits That Respect Biology*)** doğrultusunda rastgele bölme ile **gen-bazlı GroupKFold / Leave-One-Gene-Out (LOGO)** arasındaki **veri sızıntısı (data leakage)** ölçülür,
4. **13. Bölüm (*Reading DNA Motifs*)** ruhuna uygun olarak modelin öğrendiği **pozisyon-özgü nükleotit motif ağırlıkları** görselleştirilir ve literatürdeki SpCas9 kurallarıyla karşılaştırılır.

---

## 2. Veri Seti

- **Kaynak:** Doench et al. (2016), *Nature Biotechnology* — Microsoft Research **Azimuth** (`FC_plus_RES_withPredictions.csv`)
- **Dosya:** `data/azimuth_fc_plus_res.csv` (510 KB)
- **Toplam kayıt:** **5.310** geçerli SpCas9 sgRNA (**0** eksik değer, **%100 NGG PAM**)
- **Hedef gen sayısı:** **17 memeli geni** (`CCDC101`, `CD13`, `CD15`, `CD28`, `CD33`, `CD43`, `CD45`, `CD5`, `CUL3`, `H2-K`, `HPRT1`, `MED12`, `NF1`, `NF2`, `TADA1`, `TADA2B`, `THY1`)
- **Tekrar eden diziler:** 4.379 tekil `30mer`; **925 tekil dizi** birden fazla deney koşulunda (`PLX_2uM`: 2.037, `nodrug`: 1.837, `AZD_200nM`: 1.372, `6TG_2ug/mL`: 64) yer aldığından toplam **1.856 satır** tekrarlı dizi içerir. Bu durum rastgele bölmede ciddi veri sızıntısına yol açar.
- **Hedef değişkenler:**
  - `score_drug_gene_rank`: Sürekli normalize kesim etkinliği skoru (`[0, 1]`, ort. = **0,503**, std = **0,288**)
  - `score_drug_gene_threshold`: İkili yüksek etkinlik etiketi (pozitif sınıf oranı = **%19,9**)
- **Not:** Dosyadaki `predictions` sütunu yalnızca dış referans karşılaştırması için kullanılmış, **girdi özelliği olarak asla verilmemiştir**.

---

## 3. Özellik Mühendisliği (`src/features.py`)

| Özellik Bloğu | Boyut | Açıklama |
|---|---:|---|
| Pozisyon-özgü mononükleotit (one-hot) | 120 | 30 pozisyon × 4 baz (`A, C, G, T`) |
| Pozisyon-özgü dinükleotit (one-hot) | 464 | 29 bitişik çift × 16 dinükleotit |
| Spacer 3-mer sayımları | 64 | 20-nt spacer içinde pozisyon-bağımsız motif sıklığı |
| Biyofiziksel & termodinamik | 24 | Bölgesel GC% (`distal/middle/seed/prox3`), uç GC cezası, SantaLucia en-yakın-komşu yaklaşık $T_m$, `TTTT`/`GGGG` motifleri, maksimum homopolimer uzunluğu, ters-tamamlayıcı 4-mer öz-eşleşme sayısı |
| **Toplam (Yalnızca Dizi)** | **672** | Herhangi bir gen/protein bilgisi olmadan |
| Peptit bağlamı (ablasyon) | +2 | `Percent Peptide`, `log1p(Amino Acid Cut position)` (**toplam 674**) |

Tüm ölçeklendirme (`StandardScaler`) işlemleri `sklearn.pipeline.Pipeline` ile yalnızca **eğitim katmanları (train folds)** içinde fit edilmiştir.

---

## 4. Temel Bulgular ve Metrikler

### 4.1 Regresyon Performansı (Gen Bazlı `GroupKFold-5`)

| Model | Özellikler | Spearman ρ | Pearson r | RMSE | R² |
|---|---|---:|---:|---:|---:|
| **Ensemble (Seq+Peptide)** | seq+peptide | **0,504** | **0,509** | **0,248** | **0,254** |
| GradientBoosting (+Peptide) | seq+peptide | 0,495 | 0,497 | 0,252 | 0,233 |
| **Ensemble (Ridge+GBR)** | seq_full | **0,466** | **0,474** | **0,254** | **0,222** |
| ElasticNet (Sparse) | seq_full | 0,460 | 0,468 | 0,254 | 0,219 |
| RandomForest | seq_full | 0,458 | 0,468 | 0,261 | 0,173 |
| GradientBoosting | seq_full | 0,456 | 0,464 | 0,256 | 0,205 |
| MLP (Neural Net) | seq_full | 0,449 | 0,458 | 0,256 | 0,209 |
| Ridge (Full seq) | seq_full | 0,444 | 0,452 | 0,257 | 0,199 |
| Ridge (1-nt motif) | mono_1nt | 0,389 | 0,393 | 0,264 | 0,154 |
| Dummy (Mean) | seq_full | -0,008 | -0,008 | 0,287 | 0,000 |

- **17 Genlik Leave-One-Gene-Out (LOGO) Ensemble (yalnızca dizi):** Spearman ρ = **0,473** (%95 Bootstrap GA: `[0,451, 0,494]`), RMSE = **0,253**, gen içi ortalama Spearman ρ = **0,508**.
- **En iyi gen:** `CD45` (`n=266`, ρ = **0,662**) | **En zor gen:** `NF2` (`n=223`, ρ = **0,317**).
- *Dış Referans Notu:* Veri setindeki yayınlanmış `predictions` (Azimuth Rule Set 2) sütunu ρ = **0,715**, RMSE = **0,211** değerindedir. Bu farkın temel nedenleri; Azimuth'un ek termodinamik $\Delta G$ ve amino-asit/ekzon bağlamı özellikleri içermesi ve ilgili dosyadaki skorların katı yeni-gen dışlamasına kıyasla daha iyimser olmasıdır.

![Model Karşılaştırması](outputs/figures/02_model_comparison_cv.png)

### 4.2 Biyolojik Veri Sızıntısı Denetimi (Rastgele vs. Gen Bazlı Bölme)

| Model | Random KFold-5 | Gene GroupKFold-5 | LOGO (17 Gen) | Sızıntı Şişmesi |
|---|---:|---:|---:|---:|
| **RandomForest** | **0,590** | 0,458 | 0,462 | **+0,132** |
| **Ridge (Full seq)** | **0,507** | 0,444 | 0,454 | **+0,063** |
| **GradientBoosting** | **0,508** | 0,456 | 0,459 | **+0,052** |

İkili sınıflandırmada da `GradientBoosting`, rastgele `StratifiedKFold-5` ile **0,756 AUC** verirken gen-bazlı `GroupKFold-5` ile **0,681 AUC** (**+0,075 şişme**) vermektedir.

![Veri Sızıntısı Analizi](outputs/figures/03_split_leakage_analysis.png)

### 4.3 İkili Sınıflandırma (`GroupKFold-5`, Pozitif Oran = %19,9)

| Model | ROC-AUC | PR-AUC | F1 (@0,5) | Brier |
|---|---:|---:|---:|---:|
| RandomForest | **0,683** | **0,329** | 0,000 | 0,151 |
| GradientBoosting | 0,681 | 0,327 | 0,051 | **0,150** |
| LogisticRegression | 0,671 | 0,321 | **0,226** | 0,159 |
| Dummy (Majority) | 0,500 | 0,199 | 0,000 | 0,199 |

> Sınıf dengesizliği (%19,9 pozitif) nedeniyle kalibre edilmiş olasılıklar nadiren `0,50` eşiğinin üzerine çıkar; pratikte sgRNA sıralaması için ROC-AUC / PR-AUC veya düşük karar eşiği (`~0,25`) kullanılmalıdır.

### 4.4 Öğrenilen Biyolojik Motifler

Ridge (1-nt + tam dizi) ağırlıkları ve ampirik `log2` zenginleşme haritası, literatürdeki klasik SpCas9 kurallarını doğrudan yeniden keşfetmiştir:
- **En güçlü pozitif özellikler:** `sp20_G` (PAM hemen öncesinde **G**), `sp19_TG`, `sp19_GT`, `gc_prox3` (seed sonu GC dengesi), `sp18_AC`, `sp17_AC`.
- **En güçlü negatif özellikler:** `gc_dist_from_opt` (%55 optimum GC'den sapma), `sp19_TT` / `sp17_TT` / `sp18_TT` (Pol III sonlanma eğilimli `T` tekrarları), `k3_GGG`, `gc_extreme`, `sp20_C` (PAM öncesinde **C**), `dn+1_G` (PAM'dan hemen sonra **G**).

![Pozisyon-Özgü Motif Isı Haritası](outputs/figures/04_position_motif_heatmap.png)

---

## 5. Proje Yapısı

```text
├── README.md                          # Proje özeti, metrikler ve çalıştırma kılavuzu
├── requirements.txt                   # Bağımlılıklar
├── crispr_sgrna_efficiency.ipynb      # Google Colab uyumlu anlatımlı notebook
├── train_and_evaluate.py              # Uçtan uca eğitim, doğrulama ve grafik üretimi
├── predict_candidates.py              # Verilen DNA/FASTA dizisinde sgRNA aday sıralayıcı
├── data/
│   └── azimuth_fc_plus_res.csv        # Doench et al. (2016) veri seti (5.310 sgRNA)
├── src/
│   ├── data_loader.py                 # Veri yükleme ve kalite/sızıntı denetimi
│   ├── features.py                    # 30-mer biyolojik ve termodinamik özellikler
│   ├── modeling.py                    # Modeller, CV, bootstrap GA, motif çıkarımı
│   └── visualization.py               # 7 yayın kalitesinde grafik
└── outputs/
    ├── metrics_summary.json
    ├── model_comparison.csv
    ├── split_leakage_comparison.csv
    ├── classification_comparison.csv
    ├── gene_level_metrics.csv
    ├── position_nucleotide_weights.csv
    ├── position_log2_enrichment.csv
    └── figures/                       # 01–07 PNG grafikleri
```

---

## 6. Kurulum ve Çalıştırma

### Yerel Python Ortamı
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 1. Tüm deneyleri ve grafikleri çalıştır
python train_and_evaluate.py

# 2. Herhangi bir DNA dizisi için en iyi sgRNA adaylarını sırala
python predict_candidates.py --top 5
python predict_candidates.py --fasta ornek.fasta --top 10
```

### Google Colab
`crispr_sgrna_efficiency.ipynb` dosyasını Colab'de açıp hücreleri sırayla çalıştırabilirsiniz (GPU gerekmez).

---

## 7. Sonraki Adımlar (Gelecek Çalışmalar)
- **Derin öğrenme (1D CNN / BiGRU):** GPU üzerinde DNA motiflerini doğrudan uçtan uca öğrenen evrişimli modelle (`ch13`) karşılaştırma.
- **Off-target skorlama:** Yüksek on-target aktiviteyle birlikte genom geneli özgüllük (CFD / MIT skoru) ekleyerek çok amaçlı sgRNA tasarımı.
- **Çoklu veri seti genellemesi:** CRISPRon / DeepHF veri setlerinde dış doğrulama.

## Kaynakça
- Doench, J. G. et al. (2016). *Optimized sgRNA design to maximize activity and minimize off-target effects of CRISPR-Cas9.* Nature Biotechnology, 34(2), 184–191.
- SantaLucia, J. (1998). *A unified view of polymer, dumbbell, and oligonucleotide DNA nearest-neighbor thermodynamics.* PNAS, 95(4), 1460–1465.
- Microsoft Research Azimuth Repository: https://github.com/MicrosoftResearch/Azimuth
