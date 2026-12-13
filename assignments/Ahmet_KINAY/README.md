# 🧬🦗 Insect Phylogenetics & Taxonomic AI Classification (Midterm Project)

Biyolojide Yapay Zeka (*Artificial Intelligence in Biology*) dersi için hazırlanmış; **mitokondriyal DNA barkodlama (COI geni)** ve **hizalamasız k-mer öznitelik çıkarımı** ile böcek takımlarının filogenetik analizi ve yapay zeka ile taksonomik sınıflandırılması projesidir.

> **Bu sürüm gerçek veriyle çalışır:** Tüm diziler NCBI GenBank'tan indirilen, gerçek böceklere ait mitokondriyal COI dizileridir (1.200 dizi, 864 tür, 562 cins). İlk sürümdeki simüle edilmiş veri üreticisi (`generate_dataset.py`) kaldırılmıştır.

---

## 📌 Biyolojik Arka Plan & Problem Tanımı

### 1. DNA Barkodlama ve Mitokondriyal COI Geni
Geleneksel entomolojide tür teşhisi; morfolojik incelemeler, mikroskobik diseksiyon ve taksonomi uzmanlığı gerektirir. Ancak larva evreleri, hasar görmüş örnekler ve kriptik türlerde morfolojik ayrım yetersiz kalmaktadır.

Bu sorunu çözmek için Paul Hebert ve çalışma arkadaşları (2003) tarafından önerilen **DNA Barkodlama (*DNA Barcoding*)** sistemi geliştirilmiştir. Hayvanlar aleminde ve özellikle böceklerde evrensel barkod bölgesi olarak mitokondriyal **Sitokrom c Oksidaz Alt Birim I (*Cytochrome c Oxidase Subunit I - COI / cox1*)** geninin ~658 baz çiftlik (bp) **Folmer bölgesi** kullanılır:
- **Mitokondriyal DNA avantajı:** Hücre başına yüzlerce kopya, maternal kalıtım, intron içermemesi ve evrimsel mutasyon hızının taksonomik ayrıma uygunluğu.
- **Folmer Primerleri:** `LCO1490` ve `HCO2198` primerleri ile amplifiye edilir.

### 2. Hizalamasız (*Alignment-Free*) Filogenetik ve Yapay Zeka
Klasik moleküler filogenetik; çoklu dizi hizalamasına (*Multiple Sequence Alignment - MSA; ClustalW, MUSCLE*) ve yoğun hesaplama gerektiren Maximum Likelihood / Bayesian ağaçlarına dayanır. Dizilerin uzaması ve örnek sayısının artması durumunda $O(N^2)$ ve $O(N^3)$ karmaşıklık darboğaz yaratır.

Bu projede geliştirilen **Hizalamasız Yapay Zeka Pipeline'ı**:
1. DNA dizisini hizalama yapmadan **k-mer frekans vektörlerine ($k=3$, 64 kodon/trinükleotit spektrumu)** dönüştürür.
2. Biyofizikokimyasal göstergeleri (**GC%, AT-skew, GC-skew, Shannon dizi entropisi, CpG/TpA dinükleotit oranları**) entegre eder.
3. Hem denetimsiz filogenetik kümeleme (**UPGMA Dendrogramı & PCA**) hem de denetimli çok sınıflı makine öğrenmesi sınıflandırması gerçekleştirir.

---

## 🦋 Kapsanan Böcek Takımları ve Gerçek Veri Seti

Veri seti `src/download_real_data.py` ile NCBI GenBank'tan (E-utilities API) otomatik olarak oluşturulur. Her takımdan 200 dizi alınmıştır:

| Takım (*Order*) | Türkçe Adı | Dizi | Tür | Cins | Ort. GC% | Veri setinden örnek türler |
|---|---|---|---|---|---|---|
| **Coleoptera** | Kın kanatlılar | 200 | 140 | 95 | 34.2 | *Therates fulvipennis*, *Catapionus modestus* |
| **Diptera** | İki kanatlılar | 200 | 135 | 79 | 32.1 | *Drosophila suzukii*, *Anopheles janconnae* |
| **Lepidoptera** | Pul kanatlılar | 200 | 161 | 118 | 30.2 | *Lymantria dispar*, *Ochlodes venata* |
| **Hymenoptera** | Zar kanatlılar | 200 | 159 | 95 | 26.2 | *Bombus lucorum*, *Tapinoma sessile* |
| **Hemiptera** | Yarım kanatlılar | 200 | 135 | 106 | 29.8 | *Bemisia tabaci*, *Impatientinum asiaticum* |
| **Odonata** | Yusufçuklar | 200 | 134 | 69 | 35.4 | *Aeshna cyanea*, *Gomphus vulgatissimus* |

### Kalite kontrol adımları
1. **Taksonomi doğrulaması:** Kaydın NCBI soy hattında (*lineage*) ilgili takım bulunmalıdır.
2. **Yalnızca tanımlanmış türler:** *sp.*, *cf.*, *aff.*, BOLD bin ve hibrit kayıtlar çıkarılır.
3. **Uzunluk ve kalite:** 600-700 bp; belirsiz baz (N, R, Y...) oranı ≤ %1.
4. **NUMT filtresi:** Dizi, omurgasız mitokondriyal genetik kodla (NCBI tablo 5) en az bir okuma çerçevesinde iç stop kodonu olmadan çevrilebilmelidir.
5. **Tekrar eden diziler** çıkarılır.
6. **Çeşitlilik sınırı:** Tür başına en fazla 3, cins başına en fazla 12 dizi (çok çalışılmış cinslerin veri setine baskın çıkmasını önler).

Gerçek veride de beklenen biyolojik örüntü görülür: **Hymenoptera en düşük GC%** (mitokondriyal genomun A+T zenginliği), Odonata ve Coleoptera en yüksek GC% değerlerine sahiptir.

---

## ⚙️ Proje Mimarisi ve İş Akışı

```mermaid
flowchart TD
    S[src/download_real_data.py <br/> NCBI GenBank'tan gerçek COI dizileri + kalite kontrol] --> A
    A[Gerçek COI DNA Dizileri <br/> 600-700 bp FASTA / CSV] --> B[src/features.py <br/> Öznitelik Çıkarımı]
    B --> C1[Trinükleotit k-mer Frekansları <br/> k=3, 64 boyutlu spektrum]
    B --> C2[Biyokimyasal Özellikler <br/> GC%, AT-skew, Shannon Entropi, CpG/TpA]
    C1 --> D[Birleştirilmiş Öznitelik Matrisi <br/> 1200 Örnek x 71 Boyut]
    C2 --> D
    D --> E1[src/eda.py <br/> Keşifsel Veri Analizi]
    D --> E2[src/phylogeny.py <br/> UPGMA Kümeleme Ağacı & PCA]
    D --> E3[src/train.py <br/> Cins-gruplu 5-katlı CV & Eğitim]
    E3 --> F1[Random Forest]
    E3 --> F2[HistGradientBoosting]
    E3 --> F3[Support Vector Machine]
    E3 --> F4[Logistic Regression]
    F3 --> G[CV ile seçilen model: SVM <br/> models/best_insect_classifier.joblib]
    G --> H[src/predict.py <br/> Yeni DNA Dizisi Teşhis & Güven Skoru]
```

---

## 📊 Deneysel Sonuçlar & Model Başarı Karşılaştırması

### Değerlendirme tasarımı
- **Test kümesi = eğitimde hiç görülmemiş cinsler.** Verinin %20'si, cinsleri eğitim kümesiyle hiç örtüşmeyecek şekilde ayrılmıştır (`StratifiedGroupKFold`, grup = cins). Böylece model yakın akraba dizileri ezberleyerek değil, takım düzeyindeki sinyali öğrenerek başarılı olmak zorundadır.
- **Model seçimi yalnızca çapraz doğrulamayla yapılır.** En iyi model, eğitim kümesindeki cins-gruplu 5-katlı CV makro-F1 skoruna göre seçilir. Test kümesi seçimden sonra yalnızca bir kez kullanılır.
- **Karşılaştırma için** klasik rastgele 80/20 bölme sonucu da verilmiştir. Bu yöntemde test dizilerinin yakın akrabaları eğitimde bulunabildiği için sonuç iyimserdir.

| Model | Cins-gruplu CV Macro F1 | Test Doğruluğu (görülmemiş cinsler) | Test Macro F1 (görülmemiş cinsler) | Test Doğruluğu (rastgele bölme) |
|---|---|---|---|---|
| **Support Vector Machine (RBF)** 🏆 | **0.920 (±0.040)** | **%91.2** | **0.911** | %96.3 |
| **Logistic Regression** | 0.840 (±0.028) | %89.2 | 0.891 | %90.4 |
| **HistGradientBoosting** | 0.876 (±0.028) | %86.7 | 0.861 | %93.8 |
| **Random Forest** | 0.836 (±0.031) | %83.8 | 0.833 | %92.5 |

Rastgele bölme ile görülmemiş cinsler arasındaki fark (SVM'de %96.3 → %91.2), akraba dizilerin test kümesine sızmasının başarıyı ne kadar şişirdiğini gösterir.

### Sınıf bazında başarı (SVM, görülmemiş cinsler, her takımdan 40 dizi)

| Takım | Precision | Recall | F1 |
|---|---|---|---|
| Hymenoptera | 1.000 | 1.000 | 1.000 |
| Lepidoptera | 0.909 | 1.000 | 0.952 |
| Diptera | 1.000 | 0.900 | 0.947 |
| Odonata | 0.927 | 0.950 | 0.938 |
| Hemiptera | 0.771 | 0.925 | 0.841 |
| Coleoptera | 0.903 | 0.700 | 0.789 |

- **Hymenoptera** kusursuz ayrılır: mitokondriyal genomunun belirgin A+T zenginliği k-mer profiline güçlü biçimde yansır.
- **Coleoptera** en zor takımdır: 40 dizinin 10'u Hemiptera olarak tahmin edilmiştir. Coleoptera dünyanın en çeşitli hayvan takımıdır ve COI kompozisyonu geniş bir aralığa yayılır.
- Tam sonuçlar `reports/metrics.json` dosyasındadır.

---

## 📈 Üretilen Rapor Grafikleri (`reports/figures/`)

1. **`phylogenetic_dendrogram.png`**: Takımların ortalama k-mer profilleri arasındaki uzaklıktan UPGMA ile çizilen kümeleme ağacı (fenetik bir benzerlik ağacıdır, evrimsel filogeni değildir).
2. **`pca_phylogeny_clusters.png`**: Böcek takımlarının 2 boyutlu temel bileşenler (PC1 & PC2) üzerindeki evrimsel kümelenmesi.
3. **`gc_content_violin.png`**: Takımlara göre GC% dağılım keman grafiği (Hymenoptera'nın düşük GC%, Odonata'nın yüksek GC% biyolojik doğrulamasını gösterir).
4. **`kmer_distribution.png`**: Takımlara özgü ayırt edici 3-mer (trinükleotit) spektrum karşılaştırması.
5. **`correlation_heatmap.png`**: Dizi parametreleri arasındaki Pearson korelasyon matrisi.
6. **`confusion_matrix.png`**: Görülmemiş cinslerden oluşan test kümesinde karmaşıklık matrisi.
7. **`feature_importance.png`**: Random Forest'a göre en ayırt edici 15 öznitelik.
8. **`model_comparison.png`**: Dört farklı makine öğrenmesi algoritmasının başarı metrikleri kıyası.

---

## 🚀 Projeyi Çalıştırma Rehberi

### 1. Gereksinimleri Yükleme
```bash
pip install -r requirements.txt
```

### 2. Tek Komutla Tüm Projeyi Baştan Sona Çalıştırma
```bash
python code-of-midterm.py
```
*Bu komut veri setini kontrol eder (yoksa NCBI'dan indirir), EDA grafiklerini üretir, kümeleme ağacını hesaplar, tüm modelleri çapraz doğrulamayla eğitir ve örnek bir DNA dizisini tahmin eder.*

### Veri setini yeniden indirme (isteğe bağlı, internet gerekir)
```bash
python src/download_real_data.py --per-order 200
```

### 3. Yeni Bir Dizi İçin Tahmin Yürütme (CLI)
```bash
# Otomatik demo tahmini:
python src/predict.py

# FASTA dosyasından belirli bir diziyi test etme:
python src/predict.py --fasta data/insect_coi_sequences.fasta --index 0

# Özel bir ham DNA dizisi ile test etme:
python src/predict.py --sequence "AACTTTATATTTTATTTTTGGAATTTGAGCAGG..."
```

---

## ☁️ Google Colab Üzerinde Çalıştırma

Proje Google Colab üzerinde de doğrudan çalıştırılabilir:

```python
# 1. Proje zip dosyasını Colab'e yükleyin ve çıkartın:
from google.colab import files
uploaded = files.upload()

import zipfile
with zipfile.ZipFile("Ahmet_KINAY.zip", 'r') as z:
    z.extractall('/content')

# 2. Proje dizinine geçiş yapın ve paketleri kurun:
%cd /content/Ahmet_KINAY
!pip install -q -r requirements.txt

# 3. Ana betiği çalıştırın:
!python code-of-midterm.py

# 4. Üretilen grafikleri görüntüleyin:
from IPython.display import Image, display
from pathlib import Path
for p in sorted(Path('reports/figures').glob('*.png')):
    display(Image(filename=str(p)))
```

---

## 📂 Dosya ve Dizin Yapısı

```text
Ahmet_KINAY/
├── data/
│   ├── insect_coi_sequences.fasta       # 1200 gerçek COI dizisi (GenBank erişim numaralı)
│   └── insect_phylogeny_data.csv        # Erişim no, takım, familya, cins, tür, GC%, dizi
├── models/
│   └── best_insect_classifier.joblib    # Tüm veriyle yeniden eğitilmiş SVM + öznitelik çıkarıcı
├── reports/
│   ├── metrics.json                     # CV, görülmemiş cins ve rastgele bölme metrikleri
│   └── figures/                         # 8 grafik (yukarıya bakınız)
├── src/
│   ├── __init__.py
│   ├── download_real_data.py            # NCBI GenBank indirici + kalite kontrol
│   ├── features.py                      # K-mer ve biyokimyasal öznitelik çıkarıcı
│   ├── phylogeny.py                     # UPGMA kümeleme ağacı ve PCA
│   ├── eda.py                           # Keşifsel veri analizi
│   ├── train.py                         # Cins-gruplu CV, model seçimi ve eğitim
│   └── predict.py                       # CLI tahmin aracı
├── code-of-midterm.py                   # Tüm pipeline'ı tek komutla çalıştıran ana betik
├── requirements.txt
└── README.md
```

---

## ⚠️ Biyolojik Kısıtlar ve Etik Zorluklar

1. **NUMTs (Nükleer Mitokondriyal DNA Eklemleri):** Mitokondriyal genler evrimsel süreçte çekirdek genomuna aktarılabilir (*pseudogene*). Bu sahte kopyalar PCR sırasında amplifiye edilirse tür teşhisinde hatalı sınıflandırmalara yol açabilir.
2. **Kriptik Türler & Eksik Soy Dağılımı (*Incomplete Lineage Sorting*):** Yakın zamanda ayrılmış türlerde veya hibritleşme durumlarında tek bir mitokondriyal gen tüm evrimsel geçmişi temsil etmeye yetmeyebilir; bu durumlarda nükleer genlerle (ör. 28S rRNA) entegrasyon gerekir.
3. **Örneklem sınırlılığı:** GenBank sorgusu her takım için en güncel ~3.000 kaydı döndürür; bu kayıtlardan rastgele örneklem alınmıştır. Bu nedenle veri seti takımların tüm çeşitliliğini temsil etmez. Takım başına 200 dizi, özellikle Coleoptera gibi çok büyük takımlar için küçüktür.
4. **Veri Tabanı Yanlılığı (*Reference Database Bias*):** BOLD ve GenBank gibi açık veri tabanlarında bazı böcek grupları (ör. kelebekler ve sivrisinekler) binlerce diziyle aşırı temsil edilirken, tropikal veya mikroskobik takımlar eksik kalmaktadır.

---

## 📚 Kaynakça

1. **Sayers, E. W., et al.** (2024). *GenBank 2024 Update.* Nucleic Acids Research, 52(D1), D134-D137. (Veri kaynağı: NCBI GenBank)
2. **Hebert, P. D., Cywinska, A., Ball, S. L., & deWaard, J. R.** (2003). *Biological identifications through DNA barcodes.* Proceedings of the Royal Society of London. Series B: Biological Sciences, 270(1512), 313-321.
3. **Folmer, O., Black, M., Hoeh, W., Lutz, R., & Vrijenhoek, R.** (1994). *DNA primers for amplification of mitochondrial cytochrome c oxidase subunit I from diverse metazoan invertebrates.* Molecular Marine Biology and Biotechnology, 3(5), 294-299.
4. **Ratnasingham, S., & Hebert, P. D.** (2007). *BOLD: The Barcode of Life Data System.* Molecular Ecology Notes, 7(3), 355-364.
5. **Vences, M., et al.** (2005). *Deciphering amphibian and insect diversity through DNA barcoding: chances and challenges.* Philosophical Transactions of the Royal Society B: Biological Sciences, 360(1462), 1859-1868.
6. **Karakaplan, M.** (2026). *Bio-AI: Artificial Intelligence in Biology Course Repository & Lectures.* [GitHub Repository](https://github.com/karakaplanm/bio-ai).
