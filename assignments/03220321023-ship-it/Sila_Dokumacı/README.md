# Adli DNA Fenotipleme (FDP): HIrisPlex-S SNP Paneli ile Göz, Saç ve Ten Rengi Tahmini

**Ders:** Yapay Zeka ve Biyoloji (*Bio-AI*)  
**Konu:** Adli Genetik & Makine Öğrenmesi — Genomik Varyantlardan (`SNP`) Dış Görünüş Tahmini, Model Karşılaştırması ve Popülasyon Yanlılığı Analizi  
**Veri Türü:** HIrisPlex-S literatür tabanlı **sentetik** popülasyon kohortu (3.000 birey, 18 SNP, 4 popülasyon: `EUR`, `AFR`, `EAS`, `SAS`, %2,52 simüle edilmiş allelik dropout / eksik veri)

> **Not:** Bu projede kullanılan genotip ve fenotip verileri gerçek kişilere ait değildir. Alel frekansları ve etkileşim mantığı HIrisPlex-S (Walsh et al., 2017; Chaitanya et al., 2018) ve 1000 Genomes Project genel eğilimlerinden esinlenerek tekrarlanabilir (`RANDOM_STATE = 42`) bir eğitim veri seti olarak üretilmiştir.

---

## 1. Proje Amacı

Olay yerinden elde edilen DNA örneği veri tabanında eşleşmediğinde, **Adli DNA Fenotipleme (Forensic DNA Phenotyping — FDP)** şüphelinin göz, saç ve ten rengi gibi görünür özelliklerini belirli **SNP (Single Nucleotide Polymorphism)** belirteçlerinden olasılıksal olarak tahmin etmeyi amaçlar.

Bu proje dört temel soruyu yanıtlar:
1. 18 SNP'lik HIrisPlex-S temsili paneliyle göz, saç ve ten rengi ne kadar doğru tahmin edilebilir?
2. Doğrusal ve yorumlanabilir **Logistic Regression** ile doğrusal olmayan **Random Forest** ve **Gradient Boosting** modelleri birbirine göre nasıl performans gösterir?
3. Modeller biyolojik olarak doğru genlere (`HERC2`, `SLC45A2`, `SLC24A5`, `ASIP`, `OCA2`, `MC1R`) odaklanıyor mu?
4. Eğitim verisinin yalnızca Avrupa (`EUR`) ağırlıklı olması diğer popülasyonlarda (`AFR`, `EAS`, `SAS`) nasıl bir performans kaybına ve etik soruna yol açar?

---

## 2. Dosya Yapısı

```text
forensic-dna-phenotyping/
├── data_generator.py                 # 18 SNP HIrisPlex-S sentetik kohort üreticisi
├── train_and_evaluate.py             # Eğitim, CV, bootstrap CI, yanlılık analizi ve grafikler
├── forensic_dna_phenotyping.ipynb    # Google Colab uyumlu etkileşimli notebook
├── requirements.txt                  # Python bağımlılıkları
├── README.md                         # Proje raporu ve kullanım kılavuzu
├── data/
│   ├── fdp_synthetic_cohort.csv      # 3.000 örnekli sentetik genotip/fenotip veri seti
│   └── hirisplex_s_panel.csv         # 18 SNP panel metadatası (rsID, gen, kromozom, aleller)
└── outputs/
    ├── metrics_summary.json          # Tüm metrikler ve örnek DNA profili tahminleri
    ├── model_metrics.csv             # Model karşılaştırma tablosu
    ├── ancestry_bias_metrics.csv     # Popülasyon bazlı yanlılık metrikleri
    ├── phenotype_distributions.png   # Popülasyonlara göre fenotip dağılımı
    ├── model_comparison.png          # Accuracy ve Macro-F1 karşılaştırması
    ├── confusion_matrices.png        # En iyi modellerin karmaşıklık matrisleri
    ├── feature_importances.png       # Random Forest SNP önem sıralaması
    └── ancestry_bias_analysis.png    # Dengeli vs. EUR-ağırlıklı eğitim karşılaştırması
```

---

## 3. HIrisPlex-S Temsili SNP Paneli (18 SNP)

Her SNP diploid genotip olarak **0, 1 veya 2** (taşıdığı efekt aleli sayısı) şeklinde kodlanır:

| rsID | Gen | Kromozom | Efekt / Referans | Ana Özellik |
|------|-----|----------|------------------|-------------|
| `rs12913832` | `HERC2` | 15 | G / A | Göz |
| `rs1800407` | `OCA2` | 15 | T / C | Göz |
| `rs12896399` | `SLC24A4` | 14 | T / G | Göz |
| `rs16891982` | `SLC45A2` | 5 | G / C | Göz / Saç / Ten |
| `rs1393350` | `TYR` | 11 | A / G | Göz / Saç |
| `rs12203592` | `IRF4` | 6 | T / C | Göz / Saç / Ten |
| `rs1805007` | `MC1R` | 16 | T / C | Saç (kızıl majör) |
| `rs1805008` | `MC1R` | 16 | T / C | Saç (kızıl majör) |
| `rs1805005` | `MC1R` | 16 | T / G | Saç (kızıl minör) |
| `rs11547464` | `MC1R` | 16 | A / G | Saç (kızıl majör) |
| `rs12821256` | `KITLG` | 12 | C / T | Saç (sarı) |
| `rs28777` | `SLC45A2` | 5 | A / C | Saç / Ten |
| `rs1426654` | `SLC24A5` | 15 | A / G | Ten |
| `rs1042602` | `TYR` | 11 | A / C | Ten |
| `rs1800414` | `OCA2` | 15 | C / T | Ten (Doğu Asya) |
| `rs885479` | `MC1R` | 16 | A / G | Ten / Saç |
| `rs6119471` | `ASIP` | 20 | C / G | Ten |
| `rs1126809` | `TYR` | 11 | A / G | Ten / Göz |

---

## 4. Yöntem ve ML En İyi Uygulamaları

- **Veri sızıntısını önleme (No Data Leakage):** Veri seti önce popülasyona göre stratifiye edilerek **%75 eğitim (2.250)** / **%25 test (750)** olarak ayrılır. Eksik değer doldurma (`SimpleImputer(strategy="most_frequent")`) ve ölçeklendirme (`StandardScaler`) yalnızca eğitim verisine `fit` edilen `Pipeline` içinde çalıştırılır.
- **Eksik veri simülasyonu:** Adli örneklerdeki allelik dropout'u taklit etmek için SNP matrisinde toplam **1.359 eksik hücre (%2,52)** oluşturulmuştur.
- **Model doğrulama:** Eğitim setinde 5 katlı `StratifiedKFold` çapraz doğrulama, test setinde ise 500 tekrarlı **%95 Bootstrap Güven Aralığı**, Accuracy, Macro-F1, Weighted-F1, ROC-AUC (One-vs-Rest) ve Log-Loss raporlanır.
- **Karşılaştırılan modeller:** `Naive Baseline (DummyClassifier)`, `Logistic Regression`, `Random Forest`, `Gradient Boosting`.

---

## 5. Elde Edilen Bulgular

### 5.1. Popülasyon Bazlı Fenotip Dağılımları
![Popülasyon Bazlı Fenotip Dağılımları](outputs/phenotype_distributions.png)

### 5.2. Test Seti Model Performansı

| Fenotip | Model | CV Macro-F1 | Accuracy (%95 GA) | Macro-F1 | ROC-AUC (OvR) | Log-Loss |
|---------|-------|-------------|-------------------|----------|---------------|----------|
| Göz Rengi | Naive Baseline | 0,2746 | 0,7240 [0,689–0,755] | 0,2800 | 0,5000 | 9,9480 |
| **Göz Rengi** | **Logistic Regression** | **0,7377** | **0,8680 [0,843–0,894]** | **0,8070** | **0,8810** | **0,4410** |
| Göz Rengi | Random Forest | 0,7347 | 0,8560 [0,829–0,883] | 0,7844 | 0,8830 | 0,4260 |
| Göz Rengi | Gradient Boosting | 0,7305 | 0,8440 [0,817–0,871] | 0,7719 | 0,8773 | 0,4313 |
| Saç Rengi | Naive Baseline | 0,1635 | 0,4867 [0,449–0,524] | 0,1637 | 0,5000 | 18,5024 |
| Saç Rengi | Logistic Regression | 0,4552 | 0,8240 [0,794–0,851] | 0,4192 | 0,7338 | 0,5446 |
| **Saç Rengi** | **Random Forest** | **0,4040** | **0,8320 [0,804–0,857]** | **0,4234** | **0,7972** | **0,5367** |
| Saç Rengi | Gradient Boosting | 0,4679 | 0,8133 [0,787–0,841] | 0,4155 | 0,7622 | 0,5508 |
| Ten Rengi | Naive Baseline | 0,1845 | 0,3640 [0,329–0,397] | 0,1779 | 0,5000 | 22,9238 |
| Ten Rengi | Logistic Regression | 0,8043 | 0,8040 [0,775–0,829] | 0,8045 | 0,9430 | 0,4299 |
| Ten Rengi | Random Forest | 0,7959 | 0,7973 [0,770–0,824] | 0,7974 | 0,9412 | 0,4545 |
| **Ten Rengi** | **Gradient Boosting** | **0,7936** | **0,8053 [0,777–0,831]** | **0,8051** | **0,9416** | **0,4389** |

![Model Karşılaştırması](outputs/model_comparison.png)

### 5.3. Doğruluk Paradoksu ve Sınıf Dengesizliği (Saç Rengi)
![Karmaşıklık Matrisleri](outputs/confusion_matrices.png)

- Göz ve ten renginde hem doğruluk hem Macro-F1 dengeli ve yüksektir (`0,80+`).
- **Saç renginde** ise yüksek doğruluğa (`0,8320`) rağmen `Macro-F1` yalnızca **`0,4234`** çıkmıştır; standart Random Forest nadir görülen `Blond` (23 test örneği) ve `Red` (3 test örneği) sınıflarından **0** tanesini doğru tahmin edebilmiştir.
- `class_weight="balanced"` ile eğitilen Logistic Regression, genel doğruluğu `0,6773`'e düşürmek pahasına `Blond` yakalama oranını (recall) **`%34,78`**, `Red` yakalama oranını ise **`%33,33`** seviyesine çıkarmıştır (`Black`: `%84,96`, `Brown`: `%53,15`, `Macro-F1`: `0,4139`). Bu durum, adli uygulamalarda yalnızca `Accuracy` metriğine bakmanın ciddi hata doğurduğunu gösterir.

### 5.4. Biyolojik Doğrulama (Özellik Önemi)
![Özellik Önemi](outputs/feature_importances.png)

Modellerin en çok ağırlık verdiği belirteçler bilinen biyolojiyle örtüşmektedir:
- **Göz rengi:** `rs12913832 (HERC2)` açık ara en belirleyici SNP'dir.
- **Saç rengi:** `rs28777 (SLC45A2)` ve `rs16891982 (SLC45A2)` ilk iki sıradadır.
- **Ten rengi:** `rs1426654 (SLC24A5)`, `rs6119471 (ASIP)`, `rs28777 (SLC45A2)` ve Doğu Asya varyantı `rs1800414 (OCA2)` ilk dört sırayı oluşturur.

### 5.5. Etik ve Popülasyon Yanlılığı Analizi
![Etik ve Yanlılık Analizi](outputs/ancestry_bias_analysis.png)

Eğitim verisi %90 `EUR` / %10 diğer popülasyonlar olacak şekilde yanlı hale getirildiğinde (Logistic Regression):
- **Saç rengi** doğruluğu `EUR` grubunda `+0,53` puan artarken (`0,8989 → 0,9043`), `SAS` grubunda **`-11,76` puan** (`0,7540 → 0,6364`), `AFR` grubunda **`-9,04` puan** (`0,8564 → 0,7660`), `EAS` grubunda **`-4,28` puan** (`0,7861 → 0,7433`) düşmüştür.
- **Ten rengi** doğruluğu `EAS` grubunda **`-7,49` puan** (`0,7647 → 0,6898`), `SAS` grubunda **`-4,28` puan** (`0,5775 → 0,5348`), `AFR` grubunda **`-3,19` puan** (`0,9894 → 0,9574`) düşmüştür.
- **Göz rengi** doğruluğu `SAS` grubunda **`-3,21` puan** (`0,8824 → 0,8503`), `EUR` grubunda **`-3,19` puan** (`0,7500 → 0,7181`) düşmüştür.

**Etik çıkarım:** Yetersiz temsil edilen popülasyonlarda eğitilen FDP modelleri adli soruşturmalarda yanlış yönlendirme (*false lead*) riskini artırır. Bu nedenle FDP çıktıları **kesin kimlik tespiti değil**, belirsizlik aralıklarıyla birlikte raporlanan **yardımcı soruşturma ipucu** olarak değerlendirilmelidir.

### 5.6. Örnek Olay Yeri DNA Profili Tahminleri

| Profil | Göz Rengi (Olasılık) | Saç Rengi (Olasılık) | Ten Rengi (Olasılık) |
|--------|----------------------|----------------------|----------------------|
| **Örnek_A** (Tam profil, açık eğilimli) | Blue (`0,780`) | Brown (`0,824`) | Light (`0,962`) |
| **Örnek_B** (Tam profil, MC1R taşıyıcısı) | Blue (`0,641`) | Brown (`0,870`, Red: `0,053`) | Light (`0,978`) |
| **Örnek_C** (Degrade, 5 SNP eksik) | Brown (`0,918`) | Black (`0,835`) | Dark (`0,991`) |

---

## 6. Nasıl Çalıştırılır?

### Yerel Python 3 Ortamında
```powershell
cd C:\Users\shndo\OneDrive\Masaüstü\antigravity\proje1
.\.venv\Scripts\python.exe forensic-dna-phenotyping\train_and_evaluate.py
```

### Google Colab'da
[forensic_dna_phenotyping.ipynb](forensic_dna_phenotyping.ipynb) dosyasını Google Colab'a yükleyip **Çalıştır → Tümünü Çalıştır** seçeneğiyle tek başına çalıştırabilirsiniz (Colab üzerinde ek dosya gerekmeden veriyi kendisi üretir).

---

## 7. `bio-ai` Reposuna Ödev Olarak Teslim Etme

1. GitHub'da `karakaplanm/bio-ai` reposunu **Fork** edin.
2. Kendi fork'unuzu klonlayın (veya mevcut repoya remote olarak ekleyin).
3. Bu klasörü `assignments/KULLANICI_ADINIZ/forensic-dna-phenotyping/` konumuna kopyalayın.
4. `git add`, `git commit`, `git push` yapıp `karakaplanm/bio-ai` reposunun `main` dalına **Pull Request** açın.

---

## Kaynakça
- Walsh, S. et al. (2017). Global skin colour prediction from DNA. *Human Genetics*, 136, 847–863.
- Chaitanya, L. et al. (2018). The HIrisPlex-S system for eye, hair and skin colour prediction from DNA. *Forensic Science International: Genetics*, 35, 123–135.
- 1000 Genomes Project Consortium (2015). A global reference for human genetic variation. *Nature*, 526, 68–74.
