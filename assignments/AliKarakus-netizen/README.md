# 🦠 Antibiyotik Direnci (AMR) Tahmini ve Açıklanabilir Yapay Zekâ

**Öğrenci / GitHub:** [`AliKarakus-netizen`](https://github.com/AliKarakus-netizen)  
**Ders:** Biyolojide Yapay Zekâ (Bio-AI)  
**Organizma Modeli:** *Escherichia coli* (literatür temelli sentetik kohort)  
**Çalıştırma Ortamı:** Python 3 / Google Colab  
**Klasör Yapısı:**
- [`amr_resistance_prediction.ipynb`](./amr_resistance_prediction.ipynb) — Google Colab / Jupyter notebook
- [`amr_resistance_prediction.py`](./amr_resistance_prediction.py) — Terminalden çalıştırılabilir Python betiği
- [`requirements.txt`](./requirements.txt) — Python bağımlılıkları
- [`data/amr_ecoli_cohort.csv`](./data/amr_ecoli_cohort.csv) ve [`data/README.md`](./data/README.md) — 1.500 izolatlık veri seti ve veri sözlüğü
- [`tests/test_amr_pipeline.py`](./tests/test_amr_pipeline.py) — Şema, etiket tutarlılığı, veri sızıntısı ve pipeline duman testleri

---

## 1. Biyolojik Arka Plan ve Problem Tanımı

Antimikrobiyal direnç (AMR), bakterilerin antibiyotiklere karşı hayatta kalma ve çoğalma yeteneği kazanmasıyla ortaya çıkan küresel bir halk sağlığı sorunudur. Bu proje, *Escherichia coli*'de sık görülen direnç mekanizmalarını kullanarak gen/mutasyon profillerinden antibiyotik direncini tahmin eden ve kararlarını açıklanabilir yapay zekâ (XAI) yöntemleriyle yorumlayan bir iş akışı sunar.

```text
[ Gen / Mutasyon + Bağlam Özellikleri (15 AMR geni + 2 kontrol + 4 bağlam) ]
                                    |
        [ Biyolojik Özet Öznitelikler (5 türetilmiş özellik) ]
                                    |
       [ Sızıntısız Pipeline (ColumnTransformer + 5-Katlı Stratified CV) ]
                                    |
     +------------------------------+------------------------------+
     |                                                             |
[ Ana Görev: 3 Sınıf (S / SR / MDR) ]      [ Ek Analiz: 4 Antibiyotik Sınıfı ]
```

### Hedef Sınıflar
- **`S` (Duyarlı):** 4 antibiyotik sınıfının hiçbirine direnç yok.
- **`SR` (Tek/İki Sınıf Dirençli):** 1 veya 2 antibiyotik sınıfına direnç.
- **`MDR` (Çoklu İlaç Dirençli):** 3 veya 4 antibiyotik sınıfına direnç.

> **Şeffaflık Notu:** Notebook, harici dosya indirme veya bozuk bağlantı riski olmadan Google Colab'da tek tıkla çalışabilmesi için literatür temelli **sentetik (simüle edilmiş)** 1.500 *E. coli* izolatı kullanır. Plazmid ko-oküransı, sınıf 1 integron bağlantısı, sıralı florokinolon mutasyonu (`gyrA → parC`), sessiz gen olasılığı ve ölçüm gürültüsü modellenmiştir. Sonuçlar eğitim amaçlıdır; klinik tanı/tedavi kararı yerine geçmez. Kendi gerçek CSV veri setinizi yüklemek için notebook içindeki `REAL_DATA_PATH` değişkenini kullanabilirsiniz.

---

## 2. Veri Yapısı ve Öznitelik Mühendisliği

- **15 AMR geni / mutasyonu:** `bla_tem`, `bla_ctxm`, `bla_ndm`, `ampc_promoter`, `gyra_s83l`, `parc_s80i`, `qnrs`, `aac6_ib`, `aph3_ia`, `teta`, `sul1`, `dfra1`, `acrab_efflux`, `ompf_loss`, `mara_overexp`
- **2 nötr kontrol özelliği:** `housekeeping_var1`, `neutral_snp2` (modelin gürültüden kaçındığını ve XAI doğruluğunu test etmek için)
- **4 genomik/epidemiyolojik bağlam özelliği:** `gc_content`, `plasmid_count`, `integron_detected`, `isolation_source` (`Klinik_Hastane`, `Klinik_Ayaktan`, `Cevre_Su`, `Gida_Hayvan`)
- **5 türetilmiş biyolojik skor** *(etiket bilgisi kullanmadan hesaplanır)*:
  - `beta_lactamase_count`
  - `fq_target_mut_count`
  - `efflux_porin_score`
  - `total_amr_gene_burden`
  - `mobile_risk_index`

---

## 3. Yapay Zekâ İş Akışı ve Doğrulama Stratejisi

- **Sızıntısız Bölme:** Tabakalı `%80` eğitim / `%20` test bölme; ölçekleme (`StandardScaler`) ve kategorik kodlama (`OneHotEncoder`) `ColumnTransformer` + `Pipeline` içinde yalnızca eğitim katlarında öğrenilir.
- **Karşılaştırılan Modeller (5-Katlı Tabakalı CV):**
  - `DummyClassifier` (referans taban)
  - `LogisticRegression`
  - `RandomForestClassifier`
  - `ExtraTreesClassifier`
  - `GradientBoostingClassifier`
  - `HistGradientBoostingClassifier`
  - `SVC (RBF)`
  - `XGBClassifier` *(Colab'da kuruluysa otomatik dahil edilir)*
- **Hiperparametre Optimizasyonu:** CV `Macro F1` skoruna göre ilk 2 model için `GridSearchCV`.
- **Değerlendirme Metrikleri:** Accuracy, Balanced Accuracy, Macro F1, Weighted F1, One-vs-Rest ROC-AUC ve Precision-Recall (AP).
- **Ek Analizler:**
  - 4 antibiyotik sınıfı (**β-Laktam**, **Florokinolon**, **Aminoglikozit**, **Tetrasiklin**) için ayrı ikili tahmin modelleri.
  - **XAI:** Permütasyon önemi ve isteğe bağlı **SHAP** analizi.
  - **Domain Shift Testi:** Yalnızca hastane izolatlarıyla eğitilen modelin çevresel/gıda izolatlarındaki genellenebilirlik kaybı.
  - **Tahmin Arayüzü:** `predict_isolate()` ile 4 örnek senaryo.

---

## 4. Kurulum ve Çalıştırma

### Google Colab
1. [Google Colab](https://colab.research.google.com/) adresini açın.
2. **Dosya → Not defteri yükle** seçeneği ile `amr_resistance_prediction.ipynb` dosyasını yükleyin.
3. Üst menüden **Çalışma zamanı → Tümünü çalıştır** seçeneğine tıklayın.
4. *(Not: `xgboost` veya `shap` kurulu değilse notebook otomatik kurmaya çalışır; kurulamazsa alternatif modellerle kesintisiz devam eder.)*

### Yerel Ortam (Terminal / VS Code)
```bash
cd assignments/AliKarakus-netizen
pip install -r requirements.txt
python amr_resistance_prediction.py
```

Betik ve notebook, klasördeki `data/amr_ecoli_cohort.csv` dosyasını otomatik yükler (`S=242 / %16.1`, `SR=945 / %63.0`, `MDR=313 / %20.9`; direnç oranları: β-Laktam `%42.4`, Florokinolon `%38.9`, Aminoglikozit `%39.1`, Tetrasiklin `%40.1`). Dosya bulunmazsa aynı biyolojik modelle otomatik yeniden üretir. Çalıştırıldığında tüm metrik tabloları ve 11 grafik `outputs/` ve `outputs/figures/` klasörlerine kaydedilir.

### Testleri Çalıştırma
```bash
cd assignments/AliKarakus-netizen
python -m unittest discover -s tests -v
```
*(veya `pytest -v`)*

Test paketi; `data/amr_ecoli_cohort.csv` şemasını ve boş değer kontrolünü, etiket tutarlılığını (`amr_profile` ↔ `n_resistant_classes`), notebook JSON ve `.py` sözdizimi geçerliliğini, `NUMERIC_FEATURES` içinde veri sızıntısı olmadığını ve `scikit-learn` kuruluysa uçtan uca bir `Pipeline` duman testini doğrular.

> Metrik tabloları ve grafikler kod çalıştırıldığında dinamik olarak üretilir; bu nedenle bu README'de çalıştırılmamış model doğruluk skorlarına yer verilmemiştir.

---

## 5. Üretilen Çıktılar (`outputs/`)

Notebook çalıştırıldığında aşağıdaki dosyalar otomatik oluşturulur (`.pt`, `.h5`, `.onnx` model ağırlığı üretilmez — repo `.gitignore` kurallarıyla uyumludur):

- **Tablolar:** `amr_ecoli_cohort.csv`, `model_comparison_cv.csv`, `hyperparameter_tuning.csv`, `per_antibiotic_results.csv`, `permutation_importance.csv`, `source_bias_analysis.csv`, `metrics_summary.json`
- **Grafikler (`outputs/figures/`):**
  - `01_eda_class_and_source.png`
  - `02_eda_gene_prevalence_heatmap.png`
  - `03_eda_gene_cooccurrence.png`
  - `04_eda_pca_projection.png`
  - `05_model_comparison_cv.png`
  - `06_confusion_matrix.png`
  - `07_roc_and_pr_curves.png`
  - `08_per_antibiotic_performance.png`
  - `09_permutation_importance.png`
  - `10_shap_importance.png` *(SHAP aktifse)*
  - `11_domain_shift_analysis.png`

---

## 6. Sınırlılıklar ve Kaynakça

- Sentetik veri kullanıldığı için klinik duyarlılık/özgüllük iddiası taşımaz; gerçek genomik çalışmalarda filogenetik/soy tabanlı bölme ve dış doğrulama gerekir.
- World Health Organization (WHO). *Antimicrobial Resistance*. https://www.who.int/health-topics/antimicrobial-resistance
- Feldgarden, M. et al. (2021). AMRFinderPlus and the Reference Gene Catalog facilitate examination of the genomic links among antimicrobial resistance, stress response, and virulence. *Scientific Reports*, 11, 12728.
- Nguyen, M. et al. (2019). Using machine learning to predict antimicrobial MICs and associated genomic features for nontyphoidal *Salmonella*. *Journal of Clinical Microbiology*, 57(2), e01260-18.
