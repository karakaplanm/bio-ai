# 🦠 Bağırsak Mikrobiyomu Hastalık Sınıflandırması ve Açıklanabilir Yapay Zekâ

**Öğrenci / GitHub:** [`berivancelebi`](https://github.com/berivancelebi)  
**Ders:** Biyolojide Yapay Zekâ (Bio-AI)  
**Alan:** Metagenomik, Kompozisyonel Veri Analizi (CoDA) & Açıklanabilir Yapay Zekâ (XAI)  
**Çalıştırma Ortamı:** Python 3 / Google Colab  

**Klasör Yapısı:**
- [`gut_microbiome_classifier.ipynb`](./gut_microbiome_classifier.ipynb) — Google Colab / Jupyter notebook
- [`gut_microbiome_classifier.py`](./gut_microbiome_classifier.py) — Terminalden çalıştırılabilir Python betiği
- [`requirements.txt`](./requirements.txt) — Python bağımlılıkları
- [`data/gut_microbiome_cohort.csv`](./data/gut_microbiome_cohort.csv) ve [`data/README.md`](./data/README.md) — 1.200 örnekli kompozisyonel veri seti ve veri sözlüğü
- [`tests/test_microbiome_pipeline.py`](./tests/test_microbiome_pipeline.py) — Şema, kompozisyonel toplam (`=1.0`), sızıntısızlık ve CLR/pipeline duman testleri

---

## 1. Biyolojik Arka Plan ve Problem Tanımı

İnsan bağırsak mikrobiyomundaki dengesizlik (**disbiyozis**), İnflamatuar Bağırsak Hastalığı (**IBD**) ve **obezite/metabolik sendrom** ile yakından ilişkilidir. Bu projede 16S rRNA tarzı **kompozisyonel göreli bolluk profilleri** (20 takson, her örnekte toplam `= 1.0`) kullanılarak üç klinik sınıf ayrıştırılır:

- `0` — **`Saglikli`** (`475` örnek, `%39.6`)
- `1` — **`IBD`** (`390` örnek, `%32.5`)
- `2` — **`Obezite_Metabolik`** (`335` örnek, `%27.9`)

```text
[ 20 Takson Göreli Bolluğu (Σ = 1.0) + 4 Klinik Bağlam ]
                          |
   [ 7 Ekolojik İndeks + Özel CLRTransformer (CoDA) ]
                          |
[ Sızıntısız Pipeline + 5-Katlı Stratified CV (7–8 Model) ]
                          |
[ Temsil Ablasyonu + XAI (Permütasyon/SHAP) + Antibiyotik Confounder Analizi ]
```

> **Şeffaflık Notu:** Veri seti literatürdeki mikrobiyom örüntülerini (SCFA üreticileri vs. patobiyontlar, sıfır-şişkinlik, lifli beslenme etkisi ve antibiyotik karıştırıcısı) yansıtan **sentetik** bir kohorttur; klinik tanı amacı taşımaz. Gerçek 16S/shotgun CSV dosyalarınızı notebook/betik içindeki `REAL_DATA_PATH` ayarından yükleyebilirsiniz.

---

## 2. Öznitelik Mühendisliği ve Yöntem

- **Kompozisyonel Dönüşüm (`CLRTransformer`):** Her örnek için satır bazlı Centered Log-Ratio dönüşümü uygulanır.
- **7 Ekolojik / Disbiyozis İndeksi** *(etiket bilgisi kullanılmadan hesaplanır)*:
  - `shannon_entropy`, `simpson_index`, `richness_observed`
  - `scfa_producer_sum`, `pathobiont_sum`
  - `fb_log_ratio` ($\ln(\text{Firmicutes} / \text{Bacteroidetes})$)
  - `dysbiosis_index` ($\ln(\text{Patobiyont} / \text{SCFA})$)
- **Temsil Ablasyonu:** `Ham Takson (20)` vs. `CLR Takson (20)` vs. `CLR + Ekoloji (27)` vs. `CLR + Ekoloji + Bağlam (31)`
- **Karşılaştırılan Modeller:** `Dummy`, `Logistic Regression`, `Random Forest`, `Extra Trees`, `Gradient Boosting`, `HistGradientBoosting`, `SVC (RBF)` ve kuruluysa `XGBoost`; en iyi 2 model için `GridSearchCV`.
- **XAI & Etik / Karıştırıcı Kontrolü:**
  - 2 nötr kontrol taksonu (`lactococcus_ctrl`, `halomonas_ctrl`) ile permütasyon önemi doğrulaması + isteğe bağlı **SHAP** analizi
  - Yakın tarihli **antibiyotik kullanımı (`antibiotic_recent`)** katmanında performans karşılaştırması

---

## 3. Kurulum ve Çalıştırma

### Google Colab
1. [Google Colab](https://colab.research.google.com/) adresini açın.
2. **Dosya → Not defteri yükle** ile `gut_microbiome_classifier.ipynb` dosyasını yükleyin.
3. **Çalışma zamanı → Tümünü çalıştır** seçeneğine tıklayın.

### Yerel Ortam (Terminal / VS Code)
```bash
cd assignments/berivancelebi
pip install -r requirements.txt
python gut_microbiome_classifier.py
```

### Testleri Çalıştırma
```bash
cd assignments/berivancelebi
python -m unittest discover -s tests -v
```
*(veya `pytest -v`)*

> Metrik tabloları ve 10 grafik (`outputs/` ve `outputs/figures/`) kod çalıştırıldığında dinamik olarak üretilir; bu nedenle bu README'de çalıştırılmamış model doğruluk skorlarına yer verilmemiştir.

---

## 4. Kaynakça

- Gloor, G. B., Macklaim, J. M., Pawlowsky-Glahn, V., & Egozcue, J. J. (2017). Microbiome datasets are compositional: And this is not optional. *Frontiers in Microbiology*, 8, 2224.
- Lloyd-Price, J. et al. (2019). Multi-omics of the gut microbial ecosystem in inflammatory bowel diseases. *Nature*, 569, 655–662.
- Pasolli, E. et al. (2016). Machine learning meta-analysis of large metagenomic datasets: Tools and biological insights. *PLOS Computational Biology*, 12(7), e1004977.
