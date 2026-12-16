# 🧬🤖 Yapay Zekâ ile Gen-Hastalık İlişkisi Analizi

**Öğrenci:** Esra Ulun
**Ders:** Biyolojide Yapay Zekâ (*Artificial Intelligence in Biology – Bio-AI*)
**Proje:** #6 – Gen-Hastalık İlişkisi (*Çok Kolay*)
**Programlama Dili & Ortam:** Python 3 (Google Colab / VS Code)
**Klasör Konumu:** `assignments/Esra-Ulun/`
**Ana Dosyalar:** `gene_disease_analyzer.py` | `advanced_analyses.py` | `gene_disease_drug_chain.py` | `gene_disease_analyzer.ipynb` | `requirements.txt`

---

## 📌 1. Problem Tanımı

Kullanıcı bir **gen** seçer. Sistem bu genin:

1. Hangi **hastalıklarla** ilişkili olduğunu,
2. Biyolojik **görevini (fonksiyonunu)**,
3. İlgili **moleküler mekanizmaları**,
4. **Kalıtım modelini** ve **kromozom konumunu**

anlaşılır biçimde gösterir. Ayrıca bir **yapay zekâ** bileşeni, seçilen gene
biyolojik olarak en benzer genleri bulur ve serbest metin sorgusuyla anlamsal
arama yapar.

> **Örnek genler:** `HBB` (orak hücre anemisi), `CFTR` (kistik fibroz), `F8` (hemofili A)

---

## 🧠 2. Yapay Zekâ Yaklaşımı (Gene-Disease Relationship Analysis)

Her gen; **görevi + ilişkili hastalıkları + mekanizması + kategorisi + kalıtımı**
birleştirilerek bir "biyolojik metin belgesine" dönüştürülür. Bu belgeler
**TF-IDF** (Term Frequency–Inverse Document Frequency) vektörlerine çevrilir ve
genler arasında **kozinüs benzerliği (cosine similarity)** hesaplanır.

Bu, **denetimsiz (unsupervised)** klasik bir Doğal Dil İşleme / bilgi-geri-getirme
(information retrieval) yöntemidir ve şunları sağlar:

- **Gen-gen ilişkisi:** Seçilen gene biyolojik olarak en yakın genleri sıralar
  (ortak mekanizma / hastalık kategorisi çıkarımı).
- **Anlamsal arama:** `"kanama bozukluğu"`, `"kanser DNA onarım"` gibi serbest
  metin sorgularıyla en ilgili genleri bulur.

```
  Gen Bilgi Tabanı (14 gen)
        │
        ▼
  "Biyolojik metin belgesi"  (görev + hastalık + mekanizma + kategori)
        │
        ▼
  TF-IDF Vektörleştirme  (1–2 gram, stop-word temizliği)
        │
        ▼
  Kozinüs Benzerliği  ──►  Gen-gen benzerlik matrisi (N×N)
        │                        └► Isı haritası (heatmap)
        ▼
  Sorgu vektörü  ──►  Anlamsal arama (en ilgili genler)
```

Yöntem **internet bağlantısı gerektirmez**; tüm bilgi tabanı yereldir ve eğitim
amaçlıdır.

---

## 🗂️ 3. Bilgi Tabanındaki Genler (14 adet)

| Gen | Protein | Kromozom | Kalıtım | Örnek Hastalık |
| :-- | :-- | :-- | :-- | :-- |
| **HBB** | Beta-globin | 11p15.4 | Otozomal resesif | Orak hücre anemisi, Beta-talasemi |
| **CFTR** | Klor kanalı | 7q31.2 | Otozomal resesif | Kistik fibroz |
| **F8** | Faktör VIII | Xq28 | X'e bağlı resesif | Hemofili A |
| **F9** | Faktör IX | Xq27.1 | X'e bağlı resesif | Hemofili B |
| **DMD** | Distrofin | Xp21.2 | X'e bağlı resesif | Duchenne/Becker musküler distrofi |
| **HTT** | Huntingtin | 4p16.3 | Otozomal dominant | Huntington hastalığı |
| **BRCA1** | DNA onarım | 17q21.31 | Otozomal dominant | Kalıtsal meme/over kanseri |
| **TP53** | p53 | 17p13.1 | Otozomal dominant | Li-Fraumeni, çeşitli kanserler |
| **LDLR** | LDL reseptörü | 19p13.2 | Otozomal dominant | Ailesel hiperkolesterolemi |
| **PAH** | Fenilalanin hidroksilaz | 12q23.2 | Otozomal resesif | Fenilketonüri (PKU) |
| **G6PD** | G6PD enzimi | Xq28 | X'e bağlı resesif | G6PD eksikliği / favizm |
| **FMR1** | FMRP | Xq27.3 | X'e bağlı | Frajil X sendromu |
| **HEXA** | Hekzozaminidaz A | 15q23 | Otozomal resesif | Tay-Sachs hastalığı |
| **MECP2** | MeCP2 | Xq28 | X'e bağlı dominant | Rett sendromu |

---

## 📊 4. Örnek Çıktı

Yapay zekânın bulduğu gen-gen ilişkileri biyolojik olarak anlamlıdır:

- **F8 ↔ F9** → benzerlik `0.62` (her ikisi de hemofili / pıhtılaşma faktörü)
- **BRCA1 ↔ TP53** → benzerlik `0.38` (tümör baskılayıcı, DNA bütünlüğü)
- **FMR1 ↔ MECP2** → benzerlik `0.23` (nörogelişimsel, X'e bağlı)
- **PAH ↔ G6PD** → metabolik enzim grubu

`gene_similarity_heatmap.png` bu benzerlik matrisini ısı haritası olarak gösterir.

Anlamsal arama örnekleri:

| Sorgu | En ilgili genler |
| :-- | :-- |
| `kanama bozukluğu` | F9, F8 |
| `kanser DNA onarım` | BRCA1, TP53 |
| `akciğer mukus` | CFTR |

---

## 🔬 5. İleri Analizler (`advanced_analyses.py`)

Temel arama aracının üzerine, **gerçek veri** ve **makine öğrenmesi** tabanlı
beş ayrı analiz eklenmiştir. Çıktılar: `advanced_analysis_report.png` (6 panelli
özet) ve `open_targets_associations.csv`.

### A) Gerçek Gen-Hastalık İlişki Skorları (Open Targets Platform)
Her gen için en güçlü hastalık ilişkileri, [Open Targets Platform](https://platform.opentargets.org)
GraphQL API'sinden çekilen **kanıta dayalı birliktelik (association) skorları**
ile gösterilir. En yüksek skorlu ilişkiler biyolojik beklentiyle uyumludur:

| Gen | En güçlü ilişki | OT skoru |
| :-- | :-- | :-: |
| CFTR | cystic fibrosis | **0.92** |
| F8 | hemophilia A | **0.91** |
| PAH | phenylketonuria | **0.89** |
| F9 | hemophilia B | **0.89** |
| MECP2 | Rett syndrome | **0.88** |
| BRCA1 | breast cancer | 0.84 |
| HBB | beta thalassemia | 0.84 |

*(Tam tablo – 14 gen × 6 hastalık = 84 ilişki – `open_targets_associations.csv` içindedir.)*

### B) Hiyerarşik Kümeleme (Dendrogram)
TF-IDF kozinüs uzaklıklarından genler **otomatik olarak** biyolojik ailelere
ayrılır. En yakın çift **F8–F9** (hemofili), ardından **BRCA1–TP53** (tümör
baskılayıcı) birlikte kümelenir.

### C) PCA ile Boyut İndirgeme
Genlerin anlamsal uzaydaki dağılımı 2 boyuta indirgenip biyolojik sisteme göre
renklendirilir; aynı sistemdeki genler yakın konumlanır.

### D) Denetimli Sınıflandırma (Makine Öğrenmesi)
Yalnızca metinsel özniteliklerden (TF-IDF) bir genin **hangi biyolojik sisteme**
(Hematoloji / Onkoloji / Nöroloji / Metabolik) ait olduğu tahmin edilir.

- **Model:** Multinomial Naive Bayes
- **Doğrulama:** Leave-One-Out Cross-Validation (N=14)
- **Doğruluk:** **%78.6 (11/14)** — çoğunluk sınıfı taban çizgisi ~%36
- Hatalar biyolojik olarak açıklanabilir: enzim-eksikliği genleri (PAH, G6PD,
  HEXA) metabolik/hematolojik sınırda yer alır.

### E) Betimsel İstatistikler
Kalıtım modeli, kromozom tipi (8 otozom / 6 X'e bağlı) ve mutasyon mekanizması
(işlev kaybı, enzim eksikliği, tekrar genişlemesi, delesyon, inversiyon, nokta
mutasyonu…) dağılımları.

---

## 🔗 6. Gen → Hastalık → İlaç Zinciri (`gene_disease_drug_chain.py`)

Zinciri tamamlar: **bir gen bozulduğunda hangi hastalık olur ve bu hedefe
yönelik hangi ilaçlar geliştirilmiştir?** Veriler [Open Targets](https://platform.opentargets.org)
(`drugAndClinicalCandidates`) + ChEMBL'den çekilip, ilgili geni **doğrudan
hedefleyen** ve ana hastalıkla eşleşen ilaçlar elle seçilerek derlenmiştir.

```
     GEN   ───►   HASTALIK          ───►   HEDEFLİ İLAÇ (klinik aşama)
     CFTR  ───►   Kistik fibroz     ───►   Ivacaftor, Elexacaftor (Onaylı)
     F8    ───►   Hemofili A        ───►   Efanesoctocog alfa (Onaylı),
                                           Giroctocogene fitelparvovec (Faz 3, gen tedavisi)
     DMD   ───►   Duchenne MD       ───►   Eteplirsen, Casimersen (ekzon atlama, Onaylı)
     HTT   ───►   Huntington        ───►   Tominersen (Faz 3, antisens)
     PAH   ───►   Fenilketonüri     ───►   Sapropterin (Onaylı)
```

**Örnek çıktılar (çalıştırıldığında üretilir):**

| | |
| :-- | :-- |
| `gene_disease_drug_chain.png` | 3 sütunlu **zincir diyagramı** (gen → hastalık → ilaç), kenarlar klinik aşamaya göre renkli |
| `drug_modality_report.png` | Tedavi **modalitesi** (küçük molekül, gen tedavisi, oligonükleotit, protein) ve **klinik aşama** dağılımı |
| `gene_disease_drug_chain.csv` | 20 ilaç kaydı (gen, hastalık, ilaç, modalite, aşama) |

**Bulgular:**
- 8 gen için **20 hedefli ilaç**; 14'ü onaylı, 5'i Faz 3, 1'i geri çekilmiş.
- En sık modalite küçük molekül (8), ardından **gen tedavisi (5)** — nadir
  hastalık tedavilerinde gen/oligonükleotit yaklaşımlarının yükselişini gösterir.
- **Dürüst not:** BRCA1, LDLR, G6PD, FMR1, HEXA, MECP2 için geni *doğrudan*
  hedefleyen onaylı ilaç yoktur (ör. BRCA1 → tedavi PARP inhibitörleri ile ama
  hedef PARP; LDLR → statinler/PCSK9 inhibitörleri üzerinden). Modül bunu açıkça belirtir.

---

## 🚀 7. Kurulum ve Çalıştırma

### Yerel Ortamda (Terminal / VS Code)
```bash
cd assignments/Esra-Ulun
pip install -r requirements.txt

# Otomatik demo (HBB, CFTR, F8 + anlamsal arama + ısı haritası):
python gene_disease_analyzer.py

# Etkileşimli menü (gen seç / serbest metin sorgusu):
python gene_disease_analyzer.py -i

# İleri analizler (gerçek OT verisi + ML + istatistik + 6 panelli rapor):
python advanced_analyses.py

# Gen → hastalık → ilaç zinciri (diyagram + modalite/aşama + CSV):
python gene_disease_drug_chain.py
```

### Google Colab Üzerinden
1. `gene_disease_analyzer.ipynb` **ve** `gene_disease_analyzer.py` dosyalarını
   Colab ortamına yükleyin.
2. **Çalışma Zamanı ➔ Tümünü Çalıştır** ile tüm hücreleri yürütün.

### Etkileşimli Menü Komutları
- **Numara (1–14)** veya **gen adı** (örn. `HBB`): gen profilini gösterir.
- **S**: serbest metin sorgusu (örn. `kanama bozukluğu`).
- **Q**: çıkış.

---

## ⚠️ 8. Sınırlamalar

- Bilgi tabanı **eğitim amaçlı** olarak elle derlenmiştir (OMIM, Ensembl, UniProt
  referans alınmıştır); **klinik veya tanısal amaçla kullanılamaz**.
- Benzerlik, metin tabanlı (TF-IDF) olduğundan terim örtüşmesine duyarlıdır;
  derin biyolojik ağ/ontoloji ilişkilerini modellemez.

---

## 📚 9. Kaynaklar

1. **Open Targets Platform** – Ochoa, D., et al. (2023). *Nucleic Acids Research*,
   51(D1), D1353–D1359. <https://platform.opentargets.org>
2. **OMIM** – Online Mendelian Inheritance in Man, <https://omim.org>
3. **Ensembl** Genome Browser, <https://www.ensembl.org>
4. **UniProt** Protein Knowledgebase, <https://www.uniprot.org>
5. Salton, G., & Buckley, C. (1988). *Term-weighting approaches in automatic text
   retrieval.* Information Processing & Management, 24(5), 513–523.
