# ALL Alt Tip Sınıflandırması: Gen Ekspresyonu ile 7 Sitogenetik Alt Tipin Ayrımı

Moleküler Biyoloji ve Genetik dersi proje çalışması. Akut Lenfoblastik Lösemi (ALL) hastalarını mRNA ifade profilinden 7 moleküler/sitogenetik alt tipe sınıflandırır ve ayrımı sağlayan probları raporlar.

## Soru
Morfolojik olarak benzeyen ALL alt tipleri, tedavi protokolü ve prognoz açısından farklıdır. Gen ifadesi bu alt tipleri ne kadar iyi ayırır, ve ayrımı hangi problar taşır?

## Veri
- **Kaynak:** CuMiDa (Curated Microarray Database), `Leukemia_GSE28497.csv`, Affymetrix HG-U133A. [CuMiDa sitesi](https://sbcb.inf.ufrgs.br/cumida)
- **Boyut:** 281 hasta x 22.283 prob, log2 normalize, eksik değer yok. Sağlıklı kontrol yok; yalnızca alt tipler arası karşılaştırma yapılabilir.
- **Sınıflar:** B-CELL_ALL (74, sitogenetik grupla etiketlenmemiş B-ALL), ETV6-RUNX1 (53), HYPERDIP (51), T-ALL (46), TCF3-PBX1 (22), HYPO (18), MLL (17).
- CSV 100 MB'ı aştığı için repoya konmadı. İndirip `data/Leukemia_GSE28497.csv` olarak koyun. Gen sembolleri için GEO'dan GPL96 anotasyonu (`GPL96.annot.gz`) `data/` altına konur (dosya `.gitignore` ile dışlanır).

## Yöntem
Ayrıntılı ve sonuçlardan önce sabitlenmiş tasarım: [`reports/protocol.md`](reports/protocol.md).
- Katmanlı 10-katlı çapraz doğrulama, 3 tekrar (seed 42/43/44), tüm modeller aynı bölünmelerle.
- **Gen seçimi (ANOVA F, k=100) her katın yalnızca eğitim kısmında yapılır** (sklearn `Pipeline`). Böylece test hastalarının bilgisi seçime sızmaz.
- Modeller (tek sabit ayar, hiperparametre taraması yok): doğrusal SVM (C=1), L2 Lojistik Regresyon (C=1), Random Forest (500 ağaç). Sınıf dengesizliği için dengeli sınıf ağırlıkları.
- Birincil metrik makro F1 (sınıflar dengesiz olduğu için doğruluk yanıltıcıdır). Belirsizlik: örnekler üzerinde bootstrap %95 aralığı ve tekrarlar arası min-maks.

## Sonuçlar

| Model | Doğruluk | Makro F1 | Makro F1 %95 bootstrap GA | Tekrar aralığı |
| --- | --- | --- | --- | --- |
| SVM (linear) | 0.816 | 0.804 | [0.767, 0.838] | [0.796, 0.811] |
| Lojistik Regresyon | 0.805 | 0.791 | [0.754, 0.825] | [0.776, 0.799] |
| Random Forest | 0.828 | 0.770 | [0.737, 0.799] | [0.765, 0.775] |

Eşleşmiş makro-F1 farklarının %95 aralıkları üç karşılaştırmada da 0'ı içerir (SVM-LR: [-0.008, 0.036]; SVM-RF: [-0.006, 0.073]; LR-RF: [-0.015, 0.058]). Önceden yazılan karar kuralına göre modeller ayırt edilemez, bu durumda en yalın model olan **doğrusal SVM** seçildi. Makro AUC: SVM 0.923, LR 0.955, RF 0.963. Bu AUC değerleri birebir karşılaştırılamaz (SVM karar fonksiyonu, diğerleri olasılık kullanır).

Alt tip bazında recall (3 tekrarın ortalaması):

| Alt tip | SVM | LR | RF |
| --- | --- | --- | --- |
| T-ALL | 1.000 | 0.978 | 1.000 |
| TCF3-PBX1 | 1.000 | 1.000 | 1.000 |
| MLL | 0.980 | 0.922 | 0.882 |
| ETV6-RUNX1 | 0.906 | 0.925 | 0.962 |
| HYPERDIP | 0.830 | 0.856 | 0.778 |
| B-CELL_ALL (other) | 0.671 | 0.631 | 0.788 |
| HYPO | 0.259 | 0.241 | 0.037 |

![confusion](reports/figures/confusion_matrix.png)

### Hata analizi
- T-ALL, TCF3-PBX1 ve MLL neredeyse hatasız ayrılır. T-ALL T-hücresi soyundan geldiği için B-hücreli alt tiplerden güçlü farklılık beklenir.
- Hatalar B-CELL_ALL (other), HYPERDIP ve HYPO çevresinde toplanır. **HYPO'nun recall'ı düşüktür (SVM: 0.26):** 18 hastanın yaklaşık 10'u B-CELL_ALL'a gider. B-CELL_ALL, belirli bir sitogenetik grupla etiketlenmemiş vakaları içerdiği için bu karışma, o sınıfta hipodiploid vakalar bulunabileceğini düşündürür; bu bir hipotezdir, bu çalışmada test edilmedi. HYPO'nun az örnekli olması da bir nedendir.
- B-CELL_ALL'ın 9 hastası HYPO'ya, 9 hastası HYPERDIP'e gider; sınıf heterojen görünür.

### Kontroller
| Kontrol | Makro F1 (SVM) | Yorum |
| --- | --- | --- |
| Doğru tasarım (kat içi seçim) | 0.804 | Ana sonuç |
| Etiketler karıştırılmış | 0.180 | Şansa yakın (~0.14); sızıntı belirtisi yok |
| Gen seçimi tüm veride (sızıntılı) | 0.812 | Fark yalnızca +0.008; bu veride güçlü sınıf sinyali olduğundan sızıntının etkisi küçük çıktı |

Gen sayısı duyarlılığı (keşifsel, SVM makro F1): k=10: 0.586, k=50: 0.810, k=100: 0.804, k=500: 0.840. Ana sonuç için k=100 önceden sabitlenmişti ve değiştirilmedi; k=500'ün daha iyi görünmesi keşifsel bir gözlemdir.

![controls](reports/figures/controls_and_k.png)

## Gen (prob) analizi ve biyolojik yorum
İki ayrı tablo üretilir, ikisi farklı soruyu cevaplar (prob kimlikleri GPL96 anotasyonuyla gen sembollerine çevrildi; sembolü olmayan problar "(anotasyonsuz)" kalır):

1. **`reports/tables/stable_probes_used_by_model.csv`:** CV katlarının en az %90'ında seçilen problar (89 prob). Modelin gerçekten kullandığı genler bunlardır. İlk 30'unun 25'i T-ALL, 5'i TCF3-PBX1 ile ilişkilidir; çok sınıflı ANOVA sıralaması en çok ayrışan alt tipleri öne çıkarır.
2. **`reports/tables/top_probes_per_subtype.csv`:** Her alt tip için bire-karşı-diğerleri tek-prob AUC sıralaması (tüm veri; yalnızca biyolojik yorum içindir, performans buradan raporlanmaz). `cv_selection_freq` sütunu, probun modelde kullanılıp kullanılmadığını gösterir. HYPERDIP, HYPO ve B-CELL_ALL için bu sıralamadaki ilk problar CV'de hiç seçilmemiştir (sıklık 0).

![heatmap](reports/figures/top_probes_heatmap.png)

### Ayrımı ne taşıyor?
Elle derlenen rol tablosu: [`gene_roles_curated.csv`](reports/tables/gene_roles_curated.csv) (kaynaksız satırlar açıkça işaretlidir).

| Alt tip | Öne çıkan genler (prob AUC) | Rol kategorisi | Kaynak |
| --- | --- | --- | --- |
| T-ALL | CD3D, CD3E, CD3G, CD7 yüksek; CD19, PAX5, BLNK, HLA-DR düşük | Lineage (soy) belirteci: T vs B hücre kimliği | Standart immünofenotip bilgisi (kaynak eklenmedi) |
| TCF3-PBX1 | PBX1 (3 prob, AUC 1.00), WNT16 (AUC 1.00) | Füzyon partneri ve füzyon hedefi | McWhirter 1999 PNAS (PMID 10500199) |
| MLL | LAMP5 (AUC 0.997, 1. sıra), MEIS1, HOXA9, FLT3 | Füzyon hedefi / onkogenik program | Gracia-Maldonado 2022 (PMID 33910331); Rozovskaia 2001 (PMID 11314021); Armstrong 2002 |
| HYPERDIP | RPS4X, HUWE1, UPF3B, PLP2 (X kromozomu) | Kromozom dozu etkisi (keşifsel) | Paulsson 2010 PNAS: +X tipik kazanım |
| HYPO | CLTA, UBAP2, CHMP5, DCTN3 (9. kromozom) | Kromozom dozu etkisi (keşifsel) | Literatür kontrolü yapılmadı |
| ETV6-RUNX1, B-CELL_ALL | KCNN1, PCLO, TCFL5 / PNMA1, TLE4 | Belirsiz | Literatür taranmadı |

**Sorunun cevabı (bu veriyle):** Alt tip ayrımı ağırlıklı olarak (1) soy/farklılaşma belirteçlerinden (T-ALL), (2) füzyon proteininin kendisi ve hedef genlerinden (TCF3-PBX1, MLL) ve (3) kromozom kopya sayısı farkından (HYPERDIP, HYPO; keşifsel) geliyor. İlk sıralarda "klasik tümör baskılayıcı gen kaybı" olarak net okunan bir gen görmedik. PAX5 en yakın örnektir, ancak bu veride B hücre soy belirteci olarak (T-ALL'da düşük) ayrışıyor; B-ALL'daki sık somatik değişikliği (Gu 2019, PMID 30643249) bu veriden çıkarılamaz.

**Pozitif kontrol (MLL):** Literatürde MLL-rearranged lösemide yüksek bilinen genlerin 22.283 prob içindeki sırası: MEIS1 AUC 0.934 (36. sıra), HOXA9 0.868 (208.), FLT3 0.835 (454.), PROM1 0.837 (435.), CSPG4 0.893 (98.) ([`mll_positive_controls.csv`](reports/tables/mll_positive_controls.csv)). Bilinen genler beklenen yönde ve yaklaşık ilk %2 içinde çıktı; süreç biyolojik olarak makul.

### Kromozom zenginleşmesi (keşifsel)
Bu analiz gen sembolleri görüldükten sonra tasarlanmıştır, birincil sonuç değildir ([`chromosome_enrichment_exploratory.csv`](reports/tables/chromosome_enrichment_exploratory.csv)). Her alt tipte AUC'ye göre ilk 50 probun hangi kromozomda toplandığına bakıldı (Fisher testi, Bonferroni düzeltmeli):

| Alt tip, yön | Kromozom | İlk 50'de | Arka plan | Bonferroni p |
| --- | --- | --- | --- | --- |
| HYPERDIP, yüksek | X | 29 / 49 | %4.0 | < 0.001 |
| HYPO, düşük | 9 | 29 / 49 | %3.7 | < 0.001 |
| T-ALL, düşük | 6 | 17 / 50 | %5.8 | < 0.001 |
| ETV6-RUNX1, düşük | 17 | 11 / 50 | %5.9 | 0.043 |

Yorum ve uyarılar:
- HYPERDIP'te X kromozomu genlerinin yüksek olması, bu alt tipte tipik olan X kazanımıyla uyumludur ([Paulsson 2010](https://pmc.ncbi.nlm.nih.gov/articles/PMC3003126)). Ancak hastaların cinsiyeti veride yoktur; X genleri cinsiyete göre de değişebileceğinden, cinsiyet dağılımı bu sinyali etkilemiş olabilir.
- HYPO'da 9. kromozom genlerinin düşük olması dikkat çekicidir ama bu bulgu için literatür kontrolü yapılmadı; kopya sayısı kaybı olduğu bu veriyle gösterilmedi (ifade verisidir, DNA değil).
- T-ALL'daki 6. kromozom düşüşü kopya sayısı değil, 6p21'deki HLA (MHC sınıf II) gen kümesinin B hücre soyuna özgü yüksek ifadesinden gelir (HLA-DR, -DP, -DM). Bu nedenle kromozom zenginleşmesi her zaman kopya sayısı anlamına gelmez.
- ETV6-RUNX1, 17. kromozom: sınırda anlamlı, yorumlanmadı.
- Birim problardır; aynı gen birden fazla probla temsil edildiği için testler tam bağımsız değildir.

## Sınırlılıklar
- Tek veri seti, bağımsız doğrulama kohortu yok.
- Sağlıklı kontrol yok: "tümörü normalden ayıran onkogen/tümör baskılayıcı" sorusu bu veriyle cevaplanamaz, yalnızca alt tipler arası fark incelenir.
- Bootstrap aralığı örneklem değişkenliğini yansıtır; küçük sınıflarda (MLL 17, HYPO 18) alt tip bazında aralıklar çok daha geniştir ve burada ayrıca hesaplanmamıştır.
- Hastaların cinsiyeti ve gerçek karyotip/kopya sayısı verisi yok; kromozom dozu yorumları ifade verisinden dolaylı çıkarımdır.
- Doğrulanmamış varsayım: `B-CELL_ALL` etiketinin "sınıflandırılamayan B-ALL" anlamına geldiği (veri setinin kaynak yayınına bakılarak teyit edilmeli).

## Çalıştırma
```bash
pip install -r requirements.txt
python main.py --csv data/Leukemia_GSE28497.csv --annotation data/GPL96.annot.gz   # ~1 dk, 2 çekirdek
```
Çıktılar: `reports/metrics.json`, `reports/tables/*.csv`, `reports/figures/*.png`. Rastgelelik sabit seed'lidir; iki çalıştırma aynı sonucu verir.

## Dosya yapısı
```
├── main.py                 # tüm pipeline
├── src/data.py             # veri yükleme
├── src/models.py           # SVM / LR / RF pipeline'ları (gen seçimi dahil)
├── src/evaluate.py         # tekrarlı CV, bootstrap, kontroller
├── src/genes.py            # prob sıralaması, kararlı prob tablosu, anotasyon, kromozom analizi
└── reports/                # protocol.md, metrics.json, tables/, figures/
```

## Kaynakça
- McWhirter JR ve ark. (1999). Oncogenic homeodomain transcription factor E2A-Pbx1 activates a novel WNT gene in pre-B acute lymphoblastoid leukemia. PNAS 96:11464-11469. PMID 10500199.
- Gracia-Maldonado G ve ark. (2022). LAMP-5 is an essential inflammatory-signaling regulator and novel immunotherapy target for MLL-rearranged acute leukemia. Haematologica 107:803-815. PMID 33910331.
- Rozovskaia T ve ark. (2001). Upregulation of Meis1 and HoxA9 in acute lymphocytic leukemias with the t(4;11) abnormality. Oncogene 20:874-878. PMID 11314021.
- Armstrong SA ve ark. (2002). MLL translocations specify a distinct gene expression profile that distinguishes a unique leukemia. Nat Genet 30:41-47.
- Paulsson K ve ark. (2010). Genetic landscape of high hyperdiploid childhood acute lymphoblastic leukemia. PNAS 107:21719-21724.
- Gu Z ve ark. (2019). PAX5-driven subtypes of B-progenitor acute lymphoblastic leukemia. Nat Genet 51:296-307. PMID 30643249.
- Feltes BC, Chandelier EB, Grisci BI, Dorn M. (2019). CuMiDa: An Extensively Curated Microarray Database for Benchmarking and Testing of Machine Learning Approaches in Cancer Research. J Comput Biol 26(4):376-386.
