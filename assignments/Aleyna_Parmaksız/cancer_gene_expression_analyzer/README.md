# 🧬 Kanser Gen İfadesi Analizcisi (Cancer Gene Expression Analyzer)
### *Meme Kanseri ve Normal Doku Arasındaki Gen İfadesi Farklılıklarının Biyoinformatik ve Makine Öğrenimi ile Analizi*

---

## 📖 1. Giriş: Bu Proje Nedir ve Neyi Amaçlar?

İnsan vücudundaki tüm hücreler (sağlıklı veya kanserli) hemen hemen aynı DNA dizilimine sahiptir. Ancak hücrelerin nasıl çalıştığını ve nasıl davrandığını belirleyen şey, **gen ifadesi (gen ekspresyonu)** dediğimiz süreçtir. Gen ifadesi, bir genin içindeki talimatların okunarak hücrede iş yapan proteinlere ve RNA moleküllerine dönüştürülme miktarıdır. Bir genin çok okunmasına **"yüksek ifade" (overexpression)**, az okunmasına ise **"düşük ifade"** denir.

Kanser hücreleri kontrolsüzce bölünür ve normal hücrelerin sahip olduğu fren mekanizmalarını kaybeder. Bu kontrolsüz davranış, gen ifadesi seviyelerinde belirgin dalgalanmalara yol açar.

**Bu projenin temel amacı:**
Gerçek bir klinik deneyden elde edilen gen ifadesi ölçümlerini kullanarak:
1. Normal meme dokusu ile meme kanseri dokusu arasındaki biyolojik farklılıkları ortaya çıkarmak,
2. Bu genlerin dokuyu ayırt etmede ne kadar güvenilir olduğunu temel istatistik yöntemleriyle test etmek,
3. Bir makine öğrenimi (Yapay Zeka) modeli kurarak bilinmeyen bir doku örneğinin gen seviyelerine bakıp **"Kanserli mi yoksa Sağlıklı mı?"** olduğunu yüksek doğrulukla tahmin edebilmektir.

---

## 🗄️ 2. Veri Seti Hakkında (GSE109169)

Bu çalışmada hayali/simüle edilmiş veriler **kullanılmamıştır**. Analizler, tüm dünyadaki bilim insanlarının araştırmalarını paylaştığı **NCBI GEO (Gene Expression Omnibus)** veritabanındaki **GSE109169** kodlu gerçek deneysel veri seti ile yapılmıştır.

* **Çalışmanın Başlığı:** *Expression data from breast cancer tissues and adjacent normal tissues*
* **Örnek Sayısı:** 50 adet primer doku örneği.
* **Eşleşmiş Örnek Tasarımı (Paired Samples):** Bu veri setinde **25 farklı hasta** yer almaktadır. Her bir hastadan **aynı anda 2 örnek** alınmıştır:
  - 1 adet tümör dokusu
  - 1 adet tümörün hemen bitişiğindeki sağlıklı (normal) meme dokusu
* **Ölçüm Teknolojisi:** Affymetrix Human Exon 1.0 ST Microarray (mikrodizi çipleriyle mRNA seviyeleri log2 ölçeğinde ölçülmüştür).

> **💡 Eşleşmiş (Paired) Veri Neden Çok Değerlidir?**
> İki farklı insanın genleri doğuştan birbirinden farklı olabilir (biri daha çok kahve içer, yaşları farklıdır veya genetik arka planları değişiktir). Ancak **aynı hastanın** sağlıklı dokusu ile tümör dokusunu kıyasladığımızda, aradaki fark tamamen kanserleşme sürecinden kaynaklanır. Bu da gürültüyü azaltıp gerçek sinyali yakalamamızı sağlar.

---

## 🎯 3. İncelenen 5 Temel Gen ve Biyolojik Rolleri

Meme kanserinde kritik rol oynadığı bilinen şu 5 gene odaklandık:

| Gen Sembolü | Tam Adı | Biyolojideki ve Kanserdeki Görevi |
| :--- | :--- | :--- |
| **MKI67** | Marker of Proliferation Ki-67 | **Hücrenin Hız Göstergesi:** Sadece bölünen hücrelerde üretilir. Kanser hücreleri durmaksızın bölündüğü için tümör dokusunda patlama yapması beklenir. |
| **ERBB2** | Erb-B2 Receptor Tyrosine Kinase 2 (HER2) | **Büyüme Anteni:** Hücre yüzeyinde büyüme sinyallerini alır. Bazı agresif meme kanseri türlerinde (HER2+) aşırı çoğalır ve hücreye sürekli "büyü" sinyali verir. |
| **BRCA1** | BRCA1 DNA Repair Associated | **DNA Tamircisi:** Hücredeki DNA hasarlarını onarır. Kanser hücrelerinde aşırı DNA hasarı ve replikasyon stresi olduğu için hücre tamir için bu geni daha fazla devreye sokmaya çalışabilir. |
| **ESR1** | Estrogen Receptor 1 | **Östrojen Algılayıcısı:** Meme dokusunda hormon sinyallerini yönetir. Hormon tedavisine (ör. Tamoxifen) yanıt verip vermeyeceğini gösteren temel belirteçtir. |
| **TP53** | Tumor Protein P53 | **Genomun Koruyucusu:** Hücre hasar gördüğünde hücreyi intihara (apoptoza) sürükleyen baş tümör baskılayıcıdır. Kanserde mutasyona uğrayıp normal işlevini kaybedebilir. |

---

## 🔬 4. İstatistiksel Bulgularımız ve Sonuçlar

Yapılan istatistiksel testlerde (Student's t-test, Mann-Whitney U ve eşleşmiş Paired t-test), 5 genin tamamının tümör dokusunda normal dokuya kıyasla anlamlı derecede farklı ifade edildiği görülmüştür:

| Gen | Normal Doku Ortalaması | Tümör Dokusu Ortalaması | Kat Değişimi ($\log_2\text{FC}$) | Yönü | İstatistiksel Güven ($p$-değeri) | Biyolojik Yorum |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **MKI67** | **5.658** | **7.863** | **+2.205** | $\uparrow$ Tümörde Yüksek | $p < 0.0001$ (Çok Güçlü) | Beklendiği gibi tümör dokusunda katbekat artmıştır. |
| **ERBB2** | **9.108** | **10.047** | **+0.939** | $\uparrow$ Tümörde Yüksek | $p = 0.0002$ (Çok Güçlü) | Tümör hücrelerinde büyüme reseptörü artışı mevcuttur. |
| **BRCA1** | **5.324** | **6.077** | **+0.753** | $\uparrow$ Tümörde Yüksek | $p < 0.0001$ (Çok Güçlü) | Hücre bölünmesi ve DNA stresine bağlı olarak yükselmiştir. |
| **ESR1** | **8.790** | **9.442** | **+0.652** | $\uparrow$ Tümörde Yüksek | $p = 0.0165$ (Anlamlı) | Östrojen reseptör ifadesi korunmuş/artmıştır. |
| **TP53** | **8.703** | **9.073** | **+0.370** | $\uparrow$ Tümörde Yüksek | $p = 0.0064$ (Anlamlı) | Tümörde ifade artışı saptanmıştır. |

> 📌 **$\log_2\text{FC}$ (Fold Change) Nedir?**
> Değer logaritmik ölçekte olduğu için, **+1.0'lık bir fark ifadenin 2 katına çıktığını**, **+2.0'lık bir fark ise ifadenin 4 katına çıktığını** gösterir. MKI67 genindeki $+2.205$'lik fark, tümör hücrelerinin normal hücrelere göre 4 kattan fazla bölündüğünü net biçimde doğrulamaktadır.

---

## 🤖 5. Yapay Zeka ve Makine Öğrenimi Modeli

Sadece istatistik yapmakla kalmayıp, bu 5 genin ifadesine bakarak yeni bir dokunun **Kanser mi yoksa Sağlıklı mı** olduğunu tahmin eden bir model geliştirdik.

### 5.1. Neden Lojistik Regresyon (Logistic Regression) Seçildi?
- **Siyah Kutu Değildir (Yorumlanabilirlik):** Derin öğrenme ağlarının aksine, Lojistik Regresyon her bir gene matematiksel bir katsayı ($\beta$) verir. Böylece hangi genin karara ne kadar etki ettiğini adım adım görebiliriz.
- **Tıbbi Karar Verme:** Tıpta bir modelin "kanser" demesi yetmez; doktorlar modelin hangi biyolojik sebepten dolayı bu kararı verdiğini bilmek ister.

### 5.2. Hayati Bir Detay: GroupKFold Çapraz Doğrulama
Bir makine öğrenimi modelinde en büyük hata **Veri Sızıntısı (Data Leakage)** yapmaktır:
- Eğer bir hastanın (örneğin Hasta 2102) normal dokusunu yapay zekaya öğretip, kanser dokusunu "hadi bil bakalım" diye test ederseniz; yapay zeka kanseri değil, o hastanın kendi biyolojik kimliğini ezberler.
- Bunu önlemek için **GroupKFold** yöntemi kullanılmıştır. **Aynı hastaya ait hem normal hem tümör örneği her zaman aynı grupta tutulmuş**, model daha önce hiç görmediği hastalar üzerinde sınanmıştır.

### 5.3. Model Performans Karnesi

* **Genel Doğruluk (Accuracy): %88.0** (50 örneğin 44'ü kusursuz doğru tahmin edildi)
* **Duyarlılık / Yakalama Oranı (Recall): %84.0** (Tümörlerin %84'ü başarıyla yakalandı)
* **Kesinlik (Precision): %91.3** (Model "Bu doku tümördür" dediğinde %91.3 ihtimalle haklı çıktı)
* **AUC-ROC Skoru: %96.2** (0.50 rastgele tahmin iken, 0.962 mükemmele yakın bir ayrım yeteneğidir)

### 5.4. Özellik Önemi (Feature Importance - Katsayılar $\beta$)

Modelin öğrendiği matematiksel formül şudur:
$$\text{Kanser Riski} = \text{Sigmoid}(1.864 \cdot \text{MKI67} + 1.111 \cdot \text{ERBB2} + 1.040 \cdot \text{BRCA1} + 0.566 \cdot \text{ESR1} + 0.316 \cdot \text{TP53})$$

* **MKI67 ($\beta = +1.864$):** Model için açık ara en önemli belirteçtir. Bir hücrede MKI67 yüksekse, model o dokunun kanser olma ihtimalini çok yüksek görür.
* **ERBB2 ($\beta = +1.111$):** İkinci en belirleyici kanser sinyalidir.
* Tüm 5 genin katsayısı pozitiftir; yani bu genlerin seviyesi arttıkça tümör olasılığı artmaktadır.

---

## 📊 6. Üretilen Grafikler Ne Anlatıyor?

Projenin ürettiği görseller `figures/` klasöründedir:

1. **`01_cubuk_grafik_normal_vs_tumor.png`**: İki doku tipinin gen ortalamalarını yan yana koyar. Üzerindeki `***` işaretleri farkın tesadüf olmadığını belgeler.
2. **`02_isi_haritasi.png` (Heatmap)**: 50 örneği ve 5 geni renk skalasında gösterir. Tümörlerin ve normallerin nasıl kendi içinde iki ayrı küme oluşturduğu açıkça görülür.
3. **`03_kutu_grafikleri.png` (Boxplot)**: Her gen için medyan ve çeyreklik dağılımları gösterir; aşırı uç değerleri (aykırıları) incelememizi sağlar.
4. **`04_korelasyon_haritasi.png`**: Genlerin birbiriyle ilişkisini gösterir (örneğin hızlı bölünen hücrelerde MKI67 ile BRCA1'in paralel artması).
5. **`05_eslesmis_ornekler.png`**: 25 hastanın her biri için Normal'den Tümör'e geçiş çizgisini çizer. Hemen her hastada çizgilerin yukarı yönlü tırmandığı çıplak gözle görülür.
6. **`06_karmasiklik_matrisi.png` (Confusion Matrix)**: Modelin kaç tane doğru pozitif, doğru negatif, yanlış alarm verdiğini gösteren tablodur.
7. **`07_roc_egrisi.png`**: Modelin farklı hassasiyet eşiklerindeki gücünü gösterir. Eğri sol üst köşeye ne kadar yakınsa model o kadar başarılıdır.
8. **`08_ozellik_onemi.png`**: Hangi genin sınıflandırma kararına ne kadar ağırlık verdiğini gösteren renkli çubuk grafiktir.

---

## 💻 7. Projeyi Bilgisayarınızda Çalıştırma Rehberi

### Adım 1: Bağımlılıkları Yükleyin
Terminali açın ve proje klasörüne gidip gerekli kütüphaneleri yükleyin:
```bash
cd assignments/Aleyna_Parmaksız/cancer_gene_expression_analyzer
pip install -r requirements.txt
```

### Adım 2: Sırayla Kodları Çalıştırın
```bash
# 1. NCBI'dan verileri çeker ve temiz CSV tablolarına çevirir:
python3 01_veri_indirme.py

# 2. İstatistikleri hesaplar ve 5 farklı karşılaştırma grafiği üretir:
python3 02_analiz.py

# 3. Yapay zeka modelini eğitir, çapraz doğrulamayı yapar ve performans grafiklerini çizer:
python3 03_makine_ogrenimi.py
```

Tüm sonuçlar otomatik olarak `results/` klasörüne CSV, grafikler ise `figures/` klasörüne PNG formatında kaydedilecektir.

---

## ⚠️ 8. Önemli Bilgilendirme ve Uyarılar
- **Eğitim Amaçlıdır:** Bu çalışma biyoinformatik ve makine öğrenimi eğitim metodolojilerini göstermek amacıyla tasarlanmıştır; tek başına klinik tanı veya tedavi kararı vermek için kullanılamaz.
- **Örneklem Boyutu:** 50 örnek biyolojik bir keşif için anlamlı olmakla birlikte, klinik genelleme için binlerce hastadan oluşan geniş kohortlar gereklidir.
- **Etik İlke:** Tüm veriler anonimleştirilmiş ve halka açık NCBI GEO arşivinden temin edilmiştir.
