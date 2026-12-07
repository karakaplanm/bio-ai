# 🧬 MikroRNA (miRNA) Ekspresyon Profilleri ile Meme ve Over Kanserinin Sınıflandırılması

**Öğrenci:** Aylasaranaoura  
**Ders:** Biyolojide Yapay Zeka (Bio-AI)  
**Ödev Türü:** Vize Projesi  
**Alan:** Kanser Genomikleri, MikroRNA ve Biyoinformatik  
**Programlama Dili & Ortam:** Python 3 (Google Colab / VS Code)  
**Ana Dosyalar:** `mirna_expression_classifier.py` | `mirna_expression_classifier.ipynb` | `requirements.txt`

---
## 📌 1. Biyolojik Arka Plan & Problem Tanımı

MikroRNA'lar yaklaşık 22 nükleotit uzunluğunda, gen ekspresyonunun transkripsiyon sonrası düzenlenmesinde rol oynayan küçük kodlamayan RNA molekülleridir. Kanserde bazı miRNA'ların ekspresyonu değişebilir. miR-21 ve miR-155 gibi moleküller kanser biyolojisinde, miR-200 ailesi ise epitelyal-mezenkimal geçiş süreçlerinde araştırılmaktadır. Bu moleküller tek başına belirli bir kanserin kesin göstergesi değildir.

Bu projenin amacı, sentetik ekspresyon profillerinden sağlıklı kontrol, meme kanseri ve over kanseri etiketlerini sınıflandıran bir makine öğrenmesi iş akışı oluşturmaktır.

```text
[ Sentetik miRNA ekspresyon profilleri ]
                  |
[ 16 ham özellik + 6 türetilmiş özellik ]
                  |
[ Ölçekleme + 4 sınıflandırma algoritması ]
                  |
[ Sağlıklı | Meme kanseri | Over kanseri ]
```

### 1.1. Veri seti simülasyonu

900 örnek, her sınıfta 300 örnek olacak şekilde üretilir. 16 miRNA için sentetik log2 göreli ekspresyon değerlerine sınıfa bağlı kaymalar, bireysel gürültü ve örnek düzeyinde ortak değişkenlik eklenir. Kaymalar eğitim amaçlı varsayımlardır; gerçek hasta ölçümlerinden elde edilmemiştir.

---
## 🧬 2. Biyoinformatik & Öznitelik Mühendisliği

16 ham miRNA ölçümüne altı özellik eklenerek toplam 22 öznitelik oluşturulur:

1. Ortalama ekspresyon (`mean_expression`).
2. Ekspresyon standart sapması (`expression_std`).
3. Shannon entropisi (`expression_entropy`): H = −Σ pᵢ ln(pᵢ); pᵢ değerleri softmax ile normalize edilir.
4. Meme imza skoru: miR-21, miR-155 ve miR-10b ortalaması.
5. Over imza skoru: miR-200a/b/c, miR-141 ve miR-429 ortalaması.
6. İki imza skoru arasındaki fark.

İmza skorları simülasyona özgüdür, doğrulanmış klinik biyobelirteç panelleri değildir.

---
## ⚙️ 3. Yapay Zeka Mimarisi ve Doğrulama Stratejisi

- Extra Trees: rastgeleleştirilmiş karar ağaçları.
- Random Forest: çok sayıda karar ağacının birleştirilmesi.
- Gradient Boosting: ardışık hata azaltımı.
- Logistic Regression: doğrusal referans model.

720 eğitim ve 180 test örneği tabakalı olarak ayrılır. Eğitim verisinde 5 katlı tabakalı çapraz doğrulama uygulanır. StandardScaler her katın yalnızca eğitim bölümünde öğrenilir. En iyi model eğitim çapraz doğrulamasındaki Macro F1 ile seçilir; test verisi model seçiminde kullanılmaz. Rastgelelik tohumu 42'dir.

---
## 📊 4. Deneysel Bulgular ve Performans Metrikleri

Python dosyasının çalıştırılmasıyla elde edilen sonuçlar:

| Model | CV Macro F1 (± std) | Accuracy | Macro Precision | Macro Recall | Macro F1 | Macro ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8759 ± 0.0181 | 0.8889 | 0.8896 | 0.8889 | 0.8891 | 0.9862 |
| Gradient Boosting | 0.8371 ± 0.0213 | 0.8778 | 0.8785 | 0.8778 | 0.8773 | 0.9760 |
| Random Forest | 0.8314 ± 0.0306 | 0.8444 | 0.8510 | 0.8444 | 0.8426 | 0.9650 |
| Extra Trees | 0.8203 ± 0.0377 | 0.8722 | 0.8754 | 0.8722 | 0.8719 | 0.9705 |

Logistic Regression çapraz doğrulamada en yüksek Macro F1 değerini elde etmiştir. Sonuçlar yalnızca sentetik veri üzerindeki performansı gösterir; gerçek klinik duyarlılık veya erken tanı başarısı olarak yorumlanamaz. Paket sürümlerine göre küçük farklar oluşabilir.

---
## 📈 5. Görselleştirme Çıktıları

`mirna_expression_report.png` çalıştırma sırasında oluşturulur:

1. Karışıklık matrisi.
2. Sınıf bazında One-vs-Rest ROC eğrileri.
3. Permütasyon önemine göre ilk 12 öznitelik.
4. Sınıfların ortalama miRNA ekspresyon profilleri.

Üç yeni sentetik vaka için model sınıf olasılıkları da yazdırılır. Bunlar klinik risk tahmini değildir.

---
## 🚀 6. Kurulum ve Çalıştırma

### Google Colab
`mirna_expression_classifier.ipynb` dosyasını Colab'a yükleyin ve Çalışma Zamanı → Tümünü Çalıştır seçeneğini kullanın. Eksik paket varsa notebook'taki kurulum açıklamasını izleyin.

### Yerel ortam (Terminal / VS Code)
Dört dosyayı aynı klasöre yerleştirin ve terminali bu klasörde açın.

```bash
pip install -r requirements.txt
python mirna_expression_classifier.py
```

---
## 📚 7. Kaynakça

1. Bartel, D. P. (2004). MicroRNAs: genomics, biogenesis, mechanism, and function. *Cell*, 116(2), 281–297.
2. Calin, G. A. & Croce, C. M. (2006). MicroRNA signatures in human cancers. *Nature Reviews Cancer*, 6, 857–866.
3. Gregory, P. A., et al. (2008). The miR-200 family and miR-205 regulate epithelial to mesenchymal transition by targeting ZEB1 and SIP1. *Nature Cell Biology*, 10, 593–601.

Bu kaynaklar biyolojik arka plan içindir; sentetik dağılımların veya performans değerlerinin kaynağı değildir.
