# Protokol (sonuçlar görülmeden önce sabitlendi)

Bu dosya, modeller çalıştırılmadan önce yazılmıştır. Çalıştırmadan sonra bu ayarlar değiştirilmedi.
Sonradan eklenen her analiz README'de "keşifsel" diye etiketlenir.

## Veri
- `Leukemia_GSE28497.csv` (CuMiDa): 281 hasta x 22.283 prob, 7 ALL alt tipi, eksik değer yok.
- `samples` sütunu özellik olarak kullanılmaz; `type` hedef değişkendir.

## Değerlendirme tasarımı
- Katmanlı (stratified) 10-katlı çapraz doğrulama, 3 tekrar (farklı seed: 42, 43, 44). Tüm modeller aynı kat bölünmelerini kullanır.
- Gen seçimi (ANOVA F-testi, k=100) her katın yalnızca eğitim kısmında yapılır (sklearn Pipeline). Standardizasyon (SVM, LR) de aynı şekilde kat içinde.
- Modeller ve sabit ayarlar:
  - SVM: linear kernel, C=1, class_weight=balanced
  - Logistic Regression: L2, C=1, class_weight=balanced
  - Random Forest: 500 ağaç, class_weight=balanced_subsample
- Hiperparametre taraması yapılmaz (tek ayar seti), bu yüzden CV skoru iyimserlik taşımaz.

## Metrikler
- Birincil: makro F1. İkincil: doğruluk (CA), makro AUC (OvR), sınıf bazında recall.
- Belirsizlik: 3 tekrar arası min-maks ve örnekler üzerinde bootstrap (2000) %95 güven aralığı.

## Karar kuralı
- İki model, eşleşmiş bootstrap makro-F1 farkının %95 aralığı 0'ı içeriyorsa ayırt edilemez sayılır; bu durumda daha yalın model (SVM linear > LR > RF) seçilir.
- Aralık 0'ı içermiyorsa yüksek olan seçilir.

## Beklentiler (sonuçtan önce)
- T-ALL en yüksek recall'a sahip olmalı.
- `B-CELL_ALL` (etiketsiz B-ALL) en düşük recall'lardan biri olabilir.
- Hatalar çoğunlukla `B-CELL_ALL` ve HYPERDIP/HYPO çevresinde toplanır.
- Etiketler karıştırılırsa (permütasyon kontrolü) makro F1 şans düzeyine (~0.14) yakın olmalıdır; değilse sızıntı vardır.

## Keşifsel (planlanmış ek analizler)
- Gen sayısı duyarlılığı: k = 10, 50, 100, 500.
- "Sızıntılı" karşılaştırma: gen seçimi tüm veride yapılıp CV, yalnızca sızıntının etkisini göstermek için.
- Alt tip başına bire-karşı-diğerleri tek-prob AUC sıralaması (tüm veri, yalnızca biyolojik yorum için) ve CV katları arası seçilme sıklığı.

## Sonradan eklenen keşifsel analizler (sonuçlar görüldükten sonra tasarlandı; birincil sonuç değildir)
- Prob -> gen sembolü eşlemesi (GPL96 anotasyonu) ve elle derlenen rol tablosu (`gene_roles_curated.csv`).
- Kromozom zenginleşmesi: gen sembolleri görüldükten sonra, HYPERDIP'te X, HYPO'da 9. kromozom genlerinin öne çıktığı fark edilince tasarlandı. Bonferroni tüm alt tip x yön x kromozom testleri üzerinden.
- MLL pozitif kontrolleri (MEIS1, HOXA9, FLT3, PROM1, CSPG4): sınıflandırma sonuçlarından bağımsız, literatürde bilinen genlerin sıralaması.
- Bu analizler model performans metriklerini değiştirmez; performans sonuçları protokoldeki sabit ayarlardan gelir.
