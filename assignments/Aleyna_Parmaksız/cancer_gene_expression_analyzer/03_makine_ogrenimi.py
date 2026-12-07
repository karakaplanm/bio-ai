#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
Adım 3: Makine Öğrenimi - Lojistik Regresyon ile Doku Sınıflandırma
=============================================================================

Bu betik, gen ifadesi verilerini kullanarak Normal ve Tümör dokularını
ayırt eden bir Lojistik Regresyon sınıflandırma modeli oluşturur.

İçerik:
1. Veri hazırlama (özellik matrisi ve etiketler)
2. Lojistik Regresyon modeli eğitimi
3. Grup bazlı çapraz doğrulama (GroupKFold) - eşleşmiş örnekler korunur
4. Karmaşıklık matrisi (Confusion Matrix) oluşturma
5. Performans metrikleri hesaplama
6. Özellik önem analizi

⚠️ ÖNEMLİ: Çapraz doğrulamada GroupKFold kullanılır.
   Bu sayede aynı hastadan gelen Normal ve Tümör örnekleri
   her zaman aynı katmanda (fold) kalır. Bu, veri sızıntısını
   (data leakage) önler ve modelin gerçek performansını daha
   doğru yansıtır.

Neden Lojistik Regresyon?
- Yorumlanabilir: Her genin sınıflandırmaya katkısı (katsayılar) incelenebilir
- Başlangıç seviyesine uygun: Basit ama güçlü bir algoritma
- İkili sınıflandırma için ideal: Normal vs Tümör
- Küçük veri setlerinde bile iyi çalışır
=============================================================================
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings

warnings.filterwarnings('ignore')

# Scikit-learn kütüphaneleri
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold, cross_val_predict, StratifiedKFold
from sklearn.metrics import (
    confusion_matrix, classification_report,
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve
)

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 150
plt.rcParams['savefig.bbox'] = 'tight'

# =====================================================================
# AYARLAR
# =====================================================================
PROJE_DIZINI = os.path.dirname(os.path.abspath(__file__))
VERI_DIZINI = os.path.join(PROJE_DIZINI, "data")
SONUC_DIZINI = os.path.join(PROJE_DIZINI, "results")
SEKIL_DIZINI = os.path.join(PROJE_DIZINI, "figures")

HEDEF_GENLER = ["TP53", "BRCA1", "ERBB2", "MKI67", "ESR1"]
RENKLER = {"Normal": "#2ecc71", "Tumor": "#e74c3c"}


def veri_hazirla():
    """
    Makine öğrenimi için veriyi hazırlar.
    
    Adımlar:
    1. Gen ifadesi ve metadata dosyalarını yükler
    2. Özellik matrisini (X) oluşturur: Her satır bir örnek, her sütun bir gen
    3. Hedef değişkeni (y) oluşturur: 0 = Normal, 1 = Tümör
    4. Grup bilgisini (groups) oluşturur: Eşleşmiş hasta ID'leri
    
    Returns:
        tuple: (X, y, groups, feature_names, sample_ids)
    """
    print("\n📂 Veri hazırlanıyor...\n")
    
    # Dosyaları yükle
    exp_dosya = os.path.join(VERI_DIZINI, "gene_expression.csv")
    meta_dosya = os.path.join(VERI_DIZINI, "sample_metadata.csv")
    
    for dosya in [exp_dosya, meta_dosya]:
        if not os.path.exists(dosya):
            print(f"  ❌ Dosya bulunamadı: {dosya}")
            print("  → Önce 01_veri_indirme.py betiğini çalıştırın!")
            sys.exit(1)
    
    expression_df = pd.read_csv(exp_dosya, index_col=0)
    metadata_df = pd.read_csv(meta_dosya)
    
    # Hedef genleri filtrele
    mevcut_genler = [g for g in HEDEF_GENLER if g in expression_df.index]
    if not mevcut_genler:
        print("  ❌ Hiçbir hedef gen bulunamadı!")
        sys.exit(1)
    
    expression_df = expression_df.loc[mevcut_genler]
    
    # Ortak örnekleri bul (hem expression hem metadata'da olan)
    ortak_ornekler = [s for s in metadata_df["sample_id"] 
                      if s in expression_df.columns]
    
    # tissue_type'ı bilinen örnekleri filtrele
    metadata_df = metadata_df[
        (metadata_df["sample_id"].isin(ortak_ornekler)) &
        (metadata_df["tissue_type"].isin(["Normal", "Tumor"]))
    ]
    
    ortak_ornekler = metadata_df["sample_id"].tolist()
    
    # Özellik matrisi oluştur (X)
    # Transpoz: satırlar=örnekler, sütunlar=genler
    X = expression_df[ortak_ornekler].T.astype(float).values
    
    # Hedef değişken (y)
    # 0 = Normal, 1 = Tümör
    y = (metadata_df.set_index("sample_id")
         .loc[ortak_ornekler, "tissue_type"]
         .map({"Normal": 0, "Tumor": 1})
         .values)
    
    # Grup bilgisi (eşleşmiş örnekler için)
    if "patient_id" in metadata_df.columns:
        groups = (metadata_df.set_index("sample_id")
                  .loc[ortak_ornekler, "patient_id"]
                  .values)
    else:
        # Eşleştirme bilgisi yoksa her örneği ayrı grup say
        groups = np.arange(len(ortak_ornekler))
    
    print(f"  ✓ Özellik matrisi (X): {X.shape} (örnekler x genler)")
    print(f"  ✓ Hedef değişken (y): {len(y)} örnek")
    print(f"    - Normal (0): {sum(y == 0)}")
    print(f"    - Tümör  (1): {sum(y == 1)}")
    print(f"  ✓ Grup sayısı: {len(np.unique(groups))}")
    print(f"  ✓ Özellikler: {mevcut_genler}")
    
    return X, y, groups, mevcut_genler, ortak_ornekler


def capraz_dogrulama_yap(X, y, groups, feature_names):
    """
    Lojistik Regresyon modeli ile çapraz doğrulama yapar.
    
    GroupKFold Çapraz Doğrulama:
    ─────────────────────────────
    Neden GroupKFold?
    - GSE109169 veri setinde her hastadan 2 örnek var (Normal + Tümör)
    - Eğer aynı hastanın Normal örneği eğitimde, Tümör örneği testte olursa,
      model hastaya özgü paternleri "ezberlemiş" olur → veri sızıntısı
    - GroupKFold, aynı hastanın tüm örneklerini aynı katmanda tutar
    
    Lojistik Regresyon:
    ────────────────────
    - Girdi: Gen ifadesi değerleri (5 gen)
    - Çıktı: Normal (0) veya Tümör (1) olasılığı
    - Her gen için bir katsayı (β) öğrenir
    - Olasılık = sigmoid(β₀ + β₁·TP53 + β₂·BRCA1 + ... + β₅·ESR1)
    
    Args:
        X: Özellik matrisi
        y: Hedef değişken
        groups: Grup etiketleri (hasta ID'leri)
        feature_names: Gen isimleri
    
    Returns:
        dict: Model, tahminler ve metrikler
    """
    print("\n" + "=" * 60)
    print("  🤖 MAKİNE ÖĞRENİMİ - LOJİSTİK REGRESYON")
    print("=" * 60)
    
    # -------------------------------------------------------------------
    # Özellik ölçeklendirme (Standardizasyon)
    # -------------------------------------------------------------------
    # Her genin değerlerini ortalama=0, std=1 olacak şekilde ölçeklendir.
    # Bu, farklı ölçeklerdeki genlerin modele eşit katkı yapmasını sağlar.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    print(f"\n  📏 Özellikler standardize edildi (ortalama=0, std=1)")
    
    # -------------------------------------------------------------------
    # Çapraz doğrulama stratejisi seçimi
    # -------------------------------------------------------------------
    # Benzersiz grupları (hastaları) say
    benzersiz_gruplar = np.unique(groups)
    n_gruplar = len(benzersiz_gruplar)
    
    # Fold sayısını belirle (en fazla grup sayısı kadar)
    n_folds = min(5, n_gruplar)
    
    # Eşleşmiş örnekler var mı kontrol et
    eslesme_var = n_gruplar < len(y)
    
    if eslesme_var and n_gruplar >= 3:
        # GroupKFold: Eşleşmiş örnekleri aynı katmanda tut
        print(f"\n  📋 Çapraz Doğrulama: GroupKFold (k={n_folds})")
        print(f"     → Aynı hastadan gelen örnekler aynı katmanda kalır")
        print(f"     → {n_gruplar} hasta, {n_folds} katman")
        cv = GroupKFold(n_splits=n_folds)
        cv_groups = groups
    else:
        # Eşleştirme bilgisi yoksa StratifiedKFold kullan
        print(f"\n  📋 Çapraz Doğrulama: StratifiedKFold (k={n_folds})")
        print(f"     → Sınıf oranları korunur")
        cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        cv_groups = None
    
    # -------------------------------------------------------------------
    # Lojistik Regresyon modeli
    # -------------------------------------------------------------------
    model = LogisticRegression(
        penalty='l2',           # L2 regularizasyon (aşırı öğrenmeyi önler)
        C=1.0,                  # Regularizasyon gücü (daha küçük = daha güçlü)
        max_iter=1000,          # Maksimum iterasyon sayısı
        solver='lbfgs',         # Optimizasyon algoritması
        random_state=42         # Tekrarlanabilirlik için sabit tohum
    )
    
    print(f"\n  🔧 Model: Lojistik Regresyon")
    print(f"     - Regularizasyon: L2 (Ridge), C=1.0")
    print(f"     - Solver: L-BFGS")
    
    # -------------------------------------------------------------------
    # Çapraz doğrulama ile tahmin
    # -------------------------------------------------------------------
    print(f"\n  🔄 {n_folds} katmanlı çapraz doğrulama yapılıyor...\n")
    
    # Her katman için detaylı sonuçlar
    fold_sonuclari = []
    
    if cv_groups is not None:
        splits = list(cv.split(X_scaled, y, cv_groups))
    else:
        splits = list(cv.split(X_scaled, y))
    
    y_pred_all = np.zeros(len(y))
    y_proba_all = np.zeros(len(y))
    
    for fold_no, (train_idx, test_idx) in enumerate(splits, 1):
        X_train, X_test = X_scaled[train_idx], X_scaled[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # Modeli eğit
        model.fit(X_train, y_train)
        
        # Tahmin yap
        y_pred_fold = model.predict(X_test)
        y_proba_fold = model.predict_proba(X_test)[:, 1]
        
        y_pred_all[test_idx] = y_pred_fold
        y_proba_all[test_idx] = y_proba_fold
        
        # Katman performansı
        fold_acc = accuracy_score(y_test, y_pred_fold)
        fold_sonuclari.append(fold_acc)
        
        # Katmandaki hastaları göster
        if cv_groups is not None:
            fold_hastalar = np.unique(groups[test_idx])
            print(f"  Katman {fold_no}: Doğruluk = {fold_acc:.3f} | "
                  f"Test: {len(test_idx)} örnek ({len(fold_hastalar)} hasta)")
        else:
            print(f"  Katman {fold_no}: Doğruluk = {fold_acc:.3f} | "
                  f"Test: {len(test_idx)} örnek")
    
    print(f"\n  📊 Ortalama Doğruluk: {np.mean(fold_sonuclari):.3f} "
          f"(± {np.std(fold_sonuclari):.3f})")
    
    # -------------------------------------------------------------------
    # Son model: Tüm veri ile eğit (katsayıları raporlamak için)
    # -------------------------------------------------------------------
    model.fit(X_scaled, y)
    
    return {
        "model": model,
        "scaler": scaler,
        "y_true": y,
        "y_pred": y_pred_all.astype(int),
        "y_proba": y_proba_all,
        "fold_sonuclari": fold_sonuclari,
        "feature_names": feature_names,
        "n_folds": n_folds,
        "cv_tipi": "GroupKFold" if eslesme_var and n_gruplar >= 3 else "StratifiedKFold"
    }


def performans_metrikleri_hesapla(sonuclar):
    """
    Sınıflandırma performans metriklerini hesaplar ve raporlar.
    
    Hesaplanan metrikler:
    
    - Doğruluk (Accuracy): Tüm tahminlerin yüzde kaçı doğru?
      → (TP + TN) / (TP + TN + FP + FN)
    
    - Kesinlik (Precision): "Tümör" dediğimizde yüzde kaç gerçekten tümör?
      → TP / (TP + FP) — Yanlış alarm oranını ölçer
    
    - Duyarlılık (Recall/Sensitivity): Gerçek tümörlerin yüzde kaçını yakaladık?
      → TP / (TP + FN) — Kaçırma oranını ölçer
    
    - F1 Skoru: Kesinlik ve Duyarlılığın harmonik ortalaması
      → 2 × (Precision × Recall) / (Precision + Recall)
    
    - AUC-ROC: Modelin sınıfları ayırma yeteneğinin genel ölçüsü
      → 0.5 = rastgele, 1.0 = mükemmel
    
    Not: Tıbbi bağlamda Duyarlılık (Recall) özellikle önemlidir çünkü
    kanser teşhisinde hastaları kaçırmak (False Negative) ciddi sonuçlar doğurabilir.
    """
    print("\n" + "=" * 60)
    print("  📋 PERFORMANS METRİKLERİ")
    print("=" * 60)
    
    y_true = sonuclar["y_true"]
    y_pred = sonuclar["y_pred"]
    y_proba = sonuclar["y_proba"]
    
    # Temel metrikler
    dogruluk = accuracy_score(y_true, y_pred)
    kesinlik = precision_score(y_true, y_pred, zero_division=0)
    duyarlilik = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    # AUC-ROC (eğer olasılık tahminleri varsa)
    try:
        auc = roc_auc_score(y_true, y_proba)
    except ValueError:
        auc = None
    
    print(f"""
  ┌─────────────────────────────────────────────┐
  │  Çapraz Doğrulama: {sonuclar['cv_tipi']} (k={sonuclar['n_folds']}){"":>5}│
  ├─────────────────────────────────────────────┤
  │  Doğruluk (Accuracy)   : {dogruluk:>7.3f}  ({dogruluk*100:.1f}%)    │
  │  Kesinlik (Precision)  : {kesinlik:>7.3f}  ({kesinlik*100:.1f}%)    │
  │  Duyarlılık (Recall)   : {duyarlilik:>7.3f}  ({duyarlilik*100:.1f}%)    │
  │  F1 Skoru              : {f1:>7.3f}  ({f1*100:.1f}%)    │""")
    
    if auc is not None:
        print(f"  │  AUC-ROC               : {auc:>7.3f}  ({auc*100:.1f}%)    │")
    
    print(f"""  ├─────────────────────────────────────────────┤
  │  Katman Doğrulukları: {', '.join(f'{s:.2f}' for s in sonuclar['fold_sonuclari']):<22}│
  │  Ortalama ± Std     : {np.mean(sonuclar['fold_sonuclari']):.3f} ± {np.std(sonuclar['fold_sonuclari']):.3f}{"":>14}│
  └─────────────────────────────────────────────┘
""")
    
    # Detaylı sınıflandırma raporu
    print("  📄 Detaylı Sınıflandırma Raporu:")
    print("  " + "-" * 55)
    rapor = classification_report(y_true, y_pred, 
                                   target_names=["Normal", "Tümör"],
                                   digits=3)
    for satir in rapor.split("\n"):
        print(f"  {satir}")
    
    # Sonuçları kaydet
    metrik_df = pd.DataFrame({
        "Metrik": ["Doğruluk", "Kesinlik", "Duyarlılık", "F1 Skoru", "AUC-ROC",
                    "CV Tipi", "Katman Sayısı"],
        "Değer": [f"{dogruluk:.4f}", f"{kesinlik:.4f}", f"{duyarlilik:.4f}", 
                  f"{f1:.4f}", f"{auc:.4f}" if auc else "N/A",
                  sonuclar['cv_tipi'], str(sonuclar['n_folds'])]
    })
    
    metrik_dosya = os.path.join(SONUC_DIZINI, "ml_performans_metrikleri.csv")
    metrik_df.to_csv(metrik_dosya, index=False)
    print(f"\n  💾 Metrikler kaydedildi: {metrik_dosya}")
    
    return {"dogruluk": dogruluk, "kesinlik": kesinlik, 
            "duyarlilik": duyarlilik, "f1": f1, "auc": auc}


def karmasiklik_matrisi_olustur(sonuclar):
    """
    Karmaşıklık Matrisi (Confusion Matrix) görselleştirmesi.
    
    Matris yapısı:
                        Tahmin
                    Normal  Tümör
    Gerçek Normal  [  TN  |  FP  ]
           Tümör  [  FN  |  TP  ]
    
    - TN (True Negative): Doğru "Normal" tahminleri
    - TP (True Positive): Doğru "Tümör" tahminleri  
    - FP (False Positive): Yanlışlıkla "Tümör" denen Normal örnekler
    - FN (False Negative): Kaçırılan Tümör örnekleri (en tehlikeli hata!)
    
    Amaç: Modelin hangi tip hataları yaptığını görselleştirmek.
    """
    print("\n  📊 Karmaşıklık matrisi oluşturuluyor...")
    
    y_true = sonuclar["y_true"]
    y_pred = sonuclar["y_pred"]
    
    cm = confusion_matrix(y_true, y_pred)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # --- Sol: Sayılarla ---
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=["Normal", "Tümör"],
                yticklabels=["Normal", "Tümör"],
                ax=axes[0], linewidths=2, linecolor='white',
                annot_kws={"size": 18, "fontweight": "bold"})
    
    axes[0].set_xlabel('Tahmin Edilen Sınıf', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Gerçek Sınıf', fontsize=12, fontweight='bold')
    axes[0].set_title('Karmaşıklık Matrisi (Sayılar)', fontsize=13, fontweight='bold')
    
    # Hücrelere açıklama ekle
    tn, fp, fn, tp = cm.ravel()
    aciklamalar = [
        [f"TN={tn}\n(Doğru Normal)", f"FP={fp}\n(Yanlış Alarm)"],
        [f"FN={fn}\n(Kaçırılan Tümör)", f"TP={tp}\n(Doğru Tümör)"]
    ]
    
    # --- Sağ: Yüzdelerle ---
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    sns.heatmap(cm_norm, annot=True, fmt='.1%', cmap='RdYlGn',
                xticklabels=["Normal", "Tümör"],
                yticklabels=["Normal", "Tümör"],
                ax=axes[1], linewidths=2, linecolor='white',
                vmin=0, vmax=1,
                annot_kws={"size": 16, "fontweight": "bold"})
    
    axes[1].set_xlabel('Tahmin Edilen Sınıf', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Gerçek Sınıf', fontsize=12, fontweight='bold')
    axes[1].set_title('Karmaşıklık Matrisi (Yüzdeler)', fontsize=13, fontweight='bold')
    
    fig.suptitle(f'Lojistik Regresyon Sınıflandırma Sonuçları\n'
                 f'({sonuclar["cv_tipi"]} Çapraz Doğrulama, k={sonuclar["n_folds"]})',
                 fontsize=14, fontweight='bold', y=1.05)
    
    plt.tight_layout()
    dosya_yolu = os.path.join(SEKIL_DIZINI, "06_karmasiklik_matrisi.png")
    plt.savefig(dosya_yolu)
    plt.close()
    print(f"  ✓ Kaydedildi: {dosya_yolu}")


def roc_egrisi_olustur(sonuclar):
    """
    ROC (Receiver Operating Characteristic) eğrisi oluşturur.
    
    ROC eğrisi, modelin farklı eşik değerlerindeki performansını gösterir:
    - X ekseni: Yanlış Pozitif Oranı (FPR) - 1 - Özgüllük
    - Y ekseni: Doğru Pozitif Oranı (TPR) - Duyarlılık
    
    AUC (Area Under Curve): Eğrinin altındaki alan
    - 0.5 = Rastgele tahmin (çapraz çizgi)
    - 1.0 = Mükemmel sınıflandırma
    - 0.7-0.8 = Kabul edilebilir
    - 0.8-0.9 = İyi
    - 0.9-1.0 = Mükemmel
    
    Amaç: Modelin genel ayırt edici gücünü değerlendirmek.
    """
    print("  📈 ROC eğrisi oluşturuluyor...")
    
    y_true = sonuclar["y_true"]
    y_proba = sonuclar["y_proba"]
    
    try:
        fpr, tpr, thresholds = roc_curve(y_true, y_proba)
        auc = roc_auc_score(y_true, y_proba)
    except ValueError:
        print("  ⚠ ROC eğrisi oluşturulamadı (tek sınıf problemi olabilir)")
        return
    
    fig, ax = plt.subplots(figsize=(8, 7))
    
    # ROC eğrisi
    ax.plot(fpr, tpr, color='#e74c3c', lw=2.5, 
            label=f'Lojistik Regresyon (AUC = {auc:.3f})')
    
    # Rastgele tahmin çizgisi
    ax.plot([0, 1], [0, 1], color='gray', lw=1.5, linestyle='--',
            label='Rastgele Tahmin (AUC = 0.500)')
    
    # Optimal nokta (Youden's J index)
    j_index = tpr - fpr
    optimal_idx = np.argmax(j_index)
    ax.scatter(fpr[optimal_idx], tpr[optimal_idx], color='#2ecc71', 
               s=100, zorder=5, label=f'Optimal Nokta (eşik={thresholds[optimal_idx]:.2f})')
    
    # AUC alanını renklendir
    ax.fill_between(fpr, tpr, alpha=0.1, color='#e74c3c')
    
    ax.set_xlabel('Yanlış Pozitif Oranı (1 - Özgüllük)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Doğru Pozitif Oranı (Duyarlılık)', fontsize=12, fontweight='bold')
    ax.set_title('ROC Eğrisi - Lojistik Regresyon\n(Çapraz Doğrulama Tahminleri)',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='lower right')
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.grid(alpha=0.3)
    ax.set_aspect('equal')
    
    plt.tight_layout()
    dosya_yolu = os.path.join(SEKIL_DIZINI, "07_roc_egrisi.png")
    plt.savefig(dosya_yolu)
    plt.close()
    print(f"  ✓ Kaydedildi: {dosya_yolu}")


def ozellik_onem_analizi(sonuclar):
    """
    Lojistik Regresyon katsayılarını (feature importance) analiz eder.
    
    Lojistik Regresyonda her genin bir katsayısı (β) vardır:
    - Pozitif katsayı (β > 0): İfade arttıkça Tümör olasılığı artar (Tümör belirteci)
    - Negatif katsayı (β < 0): İfade arttıkça Normal olasılığı artar (Normal doku belirteci)
    - Katsayının mutlak büyüklüğü (|β|): Genin sınıflandırmadaki ayırt edici gücünü gösterir.
    
    Not: Katsayılar standardize edilmiş (Z-score) veriler üzerinde hesaplandığından
    genler birbiriyle doğrudan karşılaştırılabilir.
    
    Amaç: Hangi genlerin Normal/Tümör ayrımında en belirleyici olduğunu bulmak.
    """
    print("  🏆 Özellik önem analizi yapılıyor...")
    
    model = sonuclar["model"]
    feature_names = sonuclar["feature_names"]
    
    # Katsayıları al
    katsayilar = model.coef_[0]
    
    # DataFrame oluştur
    onem_df = pd.DataFrame({
        "Gen": feature_names,
        "Katsayı (β)": katsayilar,
        "Mutlak Katsayı": np.abs(katsayilar),
        "Tahmin Yönü": [
            "Tümör Tahmini (β > 0)" if k > 0 else "Normal Doku Tahmini (β < 0)" 
            for k in katsayilar
        ],
        "Biyolojik Anlam": [
            "Tümörde Yüksek İfade" if k > 0 else "Normal Dokuda Yüksek İfade"
            for k in katsayilar
        ]
    }).sort_values("Mutlak Katsayı", ascending=True)  # Yatay barda en önemli en üstte olsun diye ascending=True
    
    # Sonuçları yazdır
    print("\n  ┌────────────────────────────────────────────────────────────────────────┐")
    print(f"  │ {'Gen':<8} {'Katsayı (β)':>12} {'|β|':>8} {'Tahmin Yönü':>24} {'Biyolojik Anlam':>18} │")
    print("  ├────────────────────────────────────────────────────────────────────────┤")
    for _, satir in onem_df.iloc[::-1].iterrows():
        print(f"  │ {satir['Gen']:<8} {satir['Katsayı (β)']:>12.4f} "
              f"{satir['Mutlak Katsayı']:>8.4f} {satir['Tahmin Yönü']:>24} {satir['Biyolojik Anlam']:>18} │")
    print("  └────────────────────────────────────────────────────────────────────────┘")
    
    # Grafik oluştur
    fig, ax = plt.subplots(figsize=(10, 6))
    
    renkler = ['#e74c3c' if k > 0 else '#2ecc71' for k in onem_df["Katsayı (β)"]]
    
    bars = ax.barh(onem_df["Gen"], onem_df["Katsayı (β)"], color=renkler,
                   edgecolor='white', linewidth=0.8, height=0.55, alpha=0.9)
    
    # Çubukların yanına değer ve açıklama yaz
    for bar, val in zip(bars, onem_df["Katsayı (β)"]):
        x_pos = bar.get_width()
        ha = 'left' if x_pos >= 0 else 'right'
        offset = 0.04 if x_pos >= 0 else -0.04
        etiket = f"+{val:.3f} (Tümör)" if val > 0 else f"{val:.3f} (Normal)"
        ax.text(x_pos + offset, bar.get_y() + bar.get_height()/2,
                etiket, ha=ha, va='center', fontsize=10, fontweight='bold',
                color='#c0392b' if val > 0 else '#27ae60')
    
    ax.axvline(x=0, color='black', linewidth=1.0, linestyle='--')
    
    # Eksen limitlerini genişlet ki metinler taşmasın
    max_limit = max(abs(onem_df["Katsayı (β)"])) * 1.35
    ax.set_xlim(-max_limit, max_limit)
    
    ax.set_xlabel('Lojistik Regresyon Katsayısı (β)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Genler', fontsize=12, fontweight='bold')
    ax.set_title('Gen Özellik Önemi ve Etki Yönü (Lojistik Regresyon Katsayıları)\n'
                 'β > 0: Tümörde Yüksek İfade  |  β < 0: Normal Dokuda Yüksek İfade',
                 fontsize=13, fontweight='bold', pad=15)
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='x', alpha=0.3, linestyle=':')
    
    # Legend - Sadece veri setinde mevcut olan yönleri göster veya net açıklayıcı ekle
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#e74c3c', label='β > 0: Tümör lehine belirteç (Tümörde Yüksek İfade)'),
        Patch(facecolor='#2ecc71', label='β < 0: Normal doku belirteci (Normal Dokuda Yüksek İfade)')
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=10, framealpha=0.9)
    
    plt.tight_layout()
    dosya_yolu = os.path.join(SEKIL_DIZINI, "08_ozellik_onemi.png")
    plt.savefig(dosya_yolu)
    plt.close()
    print(f"  ✓ Kaydedildi: {dosya_yolu}")
    
    # Sonuçları kaydet
    onem_dosya = os.path.join(SONUC_DIZINI, "gen_onem_sirasi.csv")
    onem_df.iloc[::-1].to_csv(onem_dosya, index=False)
    print(f"  💾 Kaydedildi: {onem_dosya}")


# =====================================================================
# ANA PROGRAM
# =====================================================================
if __name__ == "__main__":
    print("=" * 70)
    print("  🤖 Kanser Gen İfadesi Analizcisi - Makine Öğrenimi")
    print("  📦 Veri Seti: GSE109169 (Meme Kanseri)")
    print("=" * 70)
    
    os.makedirs(SONUC_DIZINI, exist_ok=True)
    os.makedirs(SEKIL_DIZINI, exist_ok=True)
    
    # Veri hazırla
    X, y, groups, feature_names, sample_ids = veri_hazirla()
    
    # Çapraz doğrulama
    sonuclar = capraz_dogrulama_yap(X, y, groups, feature_names)
    
    # Performans metrikleri
    metrikler = performans_metrikleri_hesapla(sonuclar)
    
    # Görselleştirmeler
    print("\n" + "=" * 60)
    print("  🎨 ML GÖRSELLEŞTİRMELERİ")
    print("=" * 60 + "\n")
    
    karmasiklik_matrisi_olustur(sonuclar)
    roc_egrisi_olustur(sonuclar)
    ozellik_onem_analizi(sonuclar)
    
    # Özet
    print("\n" + "=" * 60)
    print("  📋 SONUÇ ÖZETİ")
    print("=" * 60)
    
    print(f"""
  Model: Lojistik Regresyon
  Özellikler: {', '.join(feature_names)}
  Çapraz Doğrulama: {sonuclar['cv_tipi']} (k={sonuclar['n_folds']})
  
  Performans:
    Doğruluk  : {metrikler['dogruluk']:.1%}
    F1 Skoru  : {metrikler['f1']:.1%}
    AUC-ROC   : {metrikler['auc']:.1%} {'(mükemmel)' if metrikler['auc'] and metrikler['auc'] > 0.9 else '(iyi)' if metrikler['auc'] and metrikler['auc'] > 0.8 else ''}
  
  ⚠️ UYARI: Bu model eğitim amaçlıdır.
     Klinik karar vermek için kullanılmamalıdır.
     Küçük örneklem boyutu (n=50) sonuçları sınırlar.
""")
    
    print(f"  📁 Grafikler: {SEKIL_DIZINI}")
    print(f"  📁 Sonuçlar: {SONUC_DIZINI}")
    print("\n  ✅ Tüm analizler tamamlandı!")
    print("\n" + "=" * 70)
