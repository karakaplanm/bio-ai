#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
Adım 2: Gen İfadesi Analizi - İstatistik ve Görselleştirme
=============================================================================

Bu betik, GSE109169 veri setindeki gen ifadesi verilerini analiz eder:

1. Veri yükleme ve ön işleme
2. Keşifsel veri analizi (EDA)
3. Normal vs Tümör dokusu karşılaştırması
4. İstatistiksel testler (t-test, Mann-Whitney U)
5. Görselleştirmeler (çubuk grafikler, ısı haritaları, kutu grafikleri)

Kullanılan genler: TP53, BRCA1, ERBB2, MKI67, ESR1

⚠️ NOT: Bu betik gerçek deneysel verileri analiz eder.
   Veriler GSE109169 veri setinden gelmelidir.
   Önce 01_veri_indirme.py betiğini çalıştırın.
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

# Matplotlib Türkçe karakter ve çıktı ayarları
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

# Gen açıklamaları (biyolojik bağlam)
GEN_ACIKLAMALARI = {
    "TP53": "Tümör baskılayıcı gen; hücre döngüsü kontrolü ve apoptoz",
    "BRCA1": "DNA onarım geni; mutasyonları meme kanseri riskini artırır",
    "ERBB2": "HER2 reseptörü; aşırı ifadesi agresif kanseri işaret eder",
    "MKI67": "Hücre çoğalma belirteci; aktif bölünen hücrelerde bulunur",
    "ESR1": "Östrojen reseptörü; hormon tedavisine yanıt için önemli"
}

# Renk paleti
RENKLER = {"Normal": "#2ecc71", "Tumor": "#e74c3c"}


def veri_yukle():
    """
    CSV dosyalarından gen ifadesi ve metadata verilerini yükler.
    
    Beklenen dosyalar:
    - data/gene_expression.csv: Gen ifadesi matrisi
    - data/sample_metadata.csv: Örnek bilgileri
    
    Returns:
        tuple: (expression_df, metadata_df)
    """
    print("\n📂 Veriler yükleniyor...\n")
    
    exp_dosya = os.path.join(VERI_DIZINI, "gene_expression.csv")
    meta_dosya = os.path.join(VERI_DIZINI, "sample_metadata.csv")
    
    # Dosyaların varlığını kontrol et
    for dosya in [exp_dosya, meta_dosya]:
        if not os.path.exists(dosya):
            print(f"  ❌ Dosya bulunamadı: {dosya}")
            print("  → Önce 01_veri_indirme.py betiğini çalıştırın!")
            sys.exit(1)
    
    # Gen ifadesi verisi
    expression_df = pd.read_csv(exp_dosya, index_col=0)
    print(f"  ✓ Gen ifadesi matrisi: {expression_df.shape[0]} gen x {expression_df.shape[1]} örnek")
    
    # Metadata
    metadata_df = pd.read_csv(meta_dosya)
    print(f"  ✓ Metadata: {len(metadata_df)} örnek")
    
    # Hedef genlerin mevcut olup olmadığını kontrol et
    mevcut_genler = [g for g in HEDEF_GENLER if g in expression_df.index]
    eksik_genler = [g for g in HEDEF_GENLER if g not in expression_df.index]
    
    if eksik_genler:
        print(f"\n  ⚠ Eksik genler: {eksik_genler}")
        print(f"    Mevcut genler: {mevcut_genler}")
    
    if not mevcut_genler:
        print("  ❌ Hiçbir hedef gen bulunamadı!")
        print("  Gen ifadesi dosyasındaki genler:")
        print(f"    {list(expression_df.index[:20])}...")
        sys.exit(1)
    
    # Sadece hedef genleri filtrele
    expression_df = expression_df.loc[mevcut_genler]
    print(f"\n  🎯 Analiz edilecek genler: {mevcut_genler}")
    
    return expression_df, metadata_df


def kesfedici_analiz(expression_df, metadata_df):
    """
    Keşifsel Veri Analizi (Exploratory Data Analysis - EDA)
    
    Verinin genel yapısını, dağılımını ve temel istatistiklerini inceler.
    Bu adım, verinin kalitesini ve analiz için uygunluğunu değerlendirir.
    
    Args:
        expression_df: Gen ifadesi DataFrame
        metadata_df: Metadata DataFrame
    
    Returns:
        dict: Temel istatistikler
    """
    print("\n" + "=" * 60)
    print("  📊 KEŞİFSEL VERİ ANALİZİ (EDA)")
    print("=" * 60)
    
    # -------------------------------------------------------------------
    # Doku tipi dağılımı
    # -------------------------------------------------------------------
    print("\n  📌 Örnek Dağılımı:")
    doku_dagilimi = metadata_df["tissue_type"].value_counts()
    for tip, sayi in doku_dagilimi.items():
        print(f"     {tip}: {sayi} örnek")
    
    # -------------------------------------------------------------------
    # Eşleşmiş hasta bilgisi
    # -------------------------------------------------------------------
    if "patient_id" in metadata_df.columns:
        hasta_sayisi = metadata_df["patient_id"].nunique()
        print(f"\n  📌 Eşleşmiş Hasta Sayısı: {hasta_sayisi}")
        
        # Eşleşme kontrolü: her hastanın hem normal hem tümör örneği var mı?
        eslesmis = metadata_df.groupby("patient_id")["tissue_type"].apply(
            lambda x: set(x) == {"Normal", "Tumor"}
        )
        tam_eslesmis = eslesmis.sum()
        print(f"     Tam eşleşmiş çiftler: {tam_eslesmis}")
    
    # -------------------------------------------------------------------
    # Gen ifadesi özet istatistikleri
    # -------------------------------------------------------------------
    print("\n  📌 Gen İfadesi Özet İstatistikleri:")
    print("  " + "-" * 55)
    print(f"  {'Gen':<10} {'Ortalama':>10} {'Std':>10} {'Min':>10} {'Maks':>10}")
    print("  " + "-" * 55)
    
    istatistikler = {}
    for gen in expression_df.index:
        degerler = expression_df.loc[gen].values.astype(float)
        istatistikler[gen] = {
            "ortalama": np.mean(degerler),
            "std": np.std(degerler),
            "min": np.min(degerler),
            "maks": np.max(degerler)
        }
        print(f"  {gen:<10} {np.mean(degerler):>10.3f} {np.std(degerler):>10.3f} "
              f"{np.min(degerler):>10.3f} {np.max(degerler):>10.3f}")
    
    print("  " + "-" * 55)
    
    # -------------------------------------------------------------------
    # Eksik veri kontrolü
    # -------------------------------------------------------------------
    eksik_sayi = expression_df.isna().sum().sum()
    print(f"\n  📌 Eksik Değer Sayısı: {eksik_sayi}")
    
    return istatistikler


def normal_vs_tumor_karsilastirma(expression_df, metadata_df):
    """
    Normal doku ile tümör dokusu arasındaki gen ifadesi karşılaştırması.
    
    Her gen için:
    1. Normal ve tümör gruplarının ortalama ifade değerlerini hesaplar
    2. Fold Change (kat değişimi) hesaplar
    3. İstatistiksel anlamlılık testleri uygular
    
    Kullanılan testler:
    - Bağımsız örneklem t-testi: Normal dağılım varsayımı altında
    - Mann-Whitney U testi: Dağılımdan bağımsız (non-parametrik) alternatif
    - Eşleşmiş t-testi: Aynı hastadan gelen eşleşmiş örnekler için
    
    Args:
        expression_df: Gen ifadesi DataFrame
        metadata_df: Metadata DataFrame
    
    Returns:
        pd.DataFrame: Karşılaştırma sonuçları
    """
    print("\n" + "=" * 60)
    print("  📈 NORMAL vs TÜMÖR KARŞILAŞTIRMASI")
    print("=" * 60)
    
    # Normal ve tümör örnek ID'lerini belirle
    normal_ornekler = metadata_df[metadata_df["tissue_type"] == "Normal"]["sample_id"].tolist()
    tumor_ornekler = metadata_df[metadata_df["tissue_type"] == "Tumor"]["sample_id"].tolist()
    
    # Expression matrix sütunlarıyla eşleşen örnekleri filtrele
    normal_ornekler = [s for s in normal_ornekler if s in expression_df.columns]
    tumor_ornekler = [s for s in tumor_ornekler if s in expression_df.columns]
    
    print(f"\n  Karşılaştırma: {len(normal_ornekler)} Normal vs {len(tumor_ornekler)} Tümör\n")
    
    sonuclar = []
    
    for gen in expression_df.index:
        normal_degerler = expression_df.loc[gen, normal_ornekler].astype(float).values
        tumor_degerler = expression_df.loc[gen, tumor_ornekler].astype(float).values
        
        # NaN değerleri temizle
        normal_degerler = normal_degerler[~np.isnan(normal_degerler)]
        tumor_degerler = tumor_degerler[~np.isnan(tumor_degerler)]
        
        # Ortalamalar
        normal_ort = np.mean(normal_degerler)
        tumor_ort = np.mean(tumor_degerler)
        
        # Fold Change (log2 ölçeğinde ise fark olarak hesaplanır)
        # log2(Tumor/Normal) = log2(Tumor) - log2(Normal)
        log2_fc = tumor_ort - normal_ort  # Veriler zaten log2 ölçeğindeyse
        
        # İstatistiksel testler
        # 1. Bağımsız örneklem t-testi (Student's t-test)
        t_stat, t_pvalue = stats.ttest_ind(tumor_degerler, normal_degerler)
        
        # 2. Mann-Whitney U testi (non-parametrik)
        u_stat, u_pvalue = stats.mannwhitneyu(tumor_degerler, normal_degerler,
                                               alternative='two-sided')
        
        # 3. Eşleşmiş t-testi (eğer eşleşmiş veri varsa)
        paired_pvalue = np.nan
        if "patient_id" in metadata_df.columns:
            # Eşleşmiş örnekleri bul
            eslesmis_meta = metadata_df[metadata_df["sample_id"].isin(
                normal_ornekler + tumor_ornekler
            )]
            
            eslesmis_hastalar = eslesmis_meta.groupby("patient_id").filter(
                lambda x: len(x) == 2 and set(x["tissue_type"]) == {"Normal", "Tumor"}
            )
            
            if len(eslesmis_hastalar) > 0:
                eslesmis_normal = []
                eslesmis_tumor = []
                
                for hasta in eslesmis_hastalar["patient_id"].unique():
                    hasta_veri = eslesmis_hastalar[eslesmis_hastalar["patient_id"] == hasta]
                    n_id = hasta_veri[hasta_veri["tissue_type"] == "Normal"]["sample_id"].iloc[0]
                    t_id = hasta_veri[hasta_veri["tissue_type"] == "Tumor"]["sample_id"].iloc[0]
                    
                    n_val = expression_df.loc[gen, n_id]
                    t_val = expression_df.loc[gen, t_id]
                    
                    if not (np.isnan(float(n_val)) or np.isnan(float(t_val))):
                        eslesmis_normal.append(float(n_val))
                        eslesmis_tumor.append(float(t_val))
                
                if len(eslesmis_normal) >= 2:
                    _, paired_pvalue = stats.ttest_rel(eslesmis_tumor, eslesmis_normal)
        
        # Sonuçları topla
        sonuclar.append({
            "Gen": gen,
            "Aciklama": GEN_ACIKLAMALARI.get(gen, ""),
            "Normal_Ortalama": round(normal_ort, 4),
            "Tumor_Ortalama": round(tumor_ort, 4),
            "Log2_FoldChange": round(log2_fc, 4),
            "Yukselen_Doku": "Tümör" if log2_fc > 0 else "Normal",
            "T_Test_p": t_pvalue,
            "MannWhitney_p": u_pvalue,
            "Paired_T_Test_p": paired_pvalue
        })
    
    sonuc_df = pd.DataFrame(sonuclar)
    
    # Sonuçları yazdır
    print("  " + "-" * 80)
    print(f"  {'Gen':<8} {'Normal':>8} {'Tümör':>8} {'log2FC':>8} {'Yön':>8} "
          f"{'t-test p':>10} {'MW p':>10} {'Eşl. p':>10}")
    print("  " + "-" * 80)
    
    for _, satir in sonuc_df.iterrows():
        # Anlamlılık yıldızı
        yildiz = ""
        if satir["T_Test_p"] < 0.001:
            yildiz = "***"
        elif satir["T_Test_p"] < 0.01:
            yildiz = "**"
        elif satir["T_Test_p"] < 0.05:
            yildiz = "*"
        
        paired_str = f"{satir['Paired_T_Test_p']:.4f}" if not np.isnan(satir['Paired_T_Test_p']) else "N/A"
        
        print(f"  {satir['Gen']:<8} {satir['Normal_Ortalama']:>8.3f} {satir['Tumor_Ortalama']:>8.3f} "
              f"{satir['Log2_FoldChange']:>8.3f} {'↑ Tüm' if satir['Log2_FoldChange'] > 0 else '↓ Nor':>8} "
              f"{satir['T_Test_p']:>9.4f}{yildiz} {satir['MannWhitney_p']:>9.4f} {paired_str:>10}")
    
    print("  " + "-" * 80)
    print("  Anlamlılık: * p<0.05, ** p<0.01, *** p<0.001")
    
    # Sonuçları kaydet
    sonuc_dosya = os.path.join(SONUC_DIZINI, "istatistik_sonuclari.csv")
    sonuc_df.to_csv(sonuc_dosya, index=False)
    print(f"\n  💾 Sonuçlar kaydedildi: {sonuc_dosya}")
    
    return sonuc_df


def cubuk_grafik_olustur(expression_df, metadata_df):
    """
    Normal vs Tümör gen ifadesi karşılaştırması için çubuk grafik.
    
    Bu grafik, her gen için normal ve tümör dokusundaki ortalama
    gen ifadesi seviyesini yan yana gösterir. Hata çubukları
    standart hatayı (SEM) temsil eder.
    
    Amaç: Genlerin iki doku tipindeki ifade farklılıklarını
    görsel olarak karşılaştırmak.
    """
    print("\n  📊 Çubuk grafik oluşturuluyor...")
    
    normal_ornekler = metadata_df[metadata_df["tissue_type"] == "Normal"]["sample_id"].tolist()
    tumor_ornekler = metadata_df[metadata_df["tissue_type"] == "Tumor"]["sample_id"].tolist()
    normal_ornekler = [s for s in normal_ornekler if s in expression_df.columns]
    tumor_ornekler = [s for s in tumor_ornekler if s in expression_df.columns]
    
    genler = expression_df.index.tolist()
    
    # Ortalama ve standart hata hesapla
    normal_ort = []
    tumor_ort = []
    normal_sem = []
    tumor_sem = []
    
    for gen in genler:
        n_vals = expression_df.loc[gen, normal_ornekler].astype(float).dropna().values
        t_vals = expression_df.loc[gen, tumor_ornekler].astype(float).dropna().values
        
        normal_ort.append(np.mean(n_vals))
        tumor_ort.append(np.mean(t_vals))
        normal_sem.append(stats.sem(n_vals))
        tumor_sem.append(stats.sem(t_vals))
    
    # Grafik oluştur
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(genler))
    genislik = 0.35
    
    # Çubuklar
    cubuk_normal = ax.bar(x - genislik/2, normal_ort, genislik,
                          yerr=normal_sem, capsize=5,
                          label='Normal Doku', color=RENKLER["Normal"],
                          edgecolor='white', linewidth=0.5, alpha=0.9)
    
    cubuk_tumor = ax.bar(x + genislik/2, tumor_ort, genislik,
                         yerr=tumor_sem, capsize=5,
                         label='Tümör Dokusu', color=RENKLER["Tumor"],
                         edgecolor='white', linewidth=0.5, alpha=0.9)
    
    # İstatistiksel anlamlılık yıldızları ekle
    for i, gen in enumerate(genler):
        n_vals = expression_df.loc[gen, normal_ornekler].astype(float).dropna().values
        t_vals = expression_df.loc[gen, tumor_ornekler].astype(float).dropna().values
        _, p_value = stats.ttest_ind(t_vals, n_vals)
        
        maks_deger = max(normal_ort[i] + normal_sem[i], tumor_ort[i] + tumor_sem[i])
        
        if p_value < 0.001:
            ax.text(i, maks_deger + 0.3, '***', ha='center', fontsize=12, fontweight='bold')
        elif p_value < 0.01:
            ax.text(i, maks_deger + 0.3, '**', ha='center', fontsize=12, fontweight='bold')
        elif p_value < 0.05:
            ax.text(i, maks_deger + 0.3, '*', ha='center', fontsize=12, fontweight='bold')
        else:
            ax.text(i, maks_deger + 0.3, 'ns', ha='center', fontsize=9, color='gray')
    
    # Grafik ayarları
    ax.set_xlabel('Genler', fontsize=13, fontweight='bold')
    ax.set_ylabel('Gen İfadesi Seviyesi (log2)', fontsize=13, fontweight='bold')
    ax.set_title('Normal Doku vs Tümör Dokusu Gen İfadesi Karşılaştırması\n'
                 '(GSE109169 - Meme Kanseri)', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(genler, fontsize=12, fontweight='bold')
    ax.legend(fontsize=11, loc='upper right')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.3)
    
    # Alt not
    ax.text(0.5, -0.15, 'Hata çubukları: Standart Hata (SEM) | * p<0.05, ** p<0.01, *** p<0.001 (t-test)',
            ha='center', transform=ax.transAxes, fontsize=9, color='gray')
    
    plt.tight_layout()
    dosya_yolu = os.path.join(SEKIL_DIZINI, "01_cubuk_grafik_normal_vs_tumor.png")
    plt.savefig(dosya_yolu)
    plt.close()
    print(f"  ✓ Kaydedildi: {dosya_yolu}")


def isi_haritasi_olustur(expression_df, metadata_df):
    """
    Gen ifadesi ısı haritası (heatmap) oluşturur.
    
    Isı haritası, tüm örnekler ve genler arasındaki gen ifadesi
    paternlerini tek bir grafikte gösterir. Renkler ifade seviyesini
    temsil eder (koyu = düşük, açık = yüksek).
    
    Z-score normalizasyonu uygulanır: Her genin ortalama ifadesi 0'a,
    standart sapması 1'e ayarlanır. Bu sayede farklı ölçeklerdeki
    genler karşılaştırılabilir hale gelir.
    
    Amaç: Normal ve tümör örneklerinin gen ifadesi profillerini
    kümeleme ile görselleştirmek.
    """
    print("  🗺️  Isı haritası oluşturuluyor...")
    
    # Z-score normalizasyonu (satır bazında, yani gen bazında)
    # z = (x - ortalama) / standart_sapma
    expression_zs = expression_df.apply(
        lambda row: (row - row.mean()) / row.std() if row.std() > 0 else row * 0,
        axis=1
    )
    
    # Sütun renklerini belirle (Normal=yeşil, Tümör=kırmızı)
    sutun_renkleri = []
    for ornek in expression_df.columns:
        meta_satir = metadata_df[metadata_df["sample_id"] == ornek]
        if len(meta_satir) > 0:
            tip = meta_satir["tissue_type"].iloc[0]
            sutun_renkleri.append(RENKLER.get(tip, "#999999"))
        else:
            sutun_renkleri.append("#999999")
    
    # Clustermap (hiyerarşik kümeleme ile ısı haritası)
    fig_height = max(4, len(expression_df.index) * 0.8)
    fig_width = max(10, len(expression_df.columns) * 0.3)
    
    g = sns.clustermap(
        expression_zs.astype(float),
        cmap="RdBu_r",          # Kırmızı-Mavi renk skalası (yüksek=kırmızı)
        col_colors=sutun_renkleri,
        figsize=(min(fig_width, 20), min(fig_height, 10)),
        yticklabels=True,
        xticklabels=False,       # Çok fazla örnek olduğu için ID'leri gizle
        dendrogram_ratio=(0.15, 0.15),
        cbar_kws={"label": "Z-score"},
        center=0,
        vmin=-3, vmax=3,
        method='ward',           # Ward kümeleme yöntemi
        metric='euclidean',      # Öklid uzaklığı
        row_cluster=True,
        col_cluster=True
    )
    
    g.fig.suptitle('Gen İfadesi Isı Haritası (Z-score)\n'
                   'GSE109169 - Meme Kanseri', 
                   y=1.02, fontsize=14, fontweight='bold')
    
    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=RENKLER["Normal"], label='Normal Doku'),
        Patch(facecolor=RENKLER["Tumor"], label='Tümör Dokusu')
    ]
    g.ax_heatmap.legend(handles=legend_elements, loc='upper left',
                        bbox_to_anchor=(0, -0.1), ncol=2, fontsize=10)
    
    dosya_yolu = os.path.join(SEKIL_DIZINI, "02_isi_haritasi.png")
    g.savefig(dosya_yolu)
    plt.close()
    print(f"  ✓ Kaydedildi: {dosya_yolu}")


def kutu_grafik_olustur(expression_df, metadata_df):
    """
    Her gen için kutu grafiği (box plot) oluşturur.
    
    Kutu grafikleri, veri dağılımının beş sayı özetini gösterir:
    minimum, Q1 (25. yüzdelik), medyan, Q3 (75. yüzdelik), maksimum.
    
    Ayrıca aykırı değerler (outliers) elmas noktaları olarak gösterilir.
    Her noktanın üzerinde strip plot ile gerçek veri noktaları da eklenir.
    
    Amaç: Her genin Normal ve Tümör dokusundaki ifade dağılımını
    detaylı olarak karşılaştırmak.
    """
    print("  📦 Kutu grafikleri oluşturuluyor...")
    
    # Veriyi uzun (long) formata dönüştür
    normal_ornekler = metadata_df[metadata_df["tissue_type"] == "Normal"]["sample_id"].tolist()
    tumor_ornekler = metadata_df[metadata_df["tissue_type"] == "Tumor"]["sample_id"].tolist()
    normal_ornekler = [s for s in normal_ornekler if s in expression_df.columns]
    tumor_ornekler = [s for s in tumor_ornekler if s in expression_df.columns]
    
    uzun_veri = []
    for gen in expression_df.index:
        for ornek in normal_ornekler:
            uzun_veri.append({
                "Gen": gen,
                "Doku Tipi": "Normal",
                "İfade Seviyesi": float(expression_df.loc[gen, ornek])
            })
        for ornek in tumor_ornekler:
            uzun_veri.append({
                "Gen": gen,
                "Doku Tipi": "Tümör",
                "İfade Seviyesi": float(expression_df.loc[gen, ornek])
            })
    
    uzun_df = pd.DataFrame(uzun_veri)
    
    # Her gen için ayrı panel
    n_gen = len(expression_df.index)
    fig, axes = plt.subplots(1, n_gen, figsize=(4 * n_gen, 6), sharey=False)
    
    if n_gen == 1:
        axes = [axes]
    
    for i, gen in enumerate(expression_df.index):
        ax = axes[i]
        gen_veri = uzun_df[uzun_df["Gen"] == gen]
        
        # Kutu grafiği
        sns.boxplot(data=gen_veri, x="Doku Tipi", y="İfade Seviyesi",
                    palette={"Normal": RENKLER["Normal"], "Tümör": RENKLER["Tumor"]},
                    ax=ax, width=0.5, linewidth=1.5, fliersize=0)
        
        # Veri noktalarını ekle (strip plot)
        sns.stripplot(data=gen_veri, x="Doku Tipi", y="İfade Seviyesi",
                      palette={"Normal": RENKLER["Normal"], "Tümör": RENKLER["Tumor"]},
                      ax=ax, size=4, alpha=0.5, jitter=True)
        
        ax.set_title(gen, fontsize=13, fontweight='bold')
        ax.set_xlabel('')
        if i == 0:
            ax.set_ylabel('Gen İfadesi (log2)', fontsize=11)
        else:
            ax.set_ylabel('')
        
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        # p-değeri ekle
        n_vals = gen_veri[gen_veri["Doku Tipi"] == "Normal"]["İfade Seviyesi"].dropna().values
        t_vals = gen_veri[gen_veri["Doku Tipi"] == "Tümör"]["İfade Seviyesi"].dropna().values
        _, p = stats.ttest_ind(t_vals, n_vals)
        
        if p < 0.001:
            p_text = "p < 0.001"
        else:
            p_text = f"p = {p:.3f}"
        ax.text(0.5, 0.95, p_text, ha='center', transform=ax.transAxes,
                fontsize=9, color='red' if p < 0.05 else 'gray')
    
    fig.suptitle('Gen İfadesi Dağılımı - Normal vs Tümör\n(GSE109169 - Meme Kanseri)',
                 fontsize=14, fontweight='bold', y=1.03)
    
    plt.tight_layout()
    dosya_yolu = os.path.join(SEKIL_DIZINI, "03_kutu_grafikleri.png")
    plt.savefig(dosya_yolu)
    plt.close()
    print(f"  ✓ Kaydedildi: {dosya_yolu}")


def korelasyon_haritasi_olustur(expression_df, metadata_df):
    """
    Genler arası korelasyon ısı haritası oluşturur.
    
    Bu grafik, hedef genler arasındaki ifade korelasyonunu gösterir.
    Pozitif korelasyon: İki gen birlikte artar veya azalır.
    Negatif korelasyon: Bir gen artarken diğeri azalır.
    
    Pearson korelasyon katsayısı kullanılır (r = -1 ile +1 arası).
    
    Amaç: Genlerin birbirleriyle olan ifade ilişkilerini keşfetmek.
    """
    print("  🔗 Korelasyon haritası oluşturuluyor...")
    
    # Genler arası korelasyon (transpoz alıyoruz çünkü genler satırlarda)
    korelasyon = expression_df.T.astype(float).corr(method='pearson')
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    mask = np.triu(np.ones_like(korelasyon, dtype=bool), k=1)  # Üst üçgeni maskele
    
    sns.heatmap(korelasyon, annot=True, fmt='.3f', cmap='coolwarm',
                center=0, vmin=-1, vmax=1, square=True,
                mask=mask, ax=ax,
                linewidths=1, linecolor='white',
                cbar_kws={"label": "Pearson Korelasyon (r)", "shrink": 0.8})
    
    ax.set_title('Genler Arası İfade Korelasyonu\n(GSE109169 - Meme Kanseri)',
                 fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    dosya_yolu = os.path.join(SEKIL_DIZINI, "04_korelasyon_haritasi.png")
    plt.savefig(dosya_yolu)
    plt.close()
    print(f"  ✓ Kaydedildi: {dosya_yolu}")


def eslesmis_grafik_olustur(expression_df, metadata_df):
    """
    Eşleşmiş örnekler için çizgi grafiği.
    
    Aynı hastadan alınan Normal ve Tümör örnekleri çizgiyle bağlanır.
    Bu sayede hastalar arası varyasyon kontrol edilerek, doku tipinin
    gen ifadesi üzerindeki etkisi daha net görülür.
    
    Amaç: Eşleşmiş deneysel tasarımın avantajını görselleştirmek.
    """
    if "patient_id" not in metadata_df.columns:
        print("  ⚠ Hasta eşleştirme bilgisi yok, eşleşmiş grafik atlanıyor.")
        return
    
    print("  📈 Eşleşmiş örnekler grafiği oluşturuluyor...")
    
    genler = expression_df.index.tolist()
    n_gen = len(genler)
    fig, axes = plt.subplots(1, n_gen, figsize=(4 * n_gen, 5))
    
    if n_gen == 1:
        axes = [axes]
    
    for i, gen in enumerate(genler):
        ax = axes[i]
        
        # Eşleşmiş hasta verilerini topla
        hastalar = metadata_df["patient_id"].unique()
        
        for hasta in hastalar:
            hasta_veri = metadata_df[metadata_df["patient_id"] == hasta]
            
            normal_id = hasta_veri[hasta_veri["tissue_type"] == "Normal"]["sample_id"]
            tumor_id = hasta_veri[hasta_veri["tissue_type"] == "Tumor"]["sample_id"]
            
            if len(normal_id) > 0 and len(tumor_id) > 0:
                n_id = normal_id.iloc[0]
                t_id = tumor_id.iloc[0]
                
                if n_id in expression_df.columns and t_id in expression_df.columns:
                    n_val = float(expression_df.loc[gen, n_id])
                    t_val = float(expression_df.loc[gen, t_id])
                    
                    if not (np.isnan(n_val) or np.isnan(t_val)):
                        renk = RENKLER["Tumor"] if t_val > n_val else RENKLER["Normal"]
                        ax.plot([0, 1], [n_val, t_val], 'o-', color=renk,
                                alpha=0.4, markersize=5, linewidth=1)
        
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Normal", "Tümör"], fontsize=11)
        ax.set_title(gen, fontsize=13, fontweight='bold')
        if i == 0:
            ax.set_ylabel("Gen İfadesi (log2)", fontsize=11)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    fig.suptitle('Eşleşmiş Örneklerde Gen İfadesi Değişimi\n'
                 '(Her çizgi bir hasta)',
                 fontsize=14, fontweight='bold', y=1.03)
    
    plt.tight_layout()
    dosya_yolu = os.path.join(SEKIL_DIZINI, "05_eslesmis_ornekler.png")
    plt.savefig(dosya_yolu)
    plt.close()
    print(f"  ✓ Kaydedildi: {dosya_yolu}")


# =====================================================================
# ANA PROGRAM
# =====================================================================
if __name__ == "__main__":
    print("=" * 70)
    print("  🧬 Kanser Gen İfadesi Analizcisi - İstatistik & Görselleştirme")
    print("  📦 Veri Seti: GSE109169 (Meme Kanseri)")
    print("=" * 70)
    
    os.makedirs(SONUC_DIZINI, exist_ok=True)
    os.makedirs(SEKIL_DIZINI, exist_ok=True)
    
    # Veri yükle
    expression_df, metadata_df = veri_yukle()
    
    # Keşifsel analiz
    istatistikler = kesfedici_analiz(expression_df, metadata_df)
    
    # Normal vs Tümör karşılaştırması
    sonuc_df = normal_vs_tumor_karsilastirma(expression_df, metadata_df)
    
    # Görselleştirmeler
    print("\n" + "=" * 60)
    print("  🎨 GÖRSELLEŞTİRMELER")
    print("=" * 60 + "\n")
    
    cubuk_grafik_olustur(expression_df, metadata_df)
    isi_haritasi_olustur(expression_df, metadata_df)
    kutu_grafik_olustur(expression_df, metadata_df)
    korelasyon_haritasi_olustur(expression_df, metadata_df)
    eslesmis_grafik_olustur(expression_df, metadata_df)
    
    # Gen bilgileri özet tablosu
    print("\n" + "=" * 60)
    print("  🧬 GEN BİLGİLERİ ÖZETİ")
    print("=" * 60)
    
    for gen in expression_df.index:
        aciklama = GEN_ACIKLAMALARI.get(gen, "Bilgi yok")
        print(f"\n  {gen}:")
        print(f"    {aciklama}")
        
        satir = sonuc_df[sonuc_df["Gen"] == gen].iloc[0]
        if satir["T_Test_p"] < 0.05:
            yon = "artmış ↑" if satir["Log2_FoldChange"] > 0 else "azalmış ↓"
            print(f"    → Tümörde istatistiksel olarak anlamlı şekilde {yon} (p={satir['T_Test_p']:.4f})")
        else:
            print(f"    → Normal ve tümör arasında anlamlı fark bulunmadı (p={satir['T_Test_p']:.4f})")
    
    print("\n\n  ✅ Analiz tamamlandı!")
    print(f"  📁 Grafikler: {SEKIL_DIZINI}")
    print(f"  📁 Sonuçlar: {SONUC_DIZINI}")
    print("  → Sonraki adım: python 03_makine_ogrenimi.py")
    print("\n" + "=" * 70)
