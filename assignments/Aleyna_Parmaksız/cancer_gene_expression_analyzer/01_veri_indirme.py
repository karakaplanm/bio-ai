#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
Adım 1: GSE109169 Veri Setini İndirme ve Hazırlama
=============================================================================

Bu betik, NCBI GEO veritabanından GSE109169 veri setini indirir ve analiz
için uygun formata dönüştürür.

Veri Seti Bilgileri:
- GEO Accession: GSE109169
- Başlık: "Expression data from breast cancer tissues and adjacent normal tissues"
- Platform: Affymetrix Human Exon 1.0 ST Array (GPL5175)
- Örnekler: 25 eşleşmiş çift (25 normal + 25 tümör = 50 örnek)
- Organizma: Homo sapiens

Eğer otomatik indirme başarısız olursa, betik size manuel indirme
talimatlarını gösterecektir.
=============================================================================
"""

import os
import sys
import pandas as pd
import numpy as np

# =====================================================================
# AYARLAR
# =====================================================================
# Proje dizinleri
PROJE_DIZINI = os.path.dirname(os.path.abspath(__file__))
VERI_DIZINI = os.path.join(PROJE_DIZINI, "data")
SONUC_DIZINI = os.path.join(PROJE_DIZINI, "results")

# İlgilendiğimiz genler
HEDEF_GENLER = ["TP53", "BRCA1", "ERBB2", "MKI67", "ESR1"]

# GEO veri seti
GEO_ID = "GSE109169"


def dizinleri_olustur():
    """Gerekli dizinleri oluşturur."""
    for dizin in [VERI_DIZINI, SONUC_DIZINI]:
        os.makedirs(dizin, exist_ok=True)
        print(f"  ✓ Dizin hazır: {dizin}")


def geo_verisi_indir():
    """
    GEOparse kütüphanesi ile GSE109169 veri setini indirir.
    
    GEOparse, NCBI GEO veritabanından veri indirmek için kullanılan
    bir Python kütüphanesidir. SOFT formatındaki dosyaları otomatik
    olarak indirir ve ayrıştırır (parse eder).
    
    Returns:
        gse: GEOparse GSE nesnesi veya None (başarısız olursa)
    """
    try:
        import GEOparse
        print(f"\n📥 {GEO_ID} veri seti indiriliyor...")
        print("   (Bu işlem birkaç dakika sürebilir)\n")
        
        # Veriyi indir - GEOparse otomatik olarak NCBI'dan çeker
        gse = GEOparse.get_GEO(geo=GEO_ID, destdir=VERI_DIZINI, silent=True)
        print(f"  ✓ {GEO_ID} başarıyla indirildi!")
        return gse
        
    except ImportError:
        print("  ⚠ GEOparse kütüphanesi bulunamadı.")
        print("    Yüklemek için: pip install GEOparse")
        return None
    except Exception as e:
        print(f"  ⚠ İndirme hatası: {e}")
        return None


def gse_verisi_isle(gse):
    """
    İndirilen GSE verisini işler ve CSV formatında kaydeder.
    
    Bu fonksiyon:
    1. Her örneğin metadata bilgisini (normal/tümör, hasta ID) çıkarır
    2. Gen ifadesi (expression) matrisini oluşturur
    3. Hedef genleri filtreler
    4. Sonuçları CSV dosyalarına kaydeder
    
    Args:
        gse: GEOparse GSE nesnesi
    
    Returns:
        tuple: (expression_df, metadata_df) veya (None, None)
    """
    print("\n🔧 Veri işleniyor...\n")
    
    # -------------------------------------------------------------------
    # Adım 1: Metadata (örnek bilgileri) çıkarma
    # -------------------------------------------------------------------
    # Her GSM örneği için hasta ID ve doku tipi bilgisini çıkarıyoruz
    metadata_listesi = []
    
    for gsm_ad, gsm in gse.gsms.items():
        # GEO metadata'sındaki characteristics alanlarını oku
        ozellikler = gsm.metadata.get("characteristics_ch1", [])
        
        # Doku tipi ve hasta bilgisini bul
        doku_tipi = "bilinmiyor"
        hasta_id = "bilinmiyor"
        
        for ozellik in ozellikler:
            ozellik_kucuk = ozellik.lower()
            if "tissue" in ozellik_kucuk or "type" in ozellik_kucuk:
                if "tumor" in ozellik_kucuk or "cancer" in ozellik_kucuk or "tumour" in ozellik_kucuk:
                    doku_tipi = "Tumor"
                elif "normal" in ozellik_kucuk or "adjacent" in ozellik_kucuk:
                    doku_tipi = "Normal"
                else:
                    # Değeri doğrudan al
                    doku_tipi = ozellik.split(":")[-1].strip()
            if "patient" in ozellik_kucuk or "pair" in ozellik_kucuk or "id" in ozellik_kucuk:
                hasta_id = ozellik.split(":")[-1].strip()
        
        # Başlıktan doku tipini çıkarmayı dene (yedek yöntem)
        baslik = gsm.metadata.get("title", [""])[0].lower()
        if doku_tipi == "bilinmiyor":
            if "tumor" in baslik or "cancer" in baslik or "tumour" in baslik:
                doku_tipi = "Tumor"
            elif "normal" in baslik or "adjacent" in baslik:
                doku_tipi = "Normal"
        
        # Hasta ID'yi başlıktan çıkarmayı dene
        if hasta_id == "bilinmiyor":
            # Genellikle başlıkta bir numara bulunur
            import re
            sayilar = re.findall(r'\d+', baslik)
            if sayilar:
                hasta_id = f"P{sayilar[0]}"
        
        metadata_listesi.append({
            "sample_id": gsm_ad,
            "title": gsm.metadata.get("title", [""])[0],
            "tissue_type": doku_tipi,
            "patient_id": hasta_id
        })
    
    metadata_df = pd.DataFrame(metadata_listesi)
    print(f"  ✓ {len(metadata_df)} örnek bulundu")
    print(f"    - Normal: {(metadata_df['tissue_type'] == 'Normal').sum()}")
    print(f"    - Tümör:  {(metadata_df['tissue_type'] == 'Tumor').sum()}")
    
    # -------------------------------------------------------------------
    # Adım 2: Gen ifadesi matrisini oluşturma
    # -------------------------------------------------------------------
    print("\n  📊 Gen ifadesi matrisi oluşturuluyor...")
    
    # Her GSM örneğinin gen ifadesi tablosunu birleştir
    expression_frames = {}
    
    for gsm_ad, gsm in gse.gsms.items():
        tablo = gsm.table
        if tablo is not None and len(tablo) > 0:
            # ID_REF sütunu gen/prob ID'sini içerir
            # VALUE sütunu ifade değerini içerir
            if "VALUE" in tablo.columns and "ID_REF" in tablo.columns:
                expression_frames[gsm_ad] = tablo.set_index("ID_REF")["VALUE"]
    
    if not expression_frames:
        print("  ⚠ Gen ifadesi verileri bulunamadı.")
        print("    Platform tablosu kontrol ediliyor...")
        
        # Alternatif: pivot tablo üzerinden dene
        # Bazı GEO veri setlerinde veriler farklı formatta olabilir
        return None, metadata_df
    
    # Tüm örnekleri birleştir (sütunlar: örnekler, satırlar: genler/problar)
    expression_df = pd.DataFrame(expression_frames)
    expression_df = expression_df.apply(pd.to_numeric, errors='coerce')
    print(f"  ✓ Matris boyutu: {expression_df.shape[0]} gen/prob x {expression_df.shape[1]} örnek")
    
    # -------------------------------------------------------------------
    # Adım 3: Prob ID → Gen Sembolü eşleştirmesi
    # -------------------------------------------------------------------
    print("\n  🧬 Prob ID'leri gen sembollerine eşleştiriliyor...")
    
    # Platform anotasyon tablosunu al
    platform_id = list(gse.gpls.keys())[0] if gse.gpls else None
    
    gen_eslesme = None
    if platform_id and gse.gpls[platform_id].table is not None:
        platform_tablo = gse.gpls[platform_id].table
        
        # Gen sembolü sütununu bul
        olasi_sutunlar = ["Gene Symbol", "gene_assignment", "GENE_SYMBOL",
                          "Symbol", "gene_symbol", "SPOT_ID"]
        
        gen_sutunu = None
        for sutun in olasi_sutunlar:
            if sutun in platform_tablo.columns:
                gen_sutunu = sutun
                break
        
        if gen_sutunu:
            gen_eslesme = platform_tablo[["ID", gen_sutunu]].copy()
            gen_eslesme.columns = ["probe_id", "gene_symbol"]
            
            # gene_assignment formatı farklı olabilir (örn: "NM_xxx // TP53 // ...")
            if gen_sutunu == "gene_assignment":
                def gen_cikart(deger):
                    if pd.isna(deger) or deger == "---":
                        return None
                    parcalar = str(deger).split("//")
                    if len(parcalar) >= 2:
                        return parcalar[1].strip()
                    return None
                gen_eslesme["gene_symbol"] = gen_eslesme["gene_symbol"].apply(gen_cikart)
            
            gen_eslesme = gen_eslesme.dropna(subset=["gene_symbol"])
            gen_eslesme = gen_eslesme[gen_eslesme["gene_symbol"] != "---"]
            print(f"  ✓ {len(gen_eslesme)} prob-gen eşleştirmesi bulundu")
    
    # -------------------------------------------------------------------
    # Adım 4: Hedef genleri filtrele
    # -------------------------------------------------------------------
    print(f"\n  🎯 Hedef genler filtreleniyor: {HEDEF_GENLER}")
    
    if gen_eslesme is not None:
        # Hedef genlere ait probları bul
        hedef_problar = gen_eslesme[
            gen_eslesme["gene_symbol"].isin(HEDEF_GENLER)
        ]
        
        if len(hedef_problar) > 0:
            print(f"  ✓ {len(hedef_problar)} prob bulundu:")
            for gen in HEDEF_GENLER:
                prob_sayisi = (hedef_problar["gene_symbol"] == gen).sum()
                print(f"    - {gen}: {prob_sayisi} prob")
            
            # Her gen için birden fazla prob varsa, ortalamalarını al
            hedef_expression = expression_df.loc[
                expression_df.index.isin(hedef_problar["probe_id"])
            ].copy()
            
            # Prob ID'leri gen sembollerine dönüştür
            prob_gen_map = hedef_problar.set_index("probe_id")["gene_symbol"]
            hedef_expression.index = hedef_expression.index.map(
                lambda x: prob_gen_map.get(x, x)
            )
            
            # Aynı gene ait probları ortala
            hedef_expression = hedef_expression.groupby(hedef_expression.index).mean()
            
        else:
            print("  ⚠ Hedef genler için prob bulunamadı!")
            hedef_expression = expression_df
    else:
        print("  ⚠ Gen eşleştirme tablosu bulunamadı, tüm problar korunuyor")
        hedef_expression = expression_df
    
    return hedef_expression, metadata_df


def csv_olarak_kaydet(expression_df, metadata_df):
    """
    İşlenmiş verileri CSV dosyalarına kaydeder.
    
    İki dosya oluşturur:
    1. gene_expression.csv: Gen ifadesi matrisi (satırlar: genler, sütunlar: örnekler)
    2. sample_metadata.csv: Örnek bilgileri (sample_id, tissue_type, patient_id)
    
    Args:
        expression_df: Gen ifadesi DataFrame
        metadata_df: Metadata DataFrame
    """
    print("\n💾 Veriler CSV olarak kaydediliyor...\n")
    
    if expression_df is not None:
        exp_dosya = os.path.join(VERI_DIZINI, "gene_expression.csv")
        expression_df.to_csv(exp_dosya)
        print(f"  ✓ Gen ifadesi verisi: {exp_dosya}")
        print(f"    Boyut: {expression_df.shape}")
    
    if metadata_df is not None:
        meta_dosya = os.path.join(VERI_DIZINI, "sample_metadata.csv")
        metadata_df.to_csv(meta_dosya, index=False)
        print(f"  ✓ Metadata: {meta_dosya}")
        print(f"    Örnek sayısı: {len(metadata_df)}")


def manuel_indirme_talimatlari():
    """
    Otomatik indirme başarısız olduğunda manuel indirme talimatlarını gösterir
    ve beklenen CSV formatını açıklar.
    """
    print("""
╔══════════════════════════════════════════════════════════════════════╗
║                    MANUEL VERİ İNDİRME TALİMATLARI                  ║
╚══════════════════════════════════════════════════════════════════════╝

Otomatik indirme başarısız oldu. Lütfen aşağıdaki adımları izleyin:

📋 ADIM 1: GEO web sitesinden veri indirin
   
   1. Şu URL'yi tarayıcınızda açın:
      https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE109169
   
   2. Sayfanın altındaki "Download family" bölümünden:
      - "Series Matrix File(s)" linkine tıklayın
      - GSE109169_series_matrix.txt.gz dosyasını indirin
   
   3. İndirilen dosyayı şu dizine koyun:
      {veri_dizini}

📋 ADIM 2: Alternatif olarak, aşağıdaki CSV formatında dosya oluşturun

   ➤ Dosya 1: data/gene_expression.csv
   
   gene_symbol,GSM2941352,GSM2941353,GSM2941354,...
   TP53,8.45,7.23,9.12,...
   BRCA1,6.78,5.90,7.34,...
   ERBB2,10.23,4.56,11.89,...
   MKI67,3.45,2.12,8.76,...
   ESR1,9.87,10.23,3.45,...
   
   - İlk sütun: Gen sembolü (gene_symbol)
   - Diğer sütunlar: Her örneğin gen ifadesi değerleri (log2 ölçeğinde)
   - Sütun başlıkları: GEO örnek ID'leri (GSM...)
   
   ➤ Dosya 2: data/sample_metadata.csv
   
   sample_id,title,tissue_type,patient_id
   GSM2941352,Normal_1,Normal,P1
   GSM2941353,Tumor_1,Tumor,P1
   GSM2941354,Normal_2,Normal,P2
   GSM2941355,Tumor_2,Tumor,P2
   ...
   
   - sample_id: GEO örnek ID'si (gene_expression.csv sütunlarıyla eşleşmeli)
   - title: Örnek başlığı
   - tissue_type: "Normal" veya "Tumor" (büyük/küçük harf duyarlı!)
   - patient_id: Hasta ID'si (eşleşmiş örnekler aynı ID'yi paylaşır)

⚠️ ÖNEMLİ NOTLAR:
   - tissue_type sütunu tam olarak "Normal" veya "Tumor" değerlerini içermelidir
   - Eşleşmiş örneklerin (aynı hastadan normal ve tümör) aynı patient_id'yi
     paylaşması gerekir (çapraz doğrulama için kritik!)
   - Gen ifadesi değerleri sayısal olmalıdır (log2 dönüşümlü tercih edilir)
""".format(veri_dizini=VERI_DIZINI))
    
    # Örnek şablon dosyası oluştur
    ornek_meta = pd.DataFrame({
        "sample_id": [f"GSM_Normal_{i}" for i in range(1, 26)] + 
                     [f"GSM_Tumor_{i}" for i in range(1, 26)],
        "title": [f"Normal tissue sample {i}" for i in range(1, 26)] +
                 [f"Tumor tissue sample {i}" for i in range(1, 26)],
        "tissue_type": ["Normal"] * 25 + ["Tumor"] * 25,
        "patient_id": [f"P{i}" for i in range(1, 26)] * 2
    })
    
    sablon_dosya = os.path.join(VERI_DIZINI, "sample_metadata_TEMPLATE.csv")
    ornek_meta.to_csv(sablon_dosya, index=False)
    print(f"  📄 Şablon metadata dosyası oluşturuldu: {sablon_dosya}")
    print("     Bu dosyayı düzenleyerek gerçek GEO örnek ID'lerini girebilirsiniz.\n")


# =====================================================================
# ANA PROGRAM
# =====================================================================
if __name__ == "__main__":
    print("=" * 70)
    print("  🧬 Kanser Gen İfadesi Analizcisi - Veri İndirme")
    print("  📦 Veri Seti: GSE109169 (Meme Kanseri Gen İfadesi)")
    print("=" * 70)
    
    # Dizinleri oluştur
    print("\n📁 Proje dizinleri hazırlanıyor...\n")
    dizinleri_olustur()
    
    # Daha önce indirilmiş veri var mı kontrol et
    exp_dosya = os.path.join(VERI_DIZINI, "gene_expression.csv")
    meta_dosya = os.path.join(VERI_DIZINI, "sample_metadata.csv")
    
    if os.path.exists(exp_dosya) and os.path.exists(meta_dosya):
        print(f"\n  ✅ Veri dosyaları zaten mevcut!")
        print(f"     - {exp_dosya}")
        print(f"     - {meta_dosya}")
        print("\n  Yeniden indirmek istiyorsanız bu dosyaları silin ve tekrar çalıştırın.")
        sys.exit(0)
    
    # GEO'dan indirmeyi dene
    gse = geo_verisi_indir()
    
    if gse is not None:
        # Veriyi işle
        expression_df, metadata_df = gse_verisi_isle(gse)
        
        if expression_df is not None:
            csv_olarak_kaydet(expression_df, metadata_df)
            print("\n  ✅ Veri başarıyla indirildi ve işlendi!")
            print("  → Sonraki adım: python 02_analiz.py")
        else:
            print("\n  ⚠ Gen ifadesi verileri tam olarak işlenemedi.")
            csv_olarak_kaydet(None, metadata_df)
            manuel_indirme_talimatlari()
    else:
        manuel_indirme_talimatlari()
    
    print("\n" + "=" * 70)
