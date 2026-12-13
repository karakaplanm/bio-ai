import os
import pandas as pd

# Birleştirilecek CSV dosyalarının listesi
csv_files = [
    "flavonoid_heparanase_predictions.csv",
    "marine_polysaccharides_predictions.csv",
    "alternative_compounds_predictions.csv"
]

dfs = []

for file in csv_files:
    if os.path.exists(file):
        df = pd.read_csv(file)
        
        # Eğer 'Grup' sütunu ilk flavonoid dosyasında yoksa otomatik ekle
        if "Grup" not in df.columns:
            df["Grup"] = "Flavonoidler"
            
        dfs.append(df)
        print(f"Yüklendi: {file} ({len(df)} molekül)")
    else:
        print(f"Uyarı: '{file}' dizinde bulunamadı, atlanıyor.")

if dfs:
    # Tüm veri çerçevelerini birleştirme
    master_df = pd.concat(dfs, ignore_index=True)

    # Tahmini pIC50 değerine göre büyükten küçüğe sıralama
    master_df = master_df.sort_values(by="Tahmini pIC50", ascending=False).reset_index(drop=True)

    # Sıralama (Sıra No) sütunu ekleme
    master_df.insert(0, "Sıra", master_df.index + 1)

    # Master CSV olarak kaydetme
    output_file = "all_heparanase_predictions_master.csv"
    master_df.to_csv(output_file, index=False)

    print("\n" + "="*85)
    print(f" TÜM PREDICTIONS BAŞARIYLA BİRLEŞTİRİLDİ: '{output_file}'")
    print("="*85)
    
    # Ekran çıktısında ilk 10 şampiyon molekülü gösterme
    display_cols = [col for col in ["Sıra", "Molekül Adı", "Grup", "Tahmini pIC50", "Tahmini IC50 (nM)"] if col in master_df.columns]
    print("\n EN YÜKSEK POTANSİYELLİ İLK 10 MOLEKÜL ADAYI:")
    print(master_df[display_cols].head(10).to_string(index=False))
    print("-" * 85)
else:
    print("Birleştirilecek hiçbir CSV dosyası bulunamadı!")