import joblib
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

# 1. Kaydedilen En İyi QSAR Modelini Yükleme
model_filename = "best_qsar_heparanase_model.pkl"
try:
    model = joblib.load(model_filename)
    print(f"Model başarıyla yüklendi: '{model_filename}'")
except Exception as e:
    print(f"Model yüklenirken hata oluştu: {e}")
    exit()

# 2. Alternatif Molekül Sınıfları ve Temsili SMILES Kodları
alternative_compounds = [
    # --- KALKONLAR (Chalcones) ---
    {
        "Molekül Adı": "Chalcone (Iskelet)",
        "Grup": "Kalkonlar",
        "SMILES": "O=C(C=Cc1ccccc1)c2ccccc2"
    },
    {
        "Molekül Adı": "Isoliquiritigenin",
        "Grup": "Kalkonlar",
        "SMILES": "O=C(C=Cc1ccc(O)cc1)c2ccc(O)cc2O"
    },
    {
        "Molekül Adı": "Licochalcone A",
        "Grup": "Kalkonlar",
        "SMILES": "CC(C)=CCc1ccc(O)c(C(=O)C=Cc2ccc(O)c(OC)c2)c1"
    },

    # --- STİLBENOİDLER VE KURKUMİNOİDLER ---
    {
        "Molekül Adı": "Resveratrol",
        "Grup": "Stilbenoid / Kurkuminoid",
        "SMILES": "Oc1ccc(C=Cc2cc(O)cc(O)c2)cc1"
    },
    {
        "Molekül Adı": "Piceatannol",
        "Grup": "Stilbenoid / Kurkuminoid",
        "SMILES": "Oc1ccc(C=Cc2cc(O)cc(O)c2)c(O)c1"
    },
    {
        "Molekül Adı": "Curcumin",
        "Grup": "Stilbenoid / Kurkuminoid",
        "SMILES": "O=C(C=Cc1ccc(O)c(OC)c1)CC(=O)C=Cc2ccc(O)c(OC)c2"
    },

    # --- SÜLFONATLI / SÜLFATLI KÜÇÜK MOLEKÜLLER ---
    {
        "Molekül Adı": "Naphthalene-1,3,6-trisulfonic acid",
        "Grup": "Sülfonatlı Yapılar",
        "SMILES": "O=S(=O)(O)c1cc2cc(S(=O)(=O)O)cc(S(=O)(=O)O)c2cc1"
    },
    {
        "Molekül Adı": "4-Amino-5-hydroxynaphthalene-2,7-disulfonic acid",
        "Grup": "Sülfonatlı Yapılar",
        "SMILES": "Nc1cc(S(=O)(=O)O)cc2cc(S(=O)(=O)O)cc(O)c12"
    },

    # --- KUMARİNLER (Coumarins) ---
    {
        "Molekül Adı": "Coumarin (Iskelet)",
        "Grup": "Kumarinler",
        "SMILES": "O=C1C=Cc2ccccc2O1"
    },
    {
        "Molekül Adı": "Umbelliferone (7-hydroxycoumarin)",
        "Grup": "Kumarinler",
        "SMILES": "O=C1C=Cc2ccc(O)cc2O1"
    },
    {
        "Molekül Adı": "Esculetin (6,7-dihydroxycoumarin)",
        "Grup": "Kumarinler",
        "SMILES": "O=C1C=Cc2cc(O)c(O)cc2O1"
    },

    # --- İZOŞİNOLİN ALKALOİDLERİ ---
    {
        "Molekül Adı": "Berberine (Neutral Derivative)",
        "Grup": "İzoşinolin Alkaloidleri",
        "SMILES": "COc1ccc2c(c1OC)CN3CCc4cc5OCOc5cc4C3C2"
    },
    {
        "Molekül Adı": "Palmatine (Neutral Derivative)",
        "Grup": "İzoşinolin Alkaloidleri",
        "SMILES": "COc1ccc2c(c1OC)CN3CCc4cc(OC)c(OC)cc4C3C2"
    }
]

df = pd.DataFrame(alternative_compounds)

# 3. Morgan Fingerprint Vektörlerini Hesaplama (Radius=2, 1024 Bit)
mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)

X = []
valid_indices = []

for idx, row in df.iterrows():
    mol = Chem.MolFromSmiles(row["SMILES"])
    if mol:
        fp = mfpgen.GetFingerprint(mol)
        X.append(list(fp))
        valid_indices.append(idx)
    else:
        print(f"Uyarı: {row['Molekül Adı']} yapısı okunamadı!")

X = np.array(X)

# 4. QSAR Modeli ile Tahmin
predictions = model.predict(X)

# 5. Sonuçları Tablolaştırma
df_results = df.loc[valid_indices].copy()
df_results["Tahmini pIC50"] = np.round(predictions, 4)
df_results["Tahmini IC50 (nM)"] = np.round(10**(-df_results["Tahmini pIC50"]) * 1e9, 2)

# En yüksek pIC50 değerine göre sıralama
df_results = df_results.sort_values(by="Tahmini pIC50", ascending=False)

print("\n" + "="*85)
print(" ALTERNATİF MOLEKÜL SINIFLARININ HEPARANASE QSAR TAHMİN SONUÇLARI")
print("="*85)
print(df_results[["Molekül Adı", "Grup", "Tahmini pIC50", "Tahmini IC50 (nM)"]].to_string(index=False))
print("-" * 85)

# CSV Kaydetme
output_csv = "alternative_compounds_predictions.csv"
df_results.to_csv(output_csv, index=False)
print(f"\nSonuçlar kaydedildi: '{output_csv}'\n")