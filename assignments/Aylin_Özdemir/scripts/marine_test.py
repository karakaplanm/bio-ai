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

# 2. Denizel Polisakkaritlerin Temsili Alt Birimleri (Monomer / Dimer SMILES Yapıları)
marine_compounds = [
    {
        "Molekül Adı": "Fucoidan (L-Fucose 4-sulfate monomer)",
        "Grup": "Fucoidan",
        "SMILES": "C[C@H]1[C@H]([C@H]([C@@H]([C@@H](O1)O)O)OS(=O)(=O)O)O"
    },
    {
        "Molekül Adı": "Fucoidan (L-Fucose 2,4-disulfate monomer)",
        "Grup": "Fucoidan",
        "SMILES": "C[C@H]1[C@H]([C@H]([C@@H]([C@@H](O1)OS(=O)(=O)O)O)OS(=O)(=O)O)O"
    },
    {
        "Molekül Adı": "Laminarin (Laminaribiose - β-1,3-Glucan Dimer)",
        "Grup": "Laminarin",
        "SMILES": "C([C@@H]1[C@H]([C@@H]([C@H]([C@H](O1)O[C@@H]2[C@H](O[C@H]([C@@H]([C@H]2O)O)O)CO)O)O)O)O"
    },
    {
        "Molekül Adı": "Sulfated Laminarin Dimer",
        "Grup": "Laminarin",
        "SMILES": "C([C@@H]1[C@H]([C@@H]([C@H]([C@H](O1)O[C@@H]2[C@H](O[C@H]([C@@H]([C@H]2OS(=O)(=O)O)O)O)COS(=O)(=O)O)O)O)OS(=O)(=O)O"
    },
    {
        "Molekül Adı": "Kappa-Carrageenan Disaccharide Unit",
        "Grup": "Carrageenan",
        "SMILES": "C1[C@@H]2[C@H]([C@@H](O1)[C@H](O2)O[C@@H]3[C@H]([C@H]([C@@H]([C@H](O3)CO)OS(=O)(=O)O)O)O)O"
    }
]

df = pd.DataFrame(marine_compounds)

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
        print(f"Hata: {row['Molekül Adı']} yapısı RDKit tarafından okunamadı!")

X = np.array(X)

# 4. QSAR Modeli ile Aktivite Tahmini
predictions = model.predict(X)

# 5. Sonuçları Dönüştürme ve Sıralama
df_results = df.loc[valid_indices].copy()
df_results["Tahmini pIC50"] = np.round(predictions, 4)

# pIC50 değerini nM cinsinden IC50 derişimine çevirme: IC50 = 10^(-pIC50) * 1e9
df_results["Tahmini IC50 (nM)"] = np.round(10**(-df_results["Tahmini pIC50"]) * 1e9, 2)

# En yüksek pIC50 değerine göre sıralama
df_results = df_results.sort_values(by="Tahmini pIC50", ascending=False)

print("\n" + "="*78)
print(" DENİZEL POLİSAKKARİT BİRİMLERİNİN HEPARANASE QSAR TAHMİN SONUÇLARI")
print("="*78)
print(df_results[["Molekül Adı", "Tahmini pIC50", "Tahmini IC50 (nM)"]].to_string(index=False))
print("-" * 78)

# CSV Olarak Kaydetme
output_csv = "marine_polysaccharides_predictions.csv"
df_results.to_csv(output_csv, index=False)
print(f"Sonuçlar çalışma dizininize kaydedildi: '{output_csv}'\n")