import pandas as pd
import numpy as np
import time
import joblib
import warnings

# ChEMBL İstemcisi ve RDKit Modülleri
from chembl_webresource_client.new_client import new_client
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog('rdApp.*')
warnings.filterwarnings('ignore')

print("=" * 85)
print("   HEPARANASE (CHEMBL3921) GENİŞ KAPSAMLI SANAL TARAMA (HTVS) BORU HATTI")
print("=" * 85)

# 1. QSAR Modelini Yükleme
model_filename = "best_qsar_heparanase_model.pkl"
try:
    model = joblib.load(model_filename)
    print(f"\n[+] QSAR Modeli yüklendi: '{model_filename}'")
except Exception as e:
    print(f"[-] Hata: Model yüklenemedi! ({e})")
    exit()

# 2. Taranacak Geniş Kategori ve Arama Terimleri
categories = [
    {"name": "Flavonoidler & Polifenoller", "query": "flavonoid"},
    {"name": "Kalkon Türevleri", "query": "chalcone"},
    {"name": "Kumarin Yapıları", "query": "coumarin"},
    {"name": "Stilbenoidler & Kurkuminoidler", "query": "stilbene"},
    {"name": "İzoşinolin Alkaloidleri", "query": "alkaloid"},
    {"name": "Sülfonatlı & Sülfatlı Küçük Moleküller", "query": "sulfonate"},
    {"name": "Doğal Ürünler (Natural Products)", "query": "natural product"}
]

molecule_api = new_client.molecule
all_fetched_molecules = []

print("\n[+] ChEMBL Veritabanından Kimyasal Kütüphaneler Çekiliyor...")
print("-" * 85)

FETCH_LIMIT_PER_CATEGORY = 300

for cat in categories:
    print(f" > '{cat['name']}' taranıyor (Sorgu: '{cat['query']}')...")
    try:
        # ChEMBL istemci hatasını engellemek için güvenli search metodu kullanıldı
        results = molecule_api.search(cat['query'])[:FETCH_LIMIT_PER_CATEGORY]
        
        count = 0
        for item in results:
            structs = item.get('molecule_structures') or {}
            smiles = structs.get('canonical_smiles')
            chembl_id = item.get('molecule_chembl_id')
            name = item.get('pref_name') or chembl_id
            
            if smiles:
                all_fetched_molecules.append({
                    "Molekül Kodu": chembl_id,
                    "Molekül Adı": name,
                    "Kategori": cat['name'],
                    "SMILES": smiles
                })
                count += 1
        print(f"   --> {count} molekül havuza eklendi.")
        time.sleep(0.3)
    except Exception as e:
        print(f"   --> Sorgu sırasında uyarı: {e}")

df_raw = pd.DataFrame(all_fetched_molecules)

if df_raw.empty:
    print("[-] Hiçbir molekül çekilemedi. İnternet bağlantınızı kontrol edin.")
    exit()

# Yinelenen SMILES'ları Temizleme (Deduplication)
df_unique = df_raw.drop_duplicates(subset=['SMILES']).reset_index(drop=True)
print(f"\n[+] Toplam Çekilen: {len(df_raw)} | Tekilleştirilmiş Molekül Sayısı: {len(df_unique)}")

# 3. Morgan Fingerprint Vektörlerini Hesaplama (Radius=2, 1024 Bit)
print("\n[+] RDKit ile 1024-bit Morgan Fingerprint Vektörleri Üretiliyor...")
mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)

X = []
valid_indices = []

for idx, row in df_unique.iterrows():
    mol = Chem.MolFromSmiles(row['SMILES'])
    if mol:
        fp = mfpgen.GetFingerprint(mol)
        X.append(list(fp))
        valid_indices.append(idx)

X = np.array(X)
df_valid = df_unique.loc[valid_indices].copy()

# 4. QSAR Modeli ile Toplu Activity Tahmini
print(f"[+] {len(X)} molekül için Heparanase inhibisyon aktivitesi tahmin ediliyor...")
predictions = model.predict(X)

df_valid['Tahmini pIC50'] = np.round(predictions, 4)
df_valid['Tahmini IC50 (nM)'] = np.round(10**(-df_valid['Tahmini pIC50']) * 1e9, 2)

# Değerleri En Yüksek Aktiviteden En Düşüğe Sıralama
df_results = df_valid.sort_values(by='Tahmini pIC50', ascending=False).reset_index(drop=True)
df_results.insert(0, "Sıra", df_results.index + 1)

# 5. Sonuçları Kaydetme ve Şampiyonları Listeleme
output_file = "massive_heparanase_hits.csv"
df_results.to_csv(output_file, index=False)

print("\n" + "=" * 85)
print(f" SANAL TARAMA TAMAMLANDI! TÜM SONUÇLAR KAYDEDİLDİ: '{output_file}'")
print("=" * 85)

print("\n GENİŞ TARAMADA ÖNE ÇIKAN İLK 15 LİDER MOLEKÜL (TOP HITS):")
display_cols = ["Sıra", "Molekül Kodu", "Molekül Adı", "Kategori", "Tahmini pIC50", "Tahmini IC50 (nM)"]
print(df_results[display_cols].head(15).to_string(index=False))
print("-" * 85)