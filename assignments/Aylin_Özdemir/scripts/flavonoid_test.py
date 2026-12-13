import joblib
import numpy as np
import pandas as pd
import urllib.request
import json
import warnings

# RDKit ve Uyarı Engelleme Modülleri
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

# 1. RDKit ve Python Uyarılarını Tamamen Kapat
RDLogger.DisableLog('rdApp.*')
warnings.filterwarnings('ignore')

# 2. Eğitilen Modeli Yükle
model_path = "best_qsar_heparanase_model.pkl"

try:
    model = joblib.load(model_path)
    print("QSAR modeli başarıyla yüklendi.")
except Exception as e:
    print(f"Model yüklenirken hata oluştu! '{model_path}' dosyasının aynı klasörde olduğundan emin olun: {e}")
    exit()

# 3. Morgan Fingerprint Oluşturucu (Radius=2, 1024 Bit)
mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)

# 4. Doğrulanmış Besinsel Aktif Bileşikler ve SMILES Kodları (İnternetsiz/Hatasız Çalışır)
flavonoids = {
    "Quercetin": "O=C1C(O)=C(c2ccc(O)c(O)c2)OC3=CC(O)=CC(O)=C13",
    "Fisetin": "O=C1C(O)=C(c2ccc(O)c(O)c2)OC3=CC(O)=CC=C13",
    "Epigallocatechin gallate": "O=C(Oc1cc(O)cc(O)c1O)C2Cc3c(O)cc(O)cc3OC2c4cc(O)c(O)c(O)c4",
    "Resveratrol": "Oc1ccc(/C=C/c2cc(O)cc(O)c2)cc1",
    "Kaempferol": "O=C1C(O)=C(c2ccc(O)cc2)OC3=CC(O)=CC(O)=C13",
    "Luteolin": "O=C1C=C(c2ccc(O)c(O)c2)OC3=CC(O)=CC(O)=C13",
    "Genistein": "O=C1C=C(Oc2cc(O)cc(O)c12)c3ccc(O)cc3",
    "Curcumin": "O=C(\\C=C\\c1ccc(O)c(OC)c1)CC(=O)\\C=C\\c2ccc(O)c(OC)c2",
    "Myricetin": "O=C1C(O)=C(c2cc(O)c(O)c(O)c2)OC3=CC(O)=CC(O)=C13",
    "Apigenin": "O=C1C=C(c2ccc(O)cc2)OC3=CC(O)=CC(O)=C13",
    "Baicalein": "O=C1C=C(c2ccccc2)OC3=C1C(O)=C(O)C(O)=C3",
    "Hesperetin": "O=C1CC(c2ccc(O)c(OC)c2)Oc3cc(O)cc(O)c13"
}

print("Flavonoid yapılarının Heparanase inhibisyon değerleri hesaplanıyor...\n")

results = []

# PubChem Yedek Fonksiyonu (Eğer listede olmayan yeni bir molekül yazılırsa devreye girer)
def fetch_smiles_from_pubchem(name):
    try:
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{urllib.parse.quote(name)}/property/CanonicalSMILES,IsomericSMILES/JSON"
        req = urllib.request.urlopen(url, timeout=5)
        data = json.loads(req.read().decode('utf-8'))
        props = data['PropertyTable']['Properties'][0]
        return props.get('CanonicalSMILES') or props.get('IsomericSMILES')
    except:
        return None

# 5. Hesaplama Döngüsü
for name, smiles in flavonoids.items():
    if not smiles:
        smiles = fetch_smiles_from_pubchem(name)
        
    if smiles:
        mol = Chem.MolFromSmiles(smiles)
        if mol:
            fp = mfpgen.GetFingerprint(mol)
            X = np.array([list(fp)])
            
            pIC50_pred = model.predict(X)[0]
            ic50_nM = (10 ** (-pIC50_pred)) * 1e9
            ic50_uM = ic50_nM / 1000
            
            results.append({
                "Bileşik Adı": name,
                "Tahmini pIC50": round(float(pIC50_pred), 3),
                "Tahmini IC50 (µM)": round(float(ic50_uM), 2),
                "SMILES": smiles
            })

# 6. Tablo Oluşturma ve Kontrol
if results:
    df_res = pd.DataFrame(results)
    df_res = df_res.sort_values(by="Tahmini pIC50", ascending=False).reset_index(drop=True)

    print("="*65)
    print("     FLAVONOİD / BESİNSEL BİLEŞİKLERİN HEPARANASE İNHİBİSYON TAHMİNLERİ")
    print("="*65)
    print(df_res[["Bileşik Adı", "Tahmini pIC50", "Tahmini IC50 (µM)"]].to_string(index=False))
    print("="*65)

    output_csv = "flavonoid_heparanase_predictions.csv"
    df_res.to_csv(output_csv, index=False)
    print(f"\nSonuçlar '{output_csv}' dosyasına başarıyla kaydedildi.")
else:
    print("Hiçbir molekül işlenemedi. Lütfen SMILES dizilimlerini kontrol edin.")