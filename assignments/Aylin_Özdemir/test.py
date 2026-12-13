import pandas as pd
import numpy as np
import time
import joblib
import warnings

# ChEMBL İstemcisi
from chembl_webresource_client.new_client import new_client

# RDKit ve Uyarı Engelleme Modülleri
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog('rdApp.*')
warnings.filterwarnings('ignore')

# Scikit-learn ve Makine Öğrenmesi Modelleri
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.cross_decomposition import PLSRegression
from sklearn.neural_network import MLPRegressor

print("=" * 70)
print("   HEPARANASE (CHEMBL3921) QSAR MODEL EĞİTİM BORU HATTI")
print("=" * 70)

# 1. ChEMBL Sunucusundan 150'lik Paketler Halinde Veri Çekme (Max 2000)
activity = new_client.activity
res = activity.filter(
    target_chembl_id="CHEMBL3921", 
    standard_type__in=["IC50", "Ki", "Kd"]
)

raw_count = len(res)
target_limit = min(raw_count, 2000)

print(f"\nChEMBL veritabanında toplam {raw_count} kayıt bulundu.")
print(f"İndirilecek hedef kayıt sayısı: {target_limit}")
print("Veriler 150'lik paketler halinde çekiliyor...\n")

all_data = []
batch_size = 150

for start in range(0, target_limit, batch_size):
    end = min(start + batch_size, target_limit)
    print(f" > İndiriliyor: Kayıt {start+1} - {end} / {target_limit}...")
    batch = res[start:end]
    all_data.extend(batch)
    time.sleep(0.8)  # Sunucu kilitlenmesini önlemek için bekleme

df = pd.DataFrame(all_data)

if df.empty:
    print("Veri çekme işlemi başarısız oldu!")
    exit()

print(f"\nToplam {len(df)} ham kayıt çekildi. Temizleme ve dönüşüm başlıyor...")

# 2. Veri Temizleme ve pIC50 Dönüşümü
df = df[['molecule_chembl_id', 'canonical_smiles', 'standard_type', 'standard_value']]
df = df.dropna()
df['standard_value'] = pd.to_numeric(df['standard_value'], errors='coerce')
df = df[df['standard_value'] > 0]

# Çoklu deneysel verilerin medyanını alma (Tekilleştirme)
df = df.groupby(['molecule_chembl_id', 'canonical_smiles']).agg({
    'standard_value': 'median'
}).reset_index()

# pIC50 hesaplama: pIC50 = -log10(IC50 * 10^-9)
df['pActivity'] = -np.log10(df['standard_value'] * 1e-9)

print(f"Temizlenmiş ve tekilleştirilmiş molekül sayısı: {len(df)}")

# 3. Morgan Fingerprint Yapısı Çıkarma (Radius=2, 1024 Bit)
print("RDKit Morgan Fingerprint vektörleri hesaplanıyor...")
mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)

X, y = [], []
for idx, row in df.iterrows():
    mol = Chem.MolFromSmiles(row['canonical_smiles'])
    if mol:
        fp = mfpgen.GetFingerprint(mol)
        X.append(list(fp))
        y.append(row['pActivity'])

X = np.array(X)
y = np.array(y)

# 4. Train / Test Split (%80 Eğitim / %20 Test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

# 5. QSAR Çalışmalarında Kullanılan 10 Farklı Regresyon Modeli
models = {
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    "XGBoost": XGBRegressor(n_estimators=100, random_state=42, objective='reg:squarederror'),
    "LightGBM": LGBMRegressor(n_estimators=100, random_state=42, verbose=-1),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    "Support Vector Regressor (SVR)": SVR(C=1.0, epsilon=0.1),
    "K-Nearest Neighbors (KNN)": KNeighborsRegressor(n_neighbors=5),
    "Ridge Regression": Ridge(alpha=1.0),
    "ElasticNet": ElasticNet(alpha=0.1, random_state=42),
    "Partial Least Squares (PLS)": PLSRegression(n_components=10),
    "Multi-Layer Perceptron (MLP)": MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42)
}

print("\n10 Farklı QSAR Modeli Eğitiliyor (80 Train / 20 Test)...")
print("-" * 70)

best_model_name = ""
best_model = None
best_r2 = -float('inf')

for name, model in models.items():
    try:
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        r2 = r2_score(y_test, preds)
        
        print(f" > {name:<32} | R² Skoru: {r2:.4f}")
        
        if r2 > best_r2:
            best_r2 = r2
            best_model_name = name
            best_model = model
    except Exception as e:
        print(f" > {name:<32} | Hata: {e}")

# 6. En Verimli Modeli Diske Kaydetme (.pkl)
print("-" * 70)
print(f"EN BAŞARILI MODEL : {best_model_name}")
print(f"EN YÜKSEK R² SKORU: {best_r2:.4f}")

model_filename = "best_qsar_heparanase_model.pkl"
joblib.dump(best_model, model_filename)

print(f"\nEn başarılı model VS Code çalışma dizinine kaydedildi: '{model_filename}'")