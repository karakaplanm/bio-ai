import os
import random
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")
CLASS_NAMES = ['Oxidoreductase', 'Transferase', 'Hydrolase', 'Lyase', 'Isomerase', 'Ligase']

PROFILES = {
    'Oxidoreductase': {'C': 2.5, 'M': 2.0, 'H': 1.8, 'F': 1.5, 'Y': 1.5, 'W': 1.3, 'K': 1.2, 'R': 1.2, 'L': 1.2, 'I': 1.2, 'A': 1.0, 'G': 1.0, 'V': 1.2, 'P': 0.8, 'S': 0.8, 'T': 0.8, 'N': 0.7, 'Q': 0.7, 'D': 0.7, 'E': 0.7},
    'Transferase':    {'K': 2.5, 'R': 2.2, 'H': 1.8, 'G': 1.5, 'S': 1.4, 'T': 1.4, 'D': 1.2, 'E': 1.2, 'N': 1.2, 'Q': 1.2, 'A': 1.2, 'L': 1.0, 'I': 1.0, 'V': 1.0, 'P': 1.0, 'F': 0.8, 'Y': 0.8, 'W': 0.8, 'C': 0.7, 'M': 0.8},
    'Hydrolase':      {'S': 2.5, 'H': 2.2, 'D': 2.0, 'E': 1.8, 'G': 1.5, 'A': 1.3, 'T': 1.3, 'N': 1.2, 'Q': 1.2, 'K': 1.2, 'R': 1.2, 'P': 1.2, 'V': 1.2, 'L': 1.0, 'I': 1.0, 'F': 0.8, 'Y': 0.8, 'W': 0.8, 'C': 0.8, 'M': 0.8},
    'Lyase':          {'A': 1.8, 'G': 1.6, 'V': 1.6, 'L': 1.5, 'I': 1.5, 'P': 1.5, 'S': 1.3, 'T': 1.3, 'K': 1.2, 'R': 1.2, 'D': 1.0, 'E': 1.0, 'N': 0.9, 'Q': 0.9, 'F': 0.9, 'Y': 0.9, 'W': 0.9, 'H': 0.9, 'C': 0.8, 'M': 0.8},
    'Isomerase':      {'P': 2.5, 'G': 2.5, 'A': 1.5, 'S': 1.3, 'T': 1.3, 'V': 1.3, 'L': 1.2, 'I': 1.2, 'K': 1.0, 'R': 1.0, 'D': 1.0, 'E': 1.0, 'N': 1.0, 'Q': 1.0, 'H': 1.0, 'F': 0.9, 'Y': 0.9, 'W': 0.9, 'C': 0.8, 'M': 0.8},
    'Ligase':         {'K': 2.5, 'R': 2.2, 'G': 1.8, 'S': 1.5, 'T': 1.5, 'D': 1.3, 'E': 1.3, 'H': 1.3, 'N': 1.2, 'Q': 1.2, 'A': 1.2, 'L': 1.0, 'I': 1.0, 'V': 1.0, 'P': 1.0, 'F': 0.8, 'Y': 0.8, 'W': 0.8, 'C': 0.7, 'M': 0.8},
}

def weighted_choice(residues, weights):
    total = sum(weights)
    r = random.uniform(0, total)
    upto = 0
    for res, w in zip(residues, weights):
        if upto + w >= r: return res
        upto += w
    return residues[-1]

def generate_sequence(length, profile):
    residues = list(profile.keys())
    weights = list(profile.values())
    return ''.join(weighted_choice(residues, weights) for _ in range(length))

def generate_data():
    print("\n[STEP 1] Generating synthetic enzyme dataset...")
    np.random.seed(42)
    random.seed(42)
    rows = []
    for class_idx, class_name in enumerate(CLASS_NAMES):
        profile = PROFILES[class_name]
        for _ in range(150):
            length = random.randint(100, 400)
            seq = generate_sequence(length, profile)
            rows.append({'sequence': seq, 'enzyme_class': class_name, 'label': class_idx})
    df = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/enzymes.csv', index=False)
    print("Dataset created successfully")
    return df

def extract_features(sequence):
    seq = sequence.upper().strip()
    seq = ''.join(aa for aa in seq if aa in AMINO_ACIDS)
    length = len(seq) if len(seq) > 0 else 1
    features = {}
    for aa in AMINO_ACIDS:
        features['aa_' + aa] = seq.count(aa) / length
    hydrophobic = set("AVILMFWC")
    polar = set("STNQ")
    positive = set("KRH")
    negative = set("DE")
    aromatic = set("FWY")
    features['hydrophobic_frac'] = sum(1 for aa in seq if aa in hydrophobic) / length
    features['polar_frac'] = sum(1 for aa in seq if aa in polar) / length
    features['positive_frac'] = sum(1 for aa in seq if aa in positive) / length
    features['negative_frac'] = sum(1 for aa in seq if aa in negative) / length
    features['aromatic_frac'] = sum(1 for aa in seq if aa in aromatic) / length
    features['length'] = length
    return features

def featurize(df):
    print("\n[STEP 2] Extracting features from sequences...")
    rows = [extract_features(s) for s in df['sequence']]
    X = pd.DataFrame(rows)
    y = df['label'].values
    print("  -> " + str(X.shape[0]) + " samples x " + str(X.shape[1]) + " features")
    return X, y

def get_models():
    return {
        'Logistic Regression': Pipeline([('scaler', StandardScaler()), ('clf', LogisticRegression(max_iter=3000, random_state=42))]),
        'Random Forest': Pipeline([('scaler', StandardScaler()), ('clf', RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1))]),
        'SVM (RBF)': Pipeline([('scaler', StandardScaler()), ('clf', SVC(kernel='rbf', probability=True, random_state=42))]),
        'Gradient Boosting': Pipeline([('scaler', StandardScaler()), ('clf', HistGradientBoostingClassifier(random_state=42))]),
    }

def train_and_evaluate(X, y):
    print("\n[STEP 3] Splitting data and training models...")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    os.makedirs('reports', exist_ok=True)
    os.makedirs('models', exist_ok=True)

    models = get_models()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    fitted = {}

    for name, pipe in models.items():
        print("  Training: " + name + "...")
        cv_scores = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring='f1_macro', n_jobs=-1)
        pipe.fit(X_tr, y_tr)
        y_pred = pipe.predict(X_te)
        results.append({'Model': name, 'CV_MacroF1_mean': cv_scores.mean(), 'CV_MacroF1_std': cv_scores.std(), 'Test_Accuracy': accuracy_score(y_te, y_pred), 'Test_MacroF1': f1_score(y_te, y_pred, average='macro')})
        fitted[name] = (pipe, y_pred)

    results_df = pd.DataFrame(results)
    print("\n=== MODEL COMPARISON ===")
    print(results_df.round(4).to_string(index=False))
    results_df.to_csv('reports/model_results.csv', index=False)

    print("\n[STEP 4] Saving visualizations...")
    fig, ax = plt.subplots(figsize=(9, 5))
    metrics = ['Test_Accuracy', 'Test_MacroF1']
    x_pos = np.arange(len(results_df))
    w = 0.35
    for i, m in enumerate(metrics):
        ax.bar(x_pos + i * w, results_df[m], w, label=m)
    ax.set_xticks(x_pos + w / 2)
    ax.set_xticklabels(results_df['Model'], rotation=15)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('Score')
    ax.set_title('Model Comparison - Enzyme Class Prediction')
    ax.legend()
    plt.tight_layout()
    plt.savefig('reports/model_comparison.png', dpi=150)
    plt.close()

    best_name = results_df.sort_values('Test_MacroF1', ascending=False).iloc[0]['Model']
    best_pipe, y_pred = fitted[best_name]
    cm = confusion_matrix(y_te, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.xlabel('Predicted'); plt.ylabel('Actual'); plt.title('Confusion Matrix - ' + best_name)
    plt.xticks(rotation=30, ha='right'); plt.yticks(rotation=0); plt.tight_layout()
    plt.savefig('reports/confusion_matrix.png', dpi=150); plt.close()

    scaler = StandardScaler(); X_scaled = scaler.fit_transform(X)
    pca = PCA(n_components=2); X_pca = pca.fit_transform(X_scaled)
    plt.figure(figsize=(9, 7))
    palette = sns.color_palette('tab10', n_colors=len(CLASS_NAMES))
    for i, cls_name in enumerate(CLASS_NAMES):
        mask = y == i
        plt.scatter(X_pca[mask, 0], X_pca[mask, 1], label=cls_name, alpha=0.6, s=25, color=palette[i])
    plt.xlabel('PC1 (' + str(round(pca.explained_variance_ratio_[0]*100, 1)) + '%)'); plt.ylabel('PC2 (' + str(round(pca.explained_variance_ratio_[1]*100, 1)) + '%)')
    plt.title('PCA of Enzyme Amino Acid Features'); plt.legend(); plt.tight_layout()
    plt.savefig('reports/pca_visualization.png', dpi=150); plt.close()

    rf_pipe = fitted['Random Forest'][0]
    rf_model = rf_pipe.named_steps['clf']
    imp = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=False).head(12)
    plt.figure(figsize=(8, 5))
    sns.barplot(x=imp.values, y=imp.index, palette='viridis')
    plt.xlabel('Importance'); plt.ylabel('Feature'); plt.title('Top 12 Features - Random Forest'); plt.tight_layout()
    plt.savefig('reports/feature_importance.png', dpi=150); plt.close()

    joblib.dump(best_pipe, 'models/best_enzyme_model.pkl')
    print("  -> All images saved to 'reports/' folder.")
    print("  -> Model saved to 'models/' folder.")

if __name__ == '__main__':
    print("=" * 60); print("ENZYME CLASS PREDICTION - FULL PIPELINE"); print("=" * 60)
    df = generate_data()
    X, y = featurize(df)
    train_and_evaluate(X, y)
    print("\n" + "=" * 60); print("DONE! Check 'reports/' and 'models/' folders."); print("=" * 60)