"""Biyolojide Yapay Zeka - Vize Projesi: miRNA ekspresyon sınıflandırması.
Tamamen sentetik eğitim örneği; klinik tanı amacı taşımaz.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import entropy
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix, classification_report)
from sklearn.inspection import permutation_importance
from pathlib import Path

# 1. Sentetik ekspresyon verisi
MIRNAS = ['miR-21','miR-155','miR-10b','miR-200a','miR-200b','miR-200c','miR-141','miR-429',
          'let-7a','miR-34a','miR-125b','miR-16','miR-29a','miR-145','miR-205','miR-182']
CLASSES = ['Sağlıklı', 'Meme kanseri', 'Over kanseri']
SEED = 42
# Etkiler yalnızca simülasyon varsayımlarıdır; klinik eşik değildir.
SHIFTS = np.array([[0]*16,[1.2,1.1,1.3,.2,.1,.3,.1,.2,-.7,-.6,-.5,0,0,-.4,.5,.3],
                   [.8,.3,.1,1.1,1.2,1.3,1.1,.9,-.5,-.4,-.2,0,.2,-.3,.1,.7]])

def generate_dataset(n_samples=900, seed=SEED):
    rng = np.random.default_rng(seed)
    y = np.arange(n_samples) % 3
    values = rng.normal(0,.85,(n_samples,len(MIRNAS))) + SHIFTS[y] + rng.normal(0,.35,(n_samples,1))
    df = pd.DataFrame(values, columns=MIRNAS)
    df['sample_id'] = [f'MIR_{i+1:04d}' for i in range(n_samples)]
    df['target_class'] = y
    return df.sample(frac=1,random_state=seed).reset_index(drop=True)

# 2. Öznitelik mühendisliği

def extract_features(df):
    out = df[MIRNAS].copy()
    a = out.to_numpy()
    out['mean_expression'] = a.mean(axis=1)
    out['expression_std'] = a.std(axis=1)
    p = np.exp(a-a.max(axis=1,keepdims=True))
    out['expression_entropy'] = entropy(p,axis=1)
    out['breast_signature'] = out[['miR-21','miR-155','miR-10b']].mean(axis=1)
    out['ovary_signature'] = out[['miR-200a','miR-200b','miR-200c','miR-141','miR-429']].mean(axis=1)
    out['signature_difference'] = out['breast_signature']-out['ovary_signature']
    return out

# 3. Eğitim ve bağımsız test

def train_and_evaluate(df):
    X, y = extract_features(df), df['target_class']
    Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=.2,stratify=y,random_state=SEED)
    models = {'Extra Trees':ExtraTreesClassifier(n_estimators=100,random_state=SEED),
              'Random Forest':RandomForestClassifier(n_estimators=100,random_state=SEED),
              'Gradient Boosting':GradientBoostingClassifier(n_estimators=70,random_state=SEED),
              'Logistic Regression':LogisticRegression(max_iter=1000,random_state=SEED)}
    cv = StratifiedKFold(5,shuffle=True,random_state=SEED)
    rows, fitted = [], {}
    for name, estimator in models.items():
        model = make_pipeline(StandardScaler(),estimator)
        scores = cross_val_score(model,Xtr,ytr,cv=cv,scoring='f1_macro')
        model.fit(Xtr,ytr)
        fitted[name] = model
        pred, prob = model.predict(Xte),model.predict_proba(Xte)
        rows.append([name,scores.mean(),scores.std(),accuracy_score(yte,pred),
                     precision_score(yte,pred,average='macro',zero_division=0),
                     recall_score(yte,pred,average='macro'),f1_score(yte,pred,average='macro'),
                     roc_auc_score(yte,prob,multi_class='ovr',average='macro')])
    metrics = pd.DataFrame(rows,columns=['Model','CV F1','CV std','Accuracy','Precision','Recall','F1','ROC-AUC']).sort_values('CV F1',ascending=False)
    name = metrics.iloc[0]['Model']
    model = fitted[name]
    print(metrics.to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    print('\nCV ile seçilen model:',name)
    print(classification_report(yte,model.predict(Xte),target_names=CLASSES,zero_division=0))
    return metrics, model, name, Xte, yte

# 4. Görselleştirme

def plot_report(df, bundle, output_dir='.'):
    _,model,name,Xte,yte = bundle
    pred,prob = model.predict(Xte),model.predict_proba(Xte)
    fig,ax = plt.subplots(2,2,figsize=(15,11))
    sns.heatmap(confusion_matrix(yte,pred),annot=True,fmt='d',cmap='Blues',xticklabels=CLASSES,yticklabels=CLASSES,ax=ax[0,0])
    ax[0,0].set(title='Karışıklık matrisi: '+name,xlabel='Tahmin',ylabel='Sentetik etiket')
    for i,label in enumerate(CLASSES):
        fpr,tpr,_ = roc_curve(yte==i,prob[:,i])
        ax[0,1].plot(fpr,tpr,label=f'{label}: {roc_auc_score(yte==i,prob[:,i]):.3f}')
    ax[0,1].plot([0,1],[0,1],'--',color='gray'); ax[0,1].legend(); ax[0,1].set(title='One-vs-Rest ROC',xlabel='Yanlış pozitif oranı',ylabel='Doğru pozitif oranı')
    imp = permutation_importance(model,Xte,yte,n_repeats=5,random_state=SEED,scoring='f1_macro')
    pd.Series(imp.importances_mean,index=Xte.columns).nlargest(12).sort_values().plot.barh(ax=ax[1,0])
    ax[1,0].set(title='En önemli 12 öznitelik (permütasyon)',xlabel='Macro F1 azalması')
    for i,label in enumerate(CLASSES):
        ax[1,1].plot(MIRNAS,df.loc[df.target_class==i,MIRNAS].mean(),marker='o',label=label)
    ax[1,1].tick_params(axis='x',rotation=65); ax[1,1].legend(); ax[1,1].set(title='Ortalama miRNA ekspresyon profili',ylabel='Sentetik log2 göreli ekspresyon')
    fig.tight_layout(); path=Path(output_dir)/'mirna_expression_report.png'; fig.savefig(path,dpi=200)
    return fig

# 5. Yeni sentetik örneklerin sınıflandırılması

def run_demo(model):
    rng = np.random.default_rng(77)
    for i,label in enumerate(CLASSES):
        sample = pd.DataFrame([SHIFTS[i]+rng.normal(0,.5,len(MIRNAS))],columns=MIRNAS)
        probs = model.predict_proba(extract_features(sample))[0]
        print(f'Vaka {i+1} ({label} simülasyonu): {CLASSES[np.argmax(probs)]}; '+', '.join(f'{c}: {p:.1%}' for c,p in zip(CLASSES,probs)))
    print('Not: Model olasılıkları klinik risk veya tanı değildir.')

def main():
    df = generate_dataset()
    print('Örnek sayısı:',len(df),'Öznitelik sayısı:',extract_features(df).shape[1])
    bundle = train_and_evaluate(df)
    plt.close(plot_report(df,bundle))
    run_demo(bundle[1])

if __name__ == '__main__':
    main()
