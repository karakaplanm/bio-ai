"""
Model Training, Cross-Validation, and Evaluation Pipeline (real GenBank data)
Trains and evaluates multiple ML models on alignment-free COI features:
- Random Forest Classifier
- HistGradientBoosting Classifier
- Support Vector Machine (RBF Kernel)
- Logistic Regression (L2 Regularized)

Evaluation design (avoids the two most common leaks in barcoding ML):
1. Genus-held-out test set: the 20% test set contains only genera that never
   appear in training (StratifiedGroupKFold, groups = genus). This measures
   whether the model learned order-level signal rather than memorising
   close relatives.
2. Model selection on cross-validation only: the best model is chosen by
   genus-grouped 5-fold CV macro-F1 on the training set. The test set is used
   once, after selection.
3. For comparison, a conventional random stratified 80/20 split is reported
   as well (relatives of test sequences may be in training -> optimistic).

Outputs:
- reports/metrics.json
- reports/figures/confusion_matrix.png
- reports/figures/model_comparison.png
- reports/figures/feature_importance.png
- models/best_insect_classifier.joblib
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

from sklearn.model_selection import (
    train_test_split, StratifiedKFold, StratifiedGroupKFold, cross_val_score
)
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

from features import SequenceFeatureExtractor

SEED = 42


def make_models():
    return {
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=None, random_state=SEED, n_jobs=-1),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=200, max_depth=6, random_state=SEED),
        "Support Vector Machine": SVC(kernel='rbf', C=5.0, random_state=SEED),
        "Logistic Regression": LogisticRegression(max_iter=3000, C=1.0, random_state=SEED),
    }


def make_pipe(clf):
    return Pipeline([('scaler', StandardScaler()), ('classifier', clf)])


def scores(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average='macro', zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average='macro', zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average='macro', zero_division=0)),
    }


def train_and_evaluate(csv_path, output_dir):
    print("=" * 70)
    print("  MACHINE LEARNING TRAINING & BENCHMARK - REAL COI DATA (GenBank)")
    print("=" * 70)

    df = pd.read_csv(csv_path)
    X_raw = df['sequence'].values
    groups = df['genus'].values

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df['order'].values)
    class_names = list(label_encoder.classes_)

    print(f"\n[+] {len(df)} sequences | {df['species'].nunique()} species | {df['genus'].nunique()} genera")
    extractor = SequenceFeatureExtractor(k=3, include_physicochemical=True)
    X = extractor.fit_transform(X_raw)
    feature_names = extractor.get_feature_names_out()
    print(f"[+] Feature dimensions: {X.shape[1]} (64 k-mers + 7 sequence properties)")

    # ---- 1. Genus-held-out split -------------------------------------------
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_idx, test_idx = next(outer.split(X, y, groups))
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    g_train = groups[train_idx]
    assert not set(g_train) & set(groups[test_idx]), "genus leak between train and test"
    print(f"[+] Genus-held-out split: train {len(train_idx)} | test {len(test_idx)} "
          f"({len(set(groups[test_idx]))} genera never seen in training)")

    # ---- 2. Conventional random split (for comparison only) -----------------
    Xr_train, Xr_test, yr_train, yr_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y)

    inner_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    results, fitted = {}, {}

    print("\n--- Genus-grouped 5-fold CV (selection) | test on unseen genera | random-split test ---")
    for name, clf in make_models().items():
        cv_scores = cross_val_score(make_pipe(clf), X_train, y_train, groups=g_train,
                                    cv=inner_cv, scoring='f1_macro', n_jobs=-1)
        pipe = make_pipe(clf).fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        grouped = scores(y_test, y_pred)

        rand_pipe = make_pipe(make_models()[name]).fit(Xr_train, yr_train)
        rand = scores(yr_test, rand_pipe.predict(Xr_test))

        results[name] = {"cv_f1_mean": float(cv_scores.mean()), "cv_f1_std": float(cv_scores.std()),
                         "test_unseen_genera": grouped, "test_random_split": rand, "y_pred": y_pred}
        fitted[name] = pipe
        print(f"{name:24s} | CV F1 {cv_scores.mean():.3f} (±{cv_scores.std():.3f}) | "
              f"unseen-genus Acc {grouped['accuracy']:.3f} F1 {grouped['f1']:.3f} | "
              f"random-split Acc {rand['accuracy']:.3f}")

    # Model selection uses CV only (the test set plays no part)
    best_name = max(results, key=lambda k: results[k]['cv_f1_mean'])
    best = results[best_name]
    print(f"\n[*] Selected by CV: {best_name} -> unseen-genus test F1 = {best['test_unseen_genera']['f1']:.3f}")

    fig_dir = os.path.join(output_dir, "reports", "figures")
    rep_dir = os.path.join(output_dir, "reports")
    models_dir = os.path.join(output_dir, "models")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    # Confusion matrix (unseen genera)
    cm = confusion_matrix(y_test, best['y_pred'])
    plt.figure(figsize=(8, 6), dpi=200)
    sns.set_theme(style="white")
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names,
                yticklabels=class_names, linewidths=0.5)
    plt.title(f"Confusion Matrix: {best_name}\n(test set = genera never seen in training)",
              fontsize=12, fontweight='bold', pad=12)
    plt.xlabel("Predicted order")
    plt.ylabel("True order")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "confusion_matrix.png"), bbox_inches='tight')
    plt.close()

    # Model comparison
    rows = []
    for k, v in results.items():
        rows += [{"Model": k, "Metric": "CV F1 (genus-grouped)", "Score": v['cv_f1_mean']},
                 {"Model": k, "Metric": "Test F1 (unseen genera)", "Score": v['test_unseen_genera']['f1']},
                 {"Model": k, "Metric": "Test F1 (random split)", "Score": v['test_random_split']['f1']}]
    plt.figure(figsize=(11, 5), dpi=200)
    sns.set_theme(style="whitegrid")
    sns.barplot(data=pd.DataFrame(rows), x='Model', y='Score', hue='Metric', palette='crest',
                edgecolor='black', linewidth=0.6)
    plt.title("Model comparison on real GenBank COI sequences", fontsize=13, fontweight='bold', pad=12)
    plt.ylim(0, 1.05)
    plt.legend(frameon=True, loc='lower right')
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "model_comparison.png"), bbox_inches='tight')
    plt.close()

    # Feature importance (Random Forest)
    rf = fitted["Random Forest"].named_steps['classifier']
    idx = np.argsort(rf.feature_importances_)[::-1][:15]
    plt.figure(figsize=(10, 6), dpi=200)
    sns.barplot(x=rf.feature_importances_[idx], y=[feature_names[i] for i in idx],
                color="#4C72B0", edgecolor='black', linewidth=0.6)
    plt.title("Top 15 discriminative features (Random Forest, Gini importance)",
              fontsize=13, fontweight='bold', pad=12)
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "feature_importance.png"), bbox_inches='tight')
    plt.close()
    print(f"[+] Figures saved to {fig_dir}")

    report = classification_report(y_test, best['y_pred'], target_names=class_names,
                                   output_dict=True, zero_division=0)
    metrics = {
        "data_source": "NCBI GenBank (real sequences, see data/insect_phylogeny_data.csv)",
        "best_model": best_name,
        "selection_criterion": "genus-grouped 5-fold CV macro-F1 on training set",
        "n_samples": int(len(df)),
        "n_species": int(df['species'].nunique()),
        "n_genera": int(df['genus'].nunique()),
        "n_features": int(X.shape[1]),
        "classes": class_names,
        "test_set": "20% of data, genera disjoint from training",
        "models_benchmark": {k: {kk: vv for kk, vv in v.items() if kk != "y_pred"} for k, v in results.items()},
        "best_model_per_class_report_unseen_genera": report,
    }
    with open(os.path.join(rep_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Final model: refit the selected algorithm on all data for deployment
    final_pipe = make_pipe(make_models()[best_name]).fit(X, y)
    joblib.dump({"model_name": best_name, "pipeline": final_pipe, "extractor": extractor,
                 "label_encoder": label_encoder, "classes": class_names,
                 "feature_names": feature_names},
                os.path.join(models_dir, "best_insect_classifier.joblib"))
    print(f"[+] Saved metrics.json and model bundle (refit on all {len(df)} sequences)")
    return metrics


if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.abspath(os.path.join(current_dir, ".."))
    train_and_evaluate(os.path.join(base_dir, "data", "insect_phylogeny_data.csv"), base_dir)
