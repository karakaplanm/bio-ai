import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc, precision_recall_curve,
    average_precision_score, classification_report
)

# Create directory to save all outputs
os.makedirs("results", exist_ok=True)
sns.set_theme(style="whitegrid")

# 1. Load dataset & Stratified Train-Test Split (80% Train, 20% Test)
data = load_breast_cancer(as_frame=True)
X = data.data
y = data.target  # 0: Malignant, 1: Benign

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

# 2. Define Candidate Models with Leakage-Free Pipelines
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42))
    ]),
    "SVM (RBF)": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(probability=True, random_state=42))
    ]),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "XGBoost": XGBClassifier(eval_metric="logloss", random_state=42)
}

# 3. 5-Fold Stratified Cross-Validation & Export Summary Table
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = ["accuracy", "f1", "roc_auc", "recall"]
cv_summary = []

for name, model in models.items():
    scores = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring)
    cv_summary.append({
        "Model": name,
        "CV Accuracy": f"{scores['test_accuracy'].mean():.4f} ± {scores['test_accuracy'].std():.4f}",
        "CV F1-Score": f"{scores['test_f1'].mean():.4f} ± {scores['test_f1'].std():.4f}",
        "CV ROC-AUC": f"{scores['test_roc_auc'].mean():.4f} ± {scores['test_roc_auc'].std():.4f}",
        "CV Recall": f"{scores['test_recall'].mean():.4f} ± {scores['test_recall'].std():.4f}"
    })

cv_df = pd.DataFrame(cv_summary)
cv_df.to_csv("results/model_comparison_cv.csv", index=False)
print("\n=== 5-Fold Cross-Validation Benchmark ===")
print(cv_df.to_string(index=False))

# 4. Hyperparameter Tuning (GridSearchCV) for XGBoost
param_grid = {
    "max_depth": [3, 5],
    "learning_rate": [0.05, 0.1],
    "n_estimators": [100, 200],
    "subsample": [0.8, 1.0]
}

grid_search = GridSearchCV(
    XGBClassifier(eval_metric="logloss", random_state=42),
    param_grid=param_grid,
    cv=cv,
    scoring="roc_auc",
    n_jobs=-1
)
grid_search.fit(X_train, y_train)
best_xgb = grid_search.best_estimator_
print(f"\nBest XGBoost Parameters: {grid_search.best_params_}")

# Replace default XGBoost with tuned XGBoost for test evaluation
models["XGBoost (Tuned)"] = best_xgb
del models["XGBoost"]

# 5. Combined ROC Curve & Precision-Recall Curve on Independent Test Set
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

for name, model in models.items():
    if name != "XGBoost (Tuned)":
        model.fit(X_train, y_train)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    axes[0].plot(fpr, tpr, lw=2, label=f"{name} (AUC = {roc_auc:.3f})")
    
    # Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    ap_score = average_precision_score(y_test, y_prob)
    axes[1].plot(recall, precision, lw=2, label=f"{name} (AP = {ap_score:.3f})")

axes[0].plot([0, 1], [0, 1], color="gray", linestyle="--", label="Random Guess")
axes[0].set_title("ROC Curve Comparison (Test Set)")
axes[0].set_xlabel("False Positive Rate (1 - Specificity)")
axes[0].set_ylabel("True Positive Rate (Sensitivity)")
axes[0].legend(loc="lower right")

axes[1].set_title("Precision-Recall Curve Comparison (Test Set)")
axes[1].set_xlabel("Recall (Sensitivity)")
axes[1].set_ylabel("Precision (PPV)")
axes[1].legend(loc="lower left")

plt.tight_layout()
plt.savefig("results/roc_and_pr_curves.png", dpi=300)
plt.close()

# 6. Clinical Threshold Optimization & Side-by-Side Confusion Matrices
# Note: Class 0 is Malignant, Class 1 is Benign.
# Increasing threshold for Class 1 (e.g., 0.70) makes the model stricter before declaring a tumor Benign,
# thereby minimizing dangerous False Negatives for Malignant cases.
y_prob_benign = best_xgb.predict_proba(X_test)[:, 1]
y_pred_default = (y_prob_benign >= 0.50).astype(int)
y_pred_clinical = (y_prob_benign >= 0.70).astype(int)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

sns.heatmap(
    confusion_matrix(y_test, y_pred_default), annot=True, fmt="d", cmap="Blues", ax=axes[0],
    xticklabels=["Malignant (0)", "Benign (1)"], yticklabels=["Malignant (0)", "Benign (1)"]
)
axes[0].set_title("Standard Threshold (0.50)")
axes[0].set_xlabel("Predicted Label")
axes[0].set_ylabel("True Label")

sns.heatmap(
    confusion_matrix(y_test, y_pred_clinical), annot=True, fmt="d", cmap="Oranges", ax=axes[1],
    xticklabels=["Malignant (0)", "Benign (1)"], yticklabels=["Malignant (0)", "Benign (1)"]
)
axes[1].set_title("Clinical Safety Threshold (0.70 - High Sensitivity)")
axes[1].set_xlabel("Predicted Label")
axes[1].set_ylabel("True Label")

plt.tight_layout()
plt.savefig("results/confusion_matrices_threshold.png", dpi=300)
plt.close()

print("\n=== Test Classification Report (Tuned XGBoost - Clinical Threshold 0.70) ===")
print(classification_report(y_test, y_pred_clinical, target_names=["Malignant", "Benign"]))

# 7. Global & Local SHAP Explainability Analysis
explainer = shap.TreeExplainer(best_xgb)
shap_values = explainer(X_test)

# 7a. Global SHAP Beeswarm Summary Plot
plt.figure()
shap.plots.beeswarm(shap_values, max_display=12, show=False)
plt.title("Global SHAP Feature Importance (Top 12 Features)", pad=15)
plt.tight_layout()
plt.savefig("results/shap_global_beeswarm.png", dpi=300, bbox_inches="tight")
plt.close()

# 7b. Local SHAP Waterfall Plot for a Single Malignant Patient (First Malignant case in test set)
malignant_idx = np.where(y_test.values == 0)[0][0]
plt.figure()
shap.plots.waterfall(shap_values[malignant_idx], max_display=10, show=False)
plt.title(f"Individual Patient Explanation (Test Sample #{malignant_idx} - True: Malignant)", pad=15)
plt.tight_layout()
plt.savefig("results/shap_local_patient_waterfall.png", dpi=300, bbox_inches="tight")
plt.close()

print("\nAll upgraded tables and plots successfully saved to 'results/' directory!")