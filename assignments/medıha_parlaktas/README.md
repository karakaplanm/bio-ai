# 🧬 Enzyme Class Prediction using Machine Learning

A machine learning pipeline that predicts the **enzyme class (EC number)** of a protein from its amino acid sequence, using biologically meaningful composition features.

## 🔬 Biological Background

Enzymes are proteins that catalyze biochemical reactions. The Enzyme Commission (EC) system classifies them into six main classes: Oxidoreductase, Transferase, Hydrolase, Lyase, Isomerase, and Ligase. Automated prediction supports functional annotation of newly sequenced proteins.

## 🧠 Approach

### Features (26 per sequence)

* 20 amino acid frequencies
* 5 grouped composition (hydrophobic, polar, positive, negative, aromatic)
* Sequence length

### Models Compared

* Logistic Regression
* Random Forest
* SVM (RBF kernel)
* Histogram Gradient Boosting

### Evaluation

* 5-fold stratified cross-validation
* Held-out test set (20%)
* Metrics: Accuracy, Macro F1, Confusion matrix (6×6), PCA, feature importance

## ▶️ How to Run

1. Install dependencies: `pip install -r requirements.txt`
2. Run the full pipeline: `python main.py`
This will generate 900 synthetic enzyme sequences, train 4 ML models, and save 4 figures to `reports/` and the best model to `models/`.

## ⚠️ Limitations

* **Synthetic data:** Sequences generated from biologically motivated amino acid propensities, not a real database (e.g., BRENDA, UniProt).
* **No structural features:** Enzyme function depends on 3D geometry.
* **EC subclasses ignored:** Only top-level EC class (1–6) predicted.

## 




