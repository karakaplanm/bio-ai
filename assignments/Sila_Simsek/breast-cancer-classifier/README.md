# Breast Cancer Classification & Explainable AI (XAI) Pipeline

A leakage-free machine learning and clinical explainability pipeline for classifying breast masses as **Benign** or **Malignant** using morphological cell nucleus features from the **Wisconsin Breast Cancer Diagnostic (WBCD)** dataset ($n = 569$, $30$ FNA features).

---

## 1. Biological & Morphological Interpretation (SHAP Feature Attribution)

Global and local SHAP (*SHapley Additive exPlanations*) values were extracted from the tuned XGBoost classifier to link predictive drivers to established cytopathological criteria:

| Feature Group | Top Discriminative Features | Direction in Malignant (`0`) | Cytopathological / Biological Basis |
| :--- | :--- | :--- | :--- |
| **Nuclear Size & Boundary** | `worst perimeter`, `worst radius`, `worst area`, `mean area` | **High** (pushes toward `0`) | Nuclear enlargement (pleomorphism) and hyperchromatic mass expansion characteristic of invasive carcinoma. |
| **Contour Irregularity** | `worst concave points`, `mean concave points`, `worst concavity` | **High** (pushes toward `0`) | Nuclear membrane indentation and lobulation caused by chromatin margination and loss of structural polarity. |
| **Chromatin Texture** | `worst texture`, `mean texture` | **High** (pushes toward `0`) | Coarse, heterogeneous chromatin clumping reflected as high grayscale pixel variance in FNA smears. |
| **Spatial Heterogeneity** | `area error`, `compactness error` | **High** (pushes toward `0`) | High intra-sample variability (anisokaryosis) across aspirated cell nuclei within the same lesion. |

**Key Takeaway:** Classification is predominantly driven by **worst-case nuclear enlargement** (`worst perimeter`, `worst radius`) and **nuclear membrane indentation** (`worst concave points`), aligning directly with fine-needle aspiration (FNA) cytomorphological grading criteria.

---

## 2. Benchmark & Clinical Threshold Performance

All preprocessing (`StandardScaler`) was encapsulated inside `scikit-learn` `Pipeline` objects across 5-Fold Stratified Cross-Validation to prevent data leakage.

* **Model Comparison (Test Set ROC-AUC):** Logistic Regression (`0.995`), SVM-RBF (`0.995`), Random Forest (`0.993`), and Tuned XGBoost (`0.992`).
* **Clinical Safety Threshold Tuning (`0.50` vs. `0.70`):** In cancer screening, False Negatives (misclassifying a malignant tumor as benign) carry severe clinical risk. Raising the benign classification probability threshold from `0.50` to `0.70` prioritizes **Malignant Sensitivity (Recall)** over raw accuracy.

---

## 3. Methodological Limitations & Caveats

* **Single-Cohort Evaluation:** Evaluated on a single retrospective FNA dataset ($n = 569$) without an external multi-center validation cohort.
* **Lack of Healthy Normal Controls:** The dataset distinguishes *benign* vs. *malignant* breast masses; it cannot model transitions from normal healthy breast epithelium.
* **Collinearity Among Features:** Mean, standard error (`error`), and extreme (`worst`) measurements are mathematically derived from the same nuclear contours; thus, SHAP attribution splits importance across correlated features rather than isolating independent biological pathways.
* **Morphology vs. Molecular Subtypes:** FNA nuclear morphometry captures phenotypic atypia but lacks molecular receptor status (`ER`, `PR`, `HER2`) or genomic driver information.

---

## 4. Repository Structure & Quickstart

```text
breast-cancer-classifier/
├── results/
│   ├── model_comparison_cv.csv          # 5-Fold CV benchmark metrics (mean ± std)
│   ├── roc_and_pr_curves.png            # ROC-AUC and Precision-Recall comparison
│   ├── confusion_matrices_threshold.png # Standard (0.50) vs. Clinical (0.70) thresholds
│   ├── shap_global_beeswarm.png         # Global top-12 morphological feature impacts
│   └── shap_local_patient_waterfall.png # Single-patient diagnostic breakdown
├── src/
│   └── evaluate.py                      # Leakage-free training, GridSearchCV, and SHAP pipeline
├── .gitignore
├── requirements.txt
└── README.md
```
# Setup and run
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python src/evaluate.py
### Diagnostic Visualizations

![ROC and PR](results/roc_and_pr_curves.png)
![Confusion Matrices](results/confusion_matrices_threshold.png)
![Global SHAP](results/shap_global_beeswarm.png)
![Local SHAP](results/shap_local_patient_waterfall.png)