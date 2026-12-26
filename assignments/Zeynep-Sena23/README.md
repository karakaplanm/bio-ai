# Edible vs. Poisonous Mushroom Classification

This project uses `DecisionTreeClassifier` and `RandomForestClassifier` on the **UCI Mushroom** dataset to classify mushrooms as **edible (`e`)** or **poisonous (`p`)**. Both models are trained and evaluated under two settings: **with all features** and **without the `odor` feature**.

> **Important Safety Warning**
>
> The dataset consists of **hypothetical samples drawn from only 23 mushroom species**. This project is strictly for educational and machine learning purposes; **it MUST NOT be used for real-world mushroom foraging or consumption decisions.**

## Dataset Source and License

- **Dataset:** UCI Machine Learning Repository — *Mushroom* (`id=73`)
- **Access:** Downloaded via [`ucimlrepo`](https://github.com/uci-ml-repo/ucimlrepo) (`fetch_ucirepo(id=73)`) and saved to `data/mushroom.csv`.
- **URL:** <https://archive.ics.uci.edu/dataset/73/mushroom>
- **DOI:** `10.24432/C5959T`
- **License:** **CC BY 4.0** (Creative Commons Attribution 4.0 International)
- **Original Note:** Contains hypothetical samples derived from 23 species based on *The Audubon Society Field Guide to North American Mushrooms* (1981).

## Project Structure

```text
assignments/Zeynep-Sena23/
├── data/
│   └── mushroom.csv                         # Raw CSV downloaded via ucimlrepo (id=73)
├── src/
│   ├── __init__.py
│   ├── data_loader.py                       # Download/load, 'missing' imputation, 80/20 split
│   ├── train_evaluate.py                    # One-Hot Pipeline, model training, and metrics
│   ├── visualize.py                         # PNG plot generation
│   └── report.py                            # Decision tree rules (.txt) and summary report (.md)
├── models/
│   ├── decision_tree_all_features_rules.txt # Decision Tree rules (all features)
│   └── decision_tree_no_odor_rules.txt      # Decision Tree rules (without odor)
├── reports/
│   ├── confusion_matrices.png               # Confusion matrices for all 4 experiments
│   ├── feature_importances.png              # Top one-hot encoded features
│   ├── model_comparison.png                 # Accuracy and poisonous recall comparison
│   └── summary.md                           # Code-generated numeric summary report
├── main.py                                  # Single-command entry point
├── requirements.txt                         # Pinned dependencies
├── .gitignore                               # .venv and temporary files
└── README.md
```

> **Note:** No model weight files (`.pkl`, `.joblib`, etc.) are saved in this project; `models/` contains only human-readable decision tree rule files (`.txt`).

## Setup and Usage

From `assignments/Zeynep-Sena23` in Windows PowerShell:

```powershell
# 1. Create the virtual environment and install dependencies
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Run the entire pipeline with a single command
.\.venv\Scripts\python.exe main.py
```

If `data/mushroom.csv` is missing, `main.py` automatically downloads it via `ucimlrepo` and saves it locally. Subsequent runs work offline using the local CSV. To force a fresh download:

```powershell
.\.venv\Scripts\python.exe main.py --refresh-data
```

## Analysis Steps

1. **Data Preparation (`src/data_loader.py`):**
   - Raw dataset: **8124** instances, **22** categorical features, and target column `poisonous` (`e`: 4208 / 51.80%, `p`: 3916 / 48.20%).
   - There are no duplicate rows or duplicate feature vectors (`0`).
   - The only column with missing values is `stalk-root`; its **2480** missing values were assigned to the `"missing"` category (`b`: 3776, `missing`: 2480, `e`: 1120, `c`: 556, `r`: 192).
   - `veil-type` has a single constant value (`p`) across all instances.
2. **Train / Test Split:**
   - 80% train (**6499** samples: `e`=3366, `p`=3133) and 20% test (**1625** samples: `e`=842, `p`=783).
   - Stratified split (`stratify=y`) with `random_state=42`.
3. **Encoding and Modeling (`src/train_evaluate.py`):**
   - To avoid data leakage, `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` is fitted only on the training set inside a `Pipeline`.
   - `DecisionTreeClassifier(random_state=42)` and `RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)` are trained both with **22 features (117 one-hot columns)** and **without `odor` — 21 features (108 one-hot columns)**.
4. **Evaluation:**
   - Computes Accuracy, Poisonous (`p`) Recall, Precision, F1, Confusion Matrix (`labels=["e", "p"]`), and Gini feature importances.

## Actual Test Results

All values below come directly from running `main.py` and the generated [`reports/summary.md`](reports/summary.md) (`random_state=42`, test set = 1625 samples):

| Model | Feature Set | Raw Features | One-Hot Features | Accuracy | Poisonous Recall (`p`) | Poisonous Precision (`p`) | Poisonous F1 (`p`) | TN | FP | FN | TP |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Decision Tree | All Features | 22 | 117 | 100.00% | 100.00% | 100.00% | 100.00% | 842 | 0 | 0 | 783 |
| Decision Tree | Without `odor` | 21 | 108 | 100.00% | 100.00% | 100.00% | 100.00% | 842 | 0 | 0 | 783 |
| Random Forest | All Features | 22 | 117 | 100.00% | 100.00% | 100.00% | 100.00% | 842 | 0 | 0 | 783 |
| Random Forest | Without `odor` | 21 | 108 | 100.00% | 100.00% | 100.00% | 100.00% | 842 | 0 | 0 | 783 |

### Model Structure and Effect of `odor`

| Model | Feature Set | Structure Summary |
| :--- | :--- | :--- |
| Decision Tree | All Features | Depth: 7, Leaves: 14, Nodes: 27 |
| Decision Tree | Without `odor` | Depth: 7, Leaves: 13, Nodes: 25 |
| Random Forest | All Features | 100 trees, Avg. depth: 11.61, Max depth: 22 |
| Random Forest | Without `odor` | 100 trees, Avg. depth: 13.57, Max depth: 21 |

- All four experiments classify every test sample (`842` edible, `783` poisonous) with zero errors (`FP=0`, `FN=0`) on this 80/20 split. This reflects the cleanliness of the hypothetical 23-species dataset and **is NOT an indicator of real-world foraging safety.**
- **Top features with `odor`:** Decision Tree — `odor_n` (`0.6178`), `stalk-root_c` (`0.1793`), `stalk-surface-below-ring_y` (`0.0985`); Random Forest — `odor_n` (`0.1448`), `odor_f` (`0.0670`), `gill-size_n` (`0.0633`).
- **Top features without `odor`:** Decision Tree — `stalk-surface-above-ring_k` (`0.3500`), `gill-size_n` (`0.2997`), `spore-print-color_h` (`0.1313`); Random Forest — `gill-size_n` (`0.0859`), `stalk-surface-above-ring_k` (`0.0691`), `gill-size_b` (`0.0668`). Average tree depth in Random Forest also increased from `11.61` to `13.57`.

## Output Files

- **Plots:**
  - [`reports/model_comparison.png`](reports/model_comparison.png) — Accuracy and poisonous recall comparison across models
  - [`reports/confusion_matrices.png`](reports/confusion_matrices.png) — Test-set confusion matrices for all four experiments
  - [`reports/feature_importances.png`](reports/feature_importances.png) — Top one-hot encoded features for each model
- **Summary Report and Rules:**
  - [`reports/summary.md`](reports/summary.md) — Automatically generated metrics and feature importance summary
  - [`models/decision_tree_all_features_rules.txt`](models/decision_tree_all_features_rules.txt) — Decision tree rules trained with all features
  - [`models/decision_tree_no_odor_rules.txt`](models/decision_tree_no_odor_rules.txt) — Decision tree rules trained without `odor`
