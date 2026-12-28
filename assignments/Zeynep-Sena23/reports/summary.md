# Mushroom Classification Analysis Summary

> **Safety Warning:** The UCI Mushroom dataset consists of hypothetical
> samples corresponding to only 23 mushroom species. This project is strictly
> for educational and machine learning purposes; it **MUST NOT be used for
> real-world mushroom foraging or consumption decisions.**

## 1. Dataset and Preparation Summary

- **Source:** UCI Machine Learning Repository — Mushroom (id=73, license: CC BY 4.0)
- **Loading status:** Loaded local CSV (mushroom.csv)
- **Total instances:** 8124
- **Feature count:** 22 (all categorical)
- **Class distribution:** Edible (`e`): 4208 (51.80%), Poisonous (`p`): 3916 (48.20%)
- **Columns with missing values (before imputation):** `stalk-root` (2480)
- **Missing value handling:** 2480 missing values in `stalk-root` were assigned to the `"missing"` category.
- **Constant (single-value) columns:** `veil-type`
- **Train / Test split:** 80% train (6499 samples: `e`=3366, `p`=3133) / 20% test (1625 samples: `e`=842, `p`=783), `stratify=y`, `random_state=42`
- **Encoding:** `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` fitted on the training set only

### `stalk-root` Category Distribution (After Imputation)

| Category | Count |
| :--- | ---: |
| `b` | 3776 |
| `missing` | 2480 |
| `e` | 1120 |
| `c` | 556 |
| `r` | 192 |

## 2. Model Performance Comparison (Test Set)

| Model | Feature Set | Raw Features | One-Hot Features | Accuracy | Poisonous Recall (`p`) | Poisonous Precision (`p`) | Poisonous F1 (`p`) | TN | FP | FN | TP |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Decision Tree | All Features | 22 | 117 | 100.00% | 100.00% | 100.00% | 100.00% | 842 | 0 | 0 | 783 |
| Decision Tree | Without odor | 21 | 108 | 100.00% | 100.00% | 100.00% | 100.00% | 842 | 0 | 0 | 783 |
| Random Forest | All Features | 22 | 117 | 100.00% | 100.00% | 100.00% | 100.00% | 842 | 0 | 0 | 783 |
| Random Forest | Without odor | 21 | 108 | 100.00% | 100.00% | 100.00% | 100.00% | 842 | 0 | 0 | 783 |

- **TN:** Edible mushroom correctly predicted as edible
- **FP:** Edible mushroom predicted as poisonous (false alarm)
- **FN:** Poisonous mushroom predicted as edible (critical error)
- **TP:** Poisonous mushroom correctly predicted as poisonous

## 3. Model Structure

| Model | Feature Set | Structure Summary |
| :--- | :--- | :--- |
| Decision Tree | All Features | Depth: 7, Leaves: 14, Nodes: 27 |
| Decision Tree | Without odor | Depth: 7, Leaves: 13, Nodes: 25 |
| Random Forest | All Features | 100 trees, Avg. depth: 11.61, Max depth: 22 |
| Random Forest | Without odor | 100 trees, Avg. depth: 13.57, Max depth: 21 |

## 4. Effect of the `odor` Feature

- **Decision Tree:** Removing `odor` changed Accuracy from 100.00% to 100.00% (diff: +0.00 pp), Poisonous Recall from 100.00% to 100.00% (diff: +0.00 pp), FN count from 0 to 0, tree depth from 7 to 7, and leaf count from 14 to 13.
- **Random Forest:** Removing `odor` changed Accuracy from 100.00% to 100.00% (diff: +0.00 pp), Poisonous Recall from 100.00% to 100.00% (diff: +0.00 pp), and FN count from 0 to 0.

## 5. Top 10 Most Important Features per Model

### Decision Tree (All Features)

| Rank | One-Hot Feature | Importance |
| ---: | :--- | ---: |
| 1 | `odor_n` | 0.6178 |
| 2 | `stalk-root_c` | 0.1793 |
| 3 | `stalk-surface-below-ring_y` | 0.0985 |
| 4 | `spore-print-color_r` | 0.0358 |
| 5 | `odor_a` | 0.0226 |
| 6 | `odor_l` | 0.0219 |
| 7 | `population_c` | 0.0162 |
| 8 | `stalk-color-above-ring_n` | 0.0053 |
| 9 | `cap-surface_g` | 0.0018 |
| 10 | `cap-shape_c` | 0.0006 |

### Decision Tree (Without odor)

| Rank | One-Hot Feature | Importance |
| ---: | :--- | ---: |
| 1 | `stalk-surface-above-ring_k` | 0.3500 |
| 2 | `gill-size_n` | 0.2997 |
| 3 | `spore-print-color_h` | 0.1313 |
| 4 | `gill-spacing_w` | 0.0780 |
| 5 | `spore-print-color_r` | 0.0368 |
| 6 | `cap-surface_f` | 0.0338 |
| 7 | `stalk-shape_t` | 0.0259 |
| 8 | `stalk-surface-below-ring_f` | 0.0252 |
| 9 | `habitat_d` | 0.0153 |
| 10 | `stalk-color-below-ring_n` | 0.0038 |

### Random Forest (All Features)

| Rank | One-Hot Feature | Importance |
| ---: | :--- | ---: |
| 1 | `odor_n` | 0.1448 |
| 2 | `odor_f` | 0.0670 |
| 3 | `gill-size_n` | 0.0633 |
| 4 | `gill-size_b` | 0.0498 |
| 5 | `spore-print-color_h` | 0.0482 |
| 6 | `stalk-surface-below-ring_k` | 0.0475 |
| 7 | `stalk-surface-above-ring_k` | 0.0383 |
| 8 | `gill-color_b` | 0.0371 |
| 9 | `ring-type_p` | 0.0357 |
| 10 | `bruises_f` | 0.0270 |

### Random Forest (Without odor)

| Rank | One-Hot Feature | Importance |
| ---: | :--- | ---: |
| 1 | `gill-size_n` | 0.0859 |
| 2 | `stalk-surface-above-ring_k` | 0.0691 |
| 3 | `gill-size_b` | 0.0668 |
| 4 | `ring-type_p` | 0.0542 |
| 5 | `spore-print-color_h` | 0.0464 |
| 6 | `gill-color_b` | 0.0417 |
| 7 | `stalk-surface-below-ring_k` | 0.0390 |
| 8 | `stalk-surface-above-ring_s` | 0.0341 |
| 9 | `bruises_f` | 0.0337 |
| 10 | `ring-type_l` | 0.0319 |

## 6. Generated Plots and Rules

- [Model Comparison](model_comparison.png)
- [Confusion Matrices](confusion_matrices.png)
- [Feature Importances](feature_importances.png)
- Decision tree rules: `models/decision_tree_all_features_rules.txt` and `models/decision_tree_no_odor_rules.txt` (no model weight files are saved).
