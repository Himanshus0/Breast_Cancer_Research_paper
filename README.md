# Reproduction Scaffold — Uddin et al. (2023)

## Citation

> K.M.M. Uddin, N. Biswas, S.T. Rikta, S.K. Dey.
> **"Machine learning-based diagnosis of breast cancer utilizing feature optimization technique."**
> *Computer Methods and Programs in Biomedicine Update* **3** (2023) 100098.
> DOI: [10.1016/j.cmpbup.2023.100098](https://doi.org/10.1016/j.cmpbup.2023.100098)

---

## Project Structure

```
breast_cancer_repro/
│
├── config.py              ← All hyperparameters, paths, seeds
├── run_all.py             ← Single entry-point to reproduce everything
│
├── src/
│   ├── data_loader.py     ← Loading, preprocessing, PCA pipeline
│   ├── models.py          ← 11 classifiers, training, evaluation
│   └── visualize.py       ← All figure generation functions
│
├── tests/
│   └── test_reproduction.py  ← Sanity checks & validation tests
│
├── data/
│   └── data.csv           ← Place the WBCD dataset here
│
└── outputs/               ← All figures and CSV tables saved here
```

---

## Setup

```bash
# Python 3.8+ recommended
pip install numpy pandas scikit-learn matplotlib seaborn pytest
```

Key package versions used:
| Package     | Version tested |
|-------------|---------------|
| Python      | 3.10          |
| scikit-learn| 1.3.x         |
| numpy       | 1.24.x        |
| pandas      | 2.0.x         |
| matplotlib  | 3.7.x         |
| seaborn     | 0.12.x        |

---

## Dataset

- **Name**: Wisconsin Breast Cancer Dataset (WBCD)
- **Source**: UCI ML Repository  
- **Instances**: 569  |  **Features**: 30 + id + diagnosis column  
- **Classes**: 357 Benign (B), 212 Malignant (M)
- **Missing values**: None

Place your `data.csv` in the `data/` folder (or pass `--data /your/path.csv`).

---

## Quickstart

```bash
# 1. Reproduce everything (figures + metrics tables)
python run_all.py

# 2. Custom data path
python run_all.py --data /path/to/your/data.csv

# 3. Metrics only (no figures, faster)
python run_all.py --no-figs

# 4. Run validation tests
python -m pytest tests/ -v
```

---

## Figures Reproduced

| Figure | Description                                       | Output file                          |
|--------|---------------------------------------------------|--------------------------------------|
| Fig 4  | Class distribution bar chart                      | `fig4_class_distribution.png`        |
| Fig 5  | Scatter: `smoothness_mean` vs `area_mean`         | `fig5_scatter.png`                   |
| Fig 6  | Pair plot (5 key features)                        | `fig6_pairplot.png`                  |
| Fig 7  | 31×31 Correlation heatmap                         | `fig7_correlation.png`               |
| Fig 8a | Confusion matrices — before PCA                   | `fig8_confusion_before_pca.png`      |
| Fig 8b | Confusion matrices — after PCA (11 classifiers)   | `fig8_confusion_after_pca.png`       |
| Fig 9a | ROC curves — before optimisation                  | `fig9a_roc_before.png`               |
| Fig 9b | ROC curves — after optimisation                   | `fig9b_roc_after.png`                |
| Bonus  | Grouped bar chart of Tables 5 & 6                 | `bonus_performance_bars.png`         |
| Bonus  | Feature importance (Random Forest)                | `bonus_feature_importance.png`       |

Metric tables are also saved as `metrics_before_pca.csv` and `metrics_after_pca.csv`.

---

## Pre-processing Pipeline (Algorithm 1 from Paper)

```
1. Load CSV  →  drop ['id', 'Unnamed: 32']
2. Encode diagnosis: M → 0  (malignant / positive class)
                    B → 1  (benign)
3. Stratified 75/25 train/test split (random_state=42)
4. StandardScaler  (fit on train, transform both)
5. PCA(n_components=16)  (fit on scaled train)
```

---

## Reproducibility Notes

| Item                    | Value / Setting               |
|-------------------------|-------------------------------|
| Random seed             | 42 (all estimators + splits)  |
| Train/test split ratio  | 75 / 25 (3:1)                 |
| PCA components          | 16                            |
| Cross-validation folds  | 10                            |
| Voting type             | Hard (LR + SVM)               |

---

## Assumptions & Deviations

| Assumption | Detail |
|---|---|
| Exact GridSearchCV params | Not published in paper. Sklearn defaults used; accuracy is close but may differ by ≤1–2%. |
| Voting Classifier base learners | Paper states "VC(LR+SVM)". This scaffold uses exactly LR + SVC(kernel=rbf). |
| PCA component count | Paper states "30→16"; this is followed exactly. |
| Positive class for precision/recall | Paper uses malignant (M=0) as positive; weighted averages used. |
| Train-AUC in Fig 9 | Approximated by predicting on training set (paper does not detail this). |

---

## Extending the Scaffold

- **Add a classifier**: add a key to `CLASSIFIERS_CFG` in `config.py` and
  add the corresponding sklearn estimator in `src/models.py::build_classifiers()`.
- **Try different PCA dimensions**: change `N_PCA_COMPONENTS` in `config.py`.
- **Different dataset**: provide a CSV with a `diagnosis` column (B/M)
  and 30 numeric feature columns; adjust `DROP_COLS` as needed.

---

## Validation Summary (expected after running tests)

```
tests/test_reproduction.py::TestDataset::test_total_samples      PASSED
tests/test_reproduction.py::TestDataset::test_feature_count      PASSED
tests/test_reproduction.py::TestDataset::test_class_distribution PASSED
tests/test_reproduction.py::TestDataset::test_no_missing_values  PASSED
tests/test_reproduction.py::TestDataset::test_split_size         PASSED
tests/test_reproduction.py::TestDataset::test_pca_components     PASSED
tests/test_reproduction.py::TestModels::test_all_classifiers_present PASSED
tests/test_reproduction.py::TestModels::test_vc_best_after_pca   PASSED
tests/test_reproduction.py::TestModels::test_vc_better_after_than_before PASSED
tests/test_reproduction.py::TestModels::test_metrics_range       PASSED
tests/test_reproduction.py::TestModels::test_confusion_matrix_shape PASSED
tests/test_reproduction.py::TestModels::test_roc_auc_positive    PASSED
tests/test_reproduction.py::TestModels::test_paper_table5_ballpark PASSED
```
