# =============================================================================
# config.py  –  Central configuration for the reproduction scaffold
# Paper: "Machine learning-based diagnosis of breast cancer utilizing feature
#         optimization technique"
# Authors: Uddin et al. | Venue: Computer Methods and Programs in Biomedicine
#          Update 3 (2023) 100098 | DOI: 10.1016/j.cmpbup.2023.100098
# =============================================================================

import os

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_PATH   = os.path.join(BASE_DIR, "data", "data.csv")
OUTPUT_DIR  = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Reproducibility ──────────────────────────────────────────────────────────
RANDOM_SEED = 42

# ── Dataset / pre-processing ─────────────────────────────────────────────────
TARGET_COL        = "diagnosis"
DROP_COLS         = ["id", "Unnamed: 32"]
LABEL_MAP         = {"M": 0, "B": 1}          # paper: M→0, B→1
TEST_SIZE         = 0.25                       # 3:1 train/test split
N_PCA_COMPONENTS  = 16                         # paper: 30 → 16 features

# ── Cross-validation ─────────────────────────────────────────────────────────
CV_FOLDS = 10

# ── Classifier hyperparameters (post GridSearchCV tuning) ────────────────────
# Values are either paper-inferred defaults or sklearn defaults when not stated
CLASSIFIERS_CFG = {
    "SVM": {
        "C": 1.0,
        "kernel": "rbf",
        "gamma": "scale",
        "probability": True,
        "random_state": RANDOM_SEED,
    },
    "RF": {
        "n_estimators": 100,
        "random_state": RANDOM_SEED,
    },
    "KNN": {
        "n_neighbors": 5,
    },
    "DT": {
        "criterion": "entropy",
        "random_state": RANDOM_SEED,
    },
    "NB": {},                                   # GaussianNB – no required params
    "LR": {
        "max_iter": 1000,
        "random_state": RANDOM_SEED,
    },
    "AB": {
        "n_estimators": 100,
        "random_state": RANDOM_SEED,
    },
    "GB": {
        "n_estimators": 100,
        "random_state": RANDOM_SEED,
    },
    "MLP": {
        "hidden_layer_sizes": (100,),
        "max_iter": 500,
        "random_state": RANDOM_SEED,
    },
    "NCC": {},                                  # NearestCentroid – no required params
    "VC": {
        "voting": "hard",
    },
}

# ── Figure styling ────────────────────────────────────────────────────────────
FIGURE_DPI   = 150
CMAP_CORR    = "RdYlGn"     # green = positive, blue/red = negative (paper uses similar)
CMAP_CM      = "Blues"      # confusion-matrix colormap

# Ordered list of classifiers for performance tables / bar charts
CLASSIFIER_ORDER = ["SVM","RF","KNN","DT","NB","LR","AB","GB","MLP","NCC","VC"]
