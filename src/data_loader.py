# =============================================================================
# src/data_loader.py  –  Data loading & pre-processing
# =============================================================================
"""
Pre-processing follows Algorithm 1 from the paper:
  1. Load CSV, drop id and unnamed columns
  2. Encode diagnosis: M→0 (malignant), B→1 (benign)
  3. Split 3:1 (train/test, stratified)
  4. Apply StandardScaler
  5. Apply PCA (30 → 16 components)
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing   import StandardScaler
from sklearn.decomposition   import PCA

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


# ── helpers ──────────────────────────────────────────────────────────────────

def load_raw(path: str = config.DATA_PATH) -> pd.DataFrame:
    """Load raw CSV, clean trailing empty column."""
    df = pd.read_csv(path)
    # drop id + unnamed trailing column
    df = df.drop(columns=[c for c in config.DROP_COLS if c in df.columns],
                 errors="ignore")
    return df


def preprocess(df: pd.DataFrame):
    """
    Returns
    -------
    X_raw      : DataFrame – features before scaling (for EDA)
    y          : Series    – integer labels (M=0, B=1)
    feature_names : list of 30 original feature names
    """
    df = df.copy()
    df[config.TARGET_COL] = df[config.TARGET_COL].map(config.LABEL_MAP)
    y  = df[config.TARGET_COL]
    X  = df.drop(columns=[config.TARGET_COL])
    return X, y, list(X.columns)


def get_splits(X: pd.DataFrame, y: pd.Series):
    """Stratified 75/25 split (paper: 3:1 ratio)."""
    return train_test_split(
        X, y,
        test_size    = config.TEST_SIZE,
        random_state = config.RANDOM_SEED,
        stratify     = y,
    )


def scale_and_pca(X_train, X_test):
    """
    Returns
    -------
    X_tr_pca, X_te_pca : np.ndarray  – 16-component PCA-transformed data
    scaler, pca         : fitted objects (reusable for inference)
    """
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_te_s = scaler.transform(X_test)

    pca     = PCA(n_components=config.N_PCA_COMPONENTS,
                  random_state=config.RANDOM_SEED)
    X_tr_p  = pca.fit_transform(X_tr_s)
    X_te_p  = pca.transform(X_te_s)

    return X_tr_p, X_te_p, scaler, pca


# ── convenience entry-point ───────────────────────────────────────────────────

def load_all(path: str = config.DATA_PATH):
    """
    Returns a dict with everything needed downstream:
      raw_df, X_raw, y, X_train_raw, X_test_raw, y_train, y_test,
      X_train_pca, X_test_pca, scaler, pca, feature_names
    """
    raw_df = load_raw(path)
    X_raw, y, feature_names = preprocess(raw_df)

    X_train_raw, X_test_raw, y_train, y_test = get_splits(X_raw, y)
    X_train_pca, X_test_pca, scaler, pca = scale_and_pca(X_train_raw, X_test_raw)

    return dict(
        raw_df       = raw_df,
        X_raw        = X_raw,
        y            = y,
        X_train_raw  = X_train_raw,
        X_test_raw   = X_test_raw,
        y_train      = y_train,
        y_test       = y_test,
        X_train_pca  = X_train_pca,
        X_test_pca   = X_test_pca,
        scaler       = scaler,
        pca          = pca,
        feature_names= feature_names,
    )


if __name__ == "__main__":
    data = load_all()
    print("Raw shape :", data["X_raw"].shape)           # (569, 30)
    print("Train PCA :", data["X_train_pca"].shape)     # (426, 16)
    print("Test  PCA :", data["X_test_pca"].shape)      # (143, 16)
    print("Class dist:", data["y"].value_counts().to_dict())  # {1:357, 0:212}
