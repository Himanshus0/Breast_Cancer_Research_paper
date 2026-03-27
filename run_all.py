#!/usr/bin/env python3
# =============================================================================
# run_all.py  –  Full reproduction pipeline for Uddin et al. 2023
#
# Usage:
#   python run_all.py                   # uses default DATA_PATH from config.py
#   python run_all.py --data /path/to/data.csv
#
# Outputs  (all saved to outputs/)
#   fig4_class_distribution.png
#   fig5_scatter.png
#   fig6_pairplot.png
#   fig7_correlation.png
#   fig8_confusion_before_pca.png
#   fig8_confusion_after_pca.png
#   fig9a_roc_before.png
#   fig9b_roc_after.png
#   bonus_performance_bars.png
#   bonus_feature_importance.png
#   metrics_before_pca.csv
#   metrics_after_pca.csv
# =============================================================================

import argparse, sys, os, time
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from src.data_loader import load_all
from src.models      import train_and_evaluate
from src.visualize   import (fig4_class_distribution, fig5_scatter,
                              fig6_pairplot, fig7_correlation,
                              fig8_confusion_matrices, fig9_roc_curves,
                              bonus_performance_bars, bonus_feature_importance)


# ── CLI ───────────────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser(description="Reproduce Uddin et al. 2023")
parser.add_argument("--data", default=config.DATA_PATH,
                    help="Path to WBCD CSV (default: config.DATA_PATH)")
parser.add_argument("--no-figs", action="store_true",
                    help="Skip figure generation (metrics only)")
args = parser.parse_args()


# ── 1. Load & pre-process ─────────────────────────────────────────────────────

print("=" * 70)
print("  Breast Cancer ML Reproduction – Uddin et al. (2023)")
print("=" * 70)
print(f"\n[1/5] Loading data from: {args.data}")

data = load_all(args.data)
print(f"      Dataset shape   : {data['X_raw'].shape}  (expected 569×30)")
print(f"      Class counts    : {data['y'].value_counts().to_dict()}")
print(f"      Train PCA shape : {data['X_train_pca'].shape}")
print(f"      Test  PCA shape : {data['X_test_pca'].shape}")


# ── 2. EDA figures (Figs 4–7) ────────────────────────────────────────────────

if not args.no_figs:
    print("\n[2/5] Generating EDA figures (Fig 4, 5, 6, 7) …")
    fig4_class_distribution(data["y"])
    fig5_scatter(data["X_raw"], data["y"])
    fig6_pairplot(data["X_raw"], data["y"])
    fig7_correlation(data["X_raw"], data["y"])
    print("      EDA figures saved.")


# ── 3. Train BEFORE optimisation (raw, scaled only) ──────────────────────────

print("\n[3/5] Training classifiers – BEFORE feature optimisation (raw scaled) …")
t0 = time.time()

from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
X_tr_s = sc.fit_transform(data["X_train_raw"])
X_te_s = sc.transform(data["X_test_raw"])

results_before = train_and_evaluate(
    X_tr_s, X_te_s,
    data["y_train"], data["y_test"],
    use_pca=False,
)
print(f"      Done in {time.time()-t0:.1f}s")


# ── 4. Train AFTER optimisation (StandardScaler + PCA) ───────────────────────

print("\n[4/5] Training classifiers – AFTER feature optimisation (PCA-16) …")
t0 = time.time()

results_after = train_and_evaluate(
    data["X_train_pca"], data["X_test_pca"],
    data["y_train"], data["y_test"],
    use_pca=True,
)
print(f"      Done in {time.time()-t0:.1f}s")


# ── 5. Print comparison tables ────────────────────────────────────────────────

def _make_table(results: dict) -> pd.DataFrame:
    rows = []
    for name in config.CLASSIFIER_ORDER:
        if name not in results: continue
        r = results[name]
        rows.append({
            "Method"   : name,
            "Precision": r["precision"],
            "Recall"   : r["recall"],
            "F1"       : r["f1"],
            "Accuracy" : r["accuracy"],
            "Error"    : r["error"],
        })
    return pd.DataFrame(rows).set_index("Method")

tbl_before = _make_table(results_before)
tbl_after  = _make_table(results_after)

print("\n── Table 5: Before optimisation ─────────────────────────────────")
print(tbl_before.to_string())
print("\n── Table 6: After optimisation (PCA-16) ─────────────────────────")
print(tbl_after.to_string())

# Save tables
tbl_before.to_csv(os.path.join(config.OUTPUT_DIR, "metrics_before_pca.csv"))
tbl_after.to_csv (os.path.join(config.OUTPUT_DIR, "metrics_after_pca.csv"))
print(f"\n      Metrics saved to {config.OUTPUT_DIR}/")


# ── 6. Model figures (Figs 8–9 + bonus) ──────────────────────────────────────

if not args.no_figs:
    print("\n[5/5] Generating model figures (Fig 8, 9, bonus) …")

    fig8_confusion_matrices(results_before, suffix="before_pca")
    fig8_confusion_matrices(results_after,  suffix="after_pca")

    fig9_roc_curves(
        results_before, results_after,
        X_tr_s,                  X_te_s,
        data["y_train"],         data["y_test"],
        data["X_train_pca"],     data["X_test_pca"],
    )

    bonus_performance_bars(results_before, results_after)
    bonus_feature_importance(results_before, data["feature_names"])

    print("      All figures saved.")


# ── Done ──────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print(f"  Reproduction complete.  All outputs in: {config.OUTPUT_DIR}/")
print("=" * 70)
