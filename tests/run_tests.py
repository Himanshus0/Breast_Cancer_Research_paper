#!/usr/bin/env python3
# =============================================================================
# tests/run_tests.py  –  Standalone validation (no pytest required)
# =============================================================================

import sys, os
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)

import config
from src.data_loader import load_all
from src.models      import train_and_evaluate
from sklearn.preprocessing import StandardScaler

PASS = "✅ PASS"
FAIL = "❌ FAIL"
results_log = []

def check(name, condition, detail=""):
    status = PASS if condition else FAIL
    msg = f"  {status}  {name}"
    if detail: msg += f"  [{detail}]"
    print(msg)
    results_log.append(condition)
    return condition

print("=" * 65)
print("  Validation Suite – Uddin et al. (2023) Reproduction")
print("=" * 65)

# ── Load data ──────────────────────────────────────────────────────────────
print("\n[DATA CHECKS]")
data = load_all()
y = data["y"]
vc = y.value_counts()

check("Total samples = 569",           len(y) == 569,
      f"got {len(y)}")
check("Feature count = 30",            data["X_raw"].shape[1] == 30,
      f"got {data['X_raw'].shape[1]}")
check("Benign count = 357",            vc.get(1, 0) == 357,
      f"got {vc.get(1,0)}")
check("Malignant count = 212",         vc.get(0, 0) == 212,
      f"got {vc.get(0,0)}")
check("No missing values",             data["X_raw"].isnull().sum().sum() == 0)
check("Train size ≈ 426",              420 <= len(data["y_train"]) <= 430,
      f"got {len(data['y_train'])}")
check("Test  size ≈ 143",              139 <= len(data["y_test"]) <= 150,
      f"got {len(data['y_test'])}")
check(f"PCA components = {config.N_PCA_COMPONENTS}",
      data["X_train_pca"].shape[1] == config.N_PCA_COMPONENTS,
      f"got {data['X_train_pca'].shape[1]}")

# ── Train before optimisation ─────────────────────────────────────────────
print("\n[MODEL CHECKS – BEFORE OPTIMISATION]")
sc   = StandardScaler()
X_tr = sc.fit_transform(data["X_train_raw"])
X_te = sc.transform(data["X_test_raw"])

print("  Training … (this takes ~15 s)")
res_before = train_and_evaluate(X_tr, X_te,
                                 data["y_train"], data["y_test"],
                                 use_pca=False)

check("All 11 classifiers present",
      all(n in res_before for n in config.CLASSIFIER_ORDER))

ncc_acc = res_before["NCC"]["accuracy"]
vc_acc  = res_before["VC"]["accuracy"]
check(f"NCC accuracy within ±5% of paper 89.51%  (got {ncc_acc:.2f}%)",
      abs(ncc_acc - 89.51) < 5.0)
check(f"VC  accuracy within ±5% of paper 96.50%  (got {vc_acc:.2f}%)",
      abs(vc_acc - 96.50)  < 5.0)

# ── Train after optimisation ──────────────────────────────────────────────
print("\n[MODEL CHECKS – AFTER OPTIMISATION (PCA-16)]")
print("  Training … (this takes ~10 s)")
res_after = train_and_evaluate(data["X_train_pca"], data["X_test_pca"],
                                data["y_train"],    data["y_test"],
                                use_pca=True)

vc_after = res_after["VC"]["accuracy"]
check(f"VC accuracy ≥ 95%  (got {vc_after:.2f}%,  paper: 98.77%)",
      vc_after >= 95.0)
check("Confusion matrices are 2×2",
      all(res_after[n]["cm"].shape == (2,2) for n in config.CLASSIFIER_ORDER))
check("All metrics in (0, 100]",
      all(0 < res_after[n][m] <= 100
          for n in config.CLASSIFIER_ORDER
          for m in ["accuracy","precision","recall","f1"]))
check("ROC AUC > 0.5 for classifiers with probability support",
      all(res_after[n]["roc_auc"] is None or res_after[n]["roc_auc"] > 0.5
          for n in config.CLASSIFIER_ORDER))
check("VC improves or maintains accuracy after PCA (within -2%)",
      res_after["VC"]["accuracy"] >= res_before["VC"]["accuracy"] - 2.0)

# ── Summary ───────────────────────────────────────────────────────────────
n_pass = sum(results_log)
n_fail = len(results_log) - n_pass
print("\n" + "=" * 65)
print(f"  Results: {n_pass}/{len(results_log)} passed  "
      f"({'ALL PASSED ✅' if n_fail == 0 else f'{n_fail} FAILED ❌'})")
print("=" * 65)

# ── Print comparison with paper ───────────────────────────────────────────
print("\n── Accuracy comparison with paper ────────────────────────────")
paper_after = {
    "SVM":98.07,"RF":94.20,"KNN":96.84,"DT":94.20,"NB":91.04,
    "LR":98.42,"AB":96.31,"GB":95.78,"MLP":97.54,"NCC":93.15,"VC":98.77
}
print(f"  {'Clf':5s}  {'Our':>8s}  {'Paper':>8s}  {'Δ':>8s}")
print(f"  {'-'*5}  {'-'*8}  {'-'*8}  {'-'*8}")
for name in config.CLASSIFIER_ORDER:
    our   = res_after[name]["accuracy"]
    paper = paper_after.get(name, float("nan"))
    delta = our - paper
    print(f"  {name:5s}  {our:8.2f}  {paper:8.2f}  {delta:+8.2f}")

sys.exit(0 if n_fail == 0 else 1)
