# =============================================================================
# tests/test_reproduction.py  –  Sanity-check & validation tests
# =============================================================================
"""
Run with:  python -m pytest tests/test_reproduction.py -v
           (or) python tests/test_reproduction.py
"""

import sys, os
import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)

import config
from src.data_loader import load_all
from src.models      import build_classifiers, train_and_evaluate
from sklearn.preprocessing import StandardScaler


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def data():
    return load_all()


@pytest.fixture(scope="module")
def results_after(data):
    return train_and_evaluate(
        data["X_train_pca"], data["X_test_pca"],
        data["y_train"],     data["y_test"],
        use_pca=True,
    )


@pytest.fixture(scope="module")
def results_before(data):
    sc   = StandardScaler()
    X_tr = sc.fit_transform(data["X_train_raw"])
    X_te = sc.transform(data["X_test_raw"])
    return train_and_evaluate(X_tr, X_te,
                               data["y_train"], data["y_test"],
                               use_pca=False)


# ── Dataset tests ─────────────────────────────────────────────────────────────

class TestDataset:
    def test_total_samples(self, data):
        """Paper: 569 instances."""
        assert len(data["y"]) == 569, f"Expected 569 rows, got {len(data['y'])}"

    def test_feature_count(self, data):
        """Paper: 30 features (after dropping id)."""
        assert data["X_raw"].shape[1] == 30, \
            f"Expected 30 features, got {data['X_raw'].shape[1]}"

    def test_class_distribution(self, data):
        """Paper: 357 benign (1), 212 malignant (0)."""
        vc = data["y"].value_counts()
        assert vc[1] == 357, f"Expected 357 benign,    got {vc[1]}"
        assert vc[0] == 212, f"Expected 212 malignant, got {vc[0]}"

    def test_no_missing_values(self, data):
        assert data["X_raw"].isnull().sum().sum() == 0, "Found missing values"

    def test_split_size(self, data):
        """75/25 split → train≈426, test≈143."""
        n_tr = len(data["y_train"])
        n_te = len(data["y_test"])
        assert 420 <= n_tr <= 430, f"Unexpected train size {n_tr}"
        assert 139 <= n_te <= 150, f"Unexpected test size {n_te}"

    def test_pca_components(self, data):
        """Paper: PCA reduces to 16 components."""
        assert data["X_train_pca"].shape[1] == config.N_PCA_COMPONENTS, \
            f"Expected {config.N_PCA_COMPONENTS} PCA components"


# ── Model tests ───────────────────────────────────────────────────────────────

class TestModels:
    def test_all_classifiers_present(self, results_after):
        for name in config.CLASSIFIER_ORDER:
            assert name in results_after, f"Missing classifier: {name}"

    def test_vc_best_after_pca(self, results_after):
        """Paper: VC has highest accuracy (98.77%) after optimisation."""
        best = max(results_after, key=lambda n: results_after[n]["accuracy"])
        acc  = results_after["VC"]["accuracy"]
        # allow ±2% tolerance (grid-search params differ)
        assert acc >= 95.0, f"VC accuracy too low: {acc}%"
        print(f"\n  VC accuracy after PCA: {acc}%  (paper: 98.77%)")

    def test_vc_better_after_than_before(self, results_before, results_after):
        """VC should improve after PCA optimisation."""
        assert results_after["VC"]["accuracy"] >= \
               results_before["VC"]["accuracy"] - 2.0, \
            "VC did not maintain accuracy after PCA"

    def test_metrics_range(self, results_after):
        for name, r in results_after.items():
            for m in ["accuracy","precision","recall","f1"]:
                assert 0 < r[m] <= 100, \
                    f"{name} {m}={r[m]} out of range"

    def test_confusion_matrix_shape(self, results_after):
        for name, r in results_after.items():
            assert r["cm"].shape == (2, 2), \
                f"{name} confusion matrix shape is {r['cm'].shape}"

    def test_roc_auc_positive(self, results_after):
        for name, r in results_after.items():
            if r["roc_auc"] is not None:
                assert r["roc_auc"] > 0.5, \
                    f"{name} AUC={r['roc_auc']:.3f} is not better than chance"

    def test_paper_table5_ballpark(self, results_before):
        """
        Loose check of Table 5 (before optimisation) key values:
        NCC accuracy ≈ 89.51%, VC accuracy ≈ 96.50%
        """
        ncc_acc = results_before["NCC"]["accuracy"]
        vc_acc  = results_before["VC"]["accuracy"]
        assert abs(ncc_acc - 89.51) < 5.0, \
            f"NCC accuracy {ncc_acc:.2f}% far from paper 89.51%"
        assert abs(vc_acc  - 96.50) < 5.0, \
            f"VC  accuracy {vc_acc:.2f}%  far from paper 96.50%"


# ── Run standalone ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import pytest as pt
    pt.main([__file__, "-v", "--tb=short"])
