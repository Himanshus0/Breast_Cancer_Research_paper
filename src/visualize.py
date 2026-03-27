# =============================================================================
# src/visualize.py  –  Reproduce Figures 4-9 from Uddin et al. 2023
# =============================================================================
"""
Figures reproduced
──────────────────
Fig 4  : Class distribution bar chart (Benign=357, Malignant=212)
Fig 5  : Scatter plot  smoothness_mean vs area_mean  (coloured by diagnosis)
Fig 6  : Pair plot  [radius_mean, texture_mean, perimeter_mean,
                     area_mean, smoothness_mean]
Fig 7  : Full correlation heatmap (30 × 30)
Fig 8  : Confusion matrices for all 11 classifiers (after PCA optimisation)
Fig 9  : ROC curves – before optimisation (a) and after (b)
Bonus  : Grouped bar chart of performance metrics (Tables 5 & 6)
"""

import os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.metrics import roc_curve, auc

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config

warnings.filterwarnings("ignore")

# ── colour palette matching paper ────────────────────────────────────────────
BLUE   = "#4472C4"
GREEN  = "#70AD47"
RED    = "#FF0000"
PINK   = "#FF69B4"


# ─────────────────────────────────────────────────────────────────────────────
# Fig 4 – Class distribution
# ─────────────────────────────────────────────────────────────────────────────

def fig4_class_distribution(y: pd.Series, save: bool = True):
    counts = y.value_counts().sort_index()          # 0=M, 1=B
    labels = ["Benign", "Malignant"]
    values = [counts.get(1, 0), counts.get(0, 0)]  # B first (paper order)

    fig, ax = plt.subplots(figsize=(6, 5))
    bars = ax.bar(labels, values, color=[BLUE, GREEN], width=0.5, edgecolor="black")
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 4,
                str(v), ha="center", va="bottom", fontsize=13, fontweight="bold")

    ax.set_title("Types of Breast Cancer", fontsize=15, fontweight="bold")
    ax.set_xlabel("Cancer",  fontsize=12)
    ax.set_ylabel("Count",   fontsize=12)
    ax.set_ylim(0, max(values) * 1.15)
    plt.tight_layout()

    if save:
        path = os.path.join(config.OUTPUT_DIR, "fig4_class_distribution.png")
        fig.savefig(path, dpi=config.FIGURE_DPI)
        print(f"  Saved → {path}")
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Fig 5 – Scatter plot: smoothness_mean vs area_mean
# ─────────────────────────────────────────────────────────────────────────────

def fig5_scatter(X_raw: pd.DataFrame, y: pd.Series, save: bool = True):
    df = X_raw.copy()
    df["diagnosis"] = y.values

    fig, ax = plt.subplots(figsize=(6, 5))
    for label, colour in [(0, RED), (1, BLUE)]:
        mask = df["diagnosis"] == label
        ax.scatter(df.loc[mask, "area_mean"],
                   df.loc[mask, "smoothness_mean"],
                   c=colour, s=18, alpha=0.7, label=str(label))

    ax.set_xlabel("area_mean",        fontsize=11)
    ax.set_ylabel("smoothness_mean",  fontsize=11)
    ax.legend(title="diagnosis", fontsize=9)
    plt.tight_layout()

    if save:
        path = os.path.join(config.OUTPUT_DIR, "fig5_scatter.png")
        fig.savefig(path, dpi=config.FIGURE_DPI)
        print(f"  Saved → {path}")
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Fig 6 – Pair plot (5 features)
# ─────────────────────────────────────────────────────────────────────────────

def fig6_pairplot(X_raw: pd.DataFrame, y: pd.Series, save: bool = True):
    cols = ["radius_mean", "texture_mean", "perimeter_mean",
            "area_mean", "smoothness_mean"]
    df = X_raw[cols].copy()
    df["diagnosis"] = y.values

    palette = {0: RED, 1: BLUE}
    g = sns.pairplot(df, hue="diagnosis", palette=palette,
                     plot_kws={"s": 15, "alpha": 0.6},
                     diag_kind="kde")
    g.fig.suptitle("Pair Plot of Key Features", y=1.01, fontsize=13)

    if save:
        path = os.path.join(config.OUTPUT_DIR, "fig6_pairplot.png")
        g.fig.savefig(path, dpi=config.FIGURE_DPI, bbox_inches="tight")
        print(f"  Saved → {path}")
    return g.fig


# ─────────────────────────────────────────────────────────────────────────────
# Fig 7 – Correlation heatmap
# ─────────────────────────────────────────────────────────────────────────────

def fig7_correlation(X_raw: pd.DataFrame, y: pd.Series, save: bool = True):
    df = X_raw.copy()
    df["diagnosis"] = y.values
    corr = df.corr()

    fig, ax = plt.subplots(figsize=(18, 15))
    mask = np.zeros_like(corr, dtype=bool)   # show full matrix (as in paper)
    sns.heatmap(corr, ax=ax, annot=True, fmt=".2f", linewidths=0.3,
                cmap=config.CMAP_CORR, center=0,
                annot_kws={"size": 5}, cbar_kws={"shrink": 0.6})
    ax.set_title("Correlation with each feature", fontsize=14, fontweight="bold")
    plt.xticks(rotation=90, fontsize=6)
    plt.yticks(rotation=0,  fontsize=6)
    plt.tight_layout()

    if save:
        path = os.path.join(config.OUTPUT_DIR, "fig7_correlation.png")
        fig.savefig(path, dpi=config.FIGURE_DPI, bbox_inches="tight")
        print(f"  Saved → {path}")
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Fig 8 – Confusion matrices (11 classifiers, 2×6 grid)
# ─────────────────────────────────────────────────────────────────────────────

def fig8_confusion_matrices(results: dict, save: bool = True,
                             suffix: str = "after_pca"):
    names  = config.CLASSIFIER_ORDER
    n      = len(names)
    ncols  = 2
    nrows  = (n + 1) // ncols

    # Full-name labels for titles
    full_names = {
        "SVM":"Support Vector Machine (SVM)",
        "RF" :"Random Forest (RF)",
        "KNN":"K-nearest neighbors (KNN)",
        "DT" :"Decision Tree (DT)",
        "NB" :"Naïve Bayes (NB)",
        "LR" :"Logistic Regression (LR)",
        "AB" :"AdaBoost (AB)",
        "GB" :"Gradient Boosting (GB)",
        "MLP":"Multilayer Perceptron (MLP)",
        "NCC":"Nearest Centroid (NCC)",
        "VC" :"Voting Classifier (VC)",
    }

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(ncols * 5.5, nrows * 4.5))
    axes = axes.flatten()

    for i, name in enumerate(names):
        ax = axes[i]
        cm = results[name]["cm"]
        # VC cm rows/cols: rows = truth [Malignant(0), Benign(1)]
        sns.heatmap(cm, annot=True, fmt="d", cmap=config.CMAP_CM,
                    ax=ax, cbar=True, linewidths=0.5,
                    xticklabels=["Malignant","Benign"],
                    yticklabels=["Malignant","Benign"])
        ax.set_title(full_names[name], fontsize=10, color=BLUE, fontweight="bold")
        ax.set_xlabel("Prediction", fontsize=9)
        ax.set_ylabel("Truth",      fontsize=9)

    # hide any leftover axes
    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(f"Confusion Matrices ({suffix})", fontsize=14,
                 fontweight="bold", y=1.01)
    plt.tight_layout()

    if save:
        path = os.path.join(config.OUTPUT_DIR, f"fig8_confusion_{suffix}.png")
        fig.savefig(path, dpi=config.FIGURE_DPI, bbox_inches="tight")
        print(f"  Saved → {path}")
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Fig 9 – ROC curves (before / after optimisation)
# ─────────────────────────────────────────────────────────────────────────────

def fig9_roc_curves(results_before: dict, results_after: dict,
                    X_train_raw,  X_test_raw,  y_train, y_test,
                    X_train_pca,  X_test_pca,
                    save: bool = True):
    """
    Paper shows separate Train-AUC and Test-AUC lines per classifier.
    We approximate Train-AUC by predicting on the training set.
    """
    def _plot_roc_grid(results, X_train, X_test, y_train, y_test,
                       title_suffix, fname):
        names = [n for n in config.CLASSIFIER_ORDER if n in results]
        ncols = 2
        nrows = (len(names) + 1) // ncols
        fig, axes = plt.subplots(nrows, ncols,
                                 figsize=(ncols * 5, nrows * 4))
        axes = axes.flatten()

        for i, name in enumerate(names):
            ax  = axes[i]
            clf = results[name]["clf"]

            def _get_scores(clf, X):
                if hasattr(clf, "predict_proba"):
                    return clf.predict_proba(X)[:, 1]
                elif hasattr(clf, "decision_function"):
                    return clf.decision_function(X)
                else:
                    return clf.predict(X).astype(float)

            # Test ROC
            fpr_te, tpr_te, _ = roc_curve(y_test,  _get_scores(clf, X_test))
            auc_te = auc(fpr_te, tpr_te)

            # Train ROC
            fpr_tr, tpr_tr, _ = roc_curve(y_train, _get_scores(clf, X_train))
            auc_tr = auc(fpr_tr, tpr_tr)

            ax.plot(fpr_tr, tpr_tr, color=PINK,  lw=1.8,
                    label=f"Train AUC : {auc_tr:.3f}")
            ax.plot(fpr_te, tpr_te, color=GREEN, lw=1.8,
                    label=f"Test AUC  : {auc_te:.3f}")
            ax.plot([0,1],[0,1], "b--", lw=1, alpha=0.5)
            ax.set_xlim([0,1]); ax.set_ylim([0,1.02])
            ax.set_xlabel("False Positive Rate", fontsize=8)
            ax.set_ylabel("True Positive Rate",  fontsize=8)
            ax.set_title(f"{name} ROC Curve", fontsize=9, color=BLUE)
            ax.legend(fontsize=7)

        for j in range(len(names), len(axes)):
            axes[j].set_visible(False)

        fig.suptitle(f"ROC Curves – {title_suffix}", fontsize=12,
                     fontweight="bold", y=1.01)
        plt.tight_layout()

        if save:
            path = os.path.join(config.OUTPUT_DIR, fname)
            fig.savefig(path, dpi=config.FIGURE_DPI, bbox_inches="tight")
            print(f"  Saved → {path}")
        return fig

    fig_a = _plot_roc_grid(
        results_before, X_train_raw, X_test_raw, y_train, y_test,
        "Before Optimisation", "fig9a_roc_before.png")

    fig_b = _plot_roc_grid(
        results_after,  X_train_pca, X_test_pca, y_train, y_test,
        "After Optimisation",  "fig9b_roc_after.png")

    return fig_a, fig_b


# ─────────────────────────────────────────────────────────────────────────────
# Bonus – Grouped bar chart of Tables 5 & 6
# ─────────────────────────────────────────────────────────────────────────────

def bonus_performance_bars(results_before: dict, results_after: dict,
                            save: bool = True):
    metrics_keys = ["accuracy", "precision", "recall", "f1"]
    labels       = config.CLASSIFIER_ORDER

    def _extract(results, key):
        return [results[n][key] for n in labels if n in results]

    fig, axes = plt.subplots(1, 2, figsize=(18, 6), sharey=False)

    for ax, results, title in zip(
        axes,
        [results_before, results_after],
        ["Before Feature Optimisation (Table 5)",
         "After Feature Optimisation (Table 6)"]
    ):
        x     = np.arange(len(labels))
        width = 0.20
        colours = [BLUE, GREEN, "#FFC000", RED]

        for j, (mk, col) in enumerate(zip(metrics_keys, colours)):
            vals = _extract(results, mk)
            ax.bar(x + j * width, vals, width, label=mk.capitalize(),
                   color=col, alpha=0.85, edgecolor="black", linewidth=0.4)

        ax.set_xticks(x + width * 1.5)
        ax.set_xticklabels(labels, fontsize=9, rotation=30, ha="right")
        ax.set_ylabel("Score (%)", fontsize=11)
        ax.set_ylim(75, 105)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    if save:
        path = os.path.join(config.OUTPUT_DIR, "bonus_performance_bars.png")
        fig.savefig(path, dpi=config.FIGURE_DPI, bbox_inches="tight")
        print(f"  Saved → {path}")
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Feature importance bar (Table 2 approximation via RF)
# ─────────────────────────────────────────────────────────────────────────────

def bonus_feature_importance(results_before: dict, feature_names: list,
                              save: bool = True):
    rf  = results_before["RF"]["clf"]
    imp = rf.feature_importances_
    idx = np.argsort(imp)[::-1]

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(range(len(imp)), imp[idx], color=BLUE, edgecolor="black", linewidth=0.4)
    ax.set_xticks(range(len(imp)))
    ax.set_xticklabels([feature_names[i] for i in idx],
                       rotation=90, fontsize=7)
    ax.set_ylabel("Importance", fontsize=11)
    ax.set_title("Feature Importance (Random Forest – raw features)", fontsize=12)
    plt.tight_layout()

    if save:
        path = os.path.join(config.OUTPUT_DIR, "bonus_feature_importance.png")
        fig.savefig(path, dpi=config.FIGURE_DPI, bbox_inches="tight")
        print(f"  Saved → {path}")
    return fig
