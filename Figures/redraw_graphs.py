#!/usr/bin/env python3
# =============================================================================
# redraw_graphs.py  –  Standalone script to redraw and display all output graphs
# =============================================================================

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Ensure we can import from src and config, but we rewrite visuals here
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from src.data_loader import load_all
from src.models import train_and_evaluate
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve, auc

# Adjusting colormaps matching paper
BLUE   = "#4472C4"
GREEN  = "#70AD47"
RED    = "#FF0000"
PINK   = "#FF69B4"

def plot_fig4(y):
    counts = y.value_counts().sort_index()
    labels = ["Benign", "Malignant"]
    values = [counts.get(1, 0), counts.get(0, 0)]
    
    fig, ax = plt.subplots(figsize=(6, 5))
    bars = ax.bar(labels, values, color=[BLUE, GREEN], width=0.5, edgecolor="black")
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 4, str(v), ha="center", va="bottom", fontsize=13, fontweight="bold")
    
    ax.set_title("Types of Breast Cancer", fontsize=15, fontweight="bold")
    ax.set_xlabel("Cancer", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_ylim(0, max(values) * 1.15)
    plt.tight_layout()
    plt.show(block=False)

def plot_fig5(df, y):
    diagnosis = y.values
    fig, ax = plt.subplots(figsize=(6, 5))
    for label, colour in [(0, RED), (1, BLUE)]:
        mask = (diagnosis == label)
        ax.scatter(df.loc[mask, "area_mean"], df.loc[mask, "smoothness_mean"], c=colour, s=18, alpha=0.7, label=str(label))
        
    ax.set_xlabel("area_mean", fontsize=11)
    ax.set_ylabel("smoothness_mean", fontsize=11)
    ax.legend(title="diagnosis", fontsize=9)
    ax.set_title("Scatter: area_mean vs smoothness_mean")
    plt.tight_layout()
    plt.show(block=False)

def plot_fig6(df, y):
    cols = ["radius_mean", "texture_mean", "perimeter_mean", "area_mean", "smoothness_mean"]
    data = df[cols].values
    diagnosis = y.values
    
    fig, axes = plt.subplots(len(cols), len(cols), figsize=(12, 12))
    
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax = axes[i, j]
            if i == j:
                # Diagonal: Histogram
                ax.hist(data[diagnosis == 0, i], color=RED, alpha=0.5, density=True, bins=15)
                ax.hist(data[diagnosis == 1, i], color=BLUE, alpha=0.5, density=True, bins=15)
            else:
                # Off-diagonal: Scatter
                ax.scatter(data[diagnosis == 0, j], data[diagnosis == 0, i], color=RED, s=5, alpha=0.6)
                ax.scatter(data[diagnosis == 1, j], data[diagnosis == 1, i], color=BLUE, s=5, alpha=0.6)
            
            if i == len(cols) - 1:
                ax.set_xlabel(cols[j], fontsize=8)
            if j == 0:
                ax.set_ylabel(cols[i], fontsize=8)
                
    fig.suptitle("Pair Plot of Key Features", y=0.92, fontsize=13)
    plt.show(block=False)

def plot_fig7(df):
    corr = df.corr().values
    cols = df.columns
    fig, ax = plt.subplots(figsize=(12, 10))
    cax = ax.imshow(corr, cmap=config.CMAP_CORR, vmin=-1, vmax=1)
    fig.colorbar(cax, shrink=0.8)
    
    # Add text annotations
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", color="black", fontsize=5)
            
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=90, fontsize=6)
    ax.set_yticklabels(cols, fontsize=6)
    ax.set_title("Correlation Heatmap", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.show(block=False)

def plot_fig8(results, suffix):
    names = config.CLASSIFIER_ORDER
    n = len(names)
    ncols = 2
    nrows = (n + 1) // ncols
    
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 5.5, nrows * 4.5))
    axes = axes.flatten()
    
    for i, name in enumerate(names):
        if name not in results:
            continue
        ax = axes[i]
        cm = results[name]["cm"]
        
        cax = ax.imshow(cm, cmap=config.CMAP_CM)
        fig.colorbar(cax, ax=ax)
        for row in range(2):
            for col in range(2):
                ax.text(col, row, str(cm[row, col]), ha="center", va="center", color="black" if cm[row, col] < cm.max()/2 else "white")
                
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Malignant", "Benign"])
        ax.set_yticklabels(["Malignant", "Benign"])
        ax.set_title(name, fontsize=10, color=BLUE, fontweight="bold")
        ax.set_xlabel("Prediction")
        ax.set_ylabel("Truth")
        
    for j in range(len(names), len(axes)):
        axes[j].set_visible(False)
        
    fig.suptitle(f"Confusion Matrices ({suffix})", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.show(block=False)

def plot_fig9(results, X_train, X_test, y_train, y_test, title_suffix):
    names = [n for n in config.CLASSIFIER_ORDER if n in results]
    ncols = 2
    nrows = (len(names) + 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 5, nrows * 4))
    axes = axes.flatten()

    for i, name in enumerate(names):
        ax = axes[i]
        clf = results[name]["clf"]

        def _get_scores(clf, X):
            if hasattr(clf, "predict_proba"):
                return clf.predict_proba(X)[:, 1]
            elif hasattr(clf, "decision_function"):
                return clf.decision_function(X)
            else:
                return clf.predict(X).astype(float)

        fpr_te, tpr_te, _ = roc_curve(y_test, _get_scores(clf, X_test))
        auc_te = auc(fpr_te, tpr_te)

        fpr_tr, tpr_tr, _ = roc_curve(y_train, _get_scores(clf, X_train))
        auc_tr = auc(fpr_tr, tpr_tr)

        ax.plot(fpr_tr, tpr_tr, color=PINK, lw=1.8, label=f"Train AUC : {auc_tr:.3f}")
        ax.plot(fpr_te, tpr_te, color=GREEN, lw=1.8, label=f"Test AUC  : {auc_te:.3f}")
        ax.plot([0, 1], [0, 1], "b--", lw=1, alpha=0.5)
        ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
        ax.set_xlabel("False Positive Rate", fontsize=8)
        ax.set_ylabel("True Positive Rate", fontsize=8)
        ax.set_title(f"{name} ROC Curve", fontsize=9, color=BLUE)
        ax.legend(fontsize=7)

    for j in range(len(names), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(f"ROC Curves - {title_suffix}", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.show(block=False)


def main():
    print("=" * 70)
    print("  Generating Matplotlib Graphs interactively")
    print("=" * 70)

    # 1. Load data
    data = load_all(config.DATA_PATH)
    
    # 2. Plot EDA
    plot_fig4(data["y"])
    plot_fig5(data["X_raw"], data["y"])
    plot_fig6(data["X_raw"], data["y"])
    
    df_raw = data["X_raw"].copy()
    df_raw["diagnosis"] = data["y"].values
    plot_fig7(df_raw)

    sc = StandardScaler()
    X_tr_s = sc.fit_transform(data["X_train_raw"])
    X_te_s = sc.transform(data["X_test_raw"])
    
    print("Training models... Please wait.")
    results_before = train_and_evaluate(X_tr_s, X_te_s, data["y_train"], data["y_test"], use_pca=False)
    results_after = train_and_evaluate(data["X_train_pca"], data["X_test_pca"], data["y_train"], data["y_test"], use_pca=True)

    plot_fig8(results_before, "before_pca")
    plot_fig8(results_after, "after_pca")
    
    plot_fig9(results_before, X_tr_s, X_te_s, data["y_train"], data["y_test"], "Before PCA")
    plot_fig9(results_after, data["X_train_pca"], data["X_test_pca"], data["y_train"], data["y_test"], "After PCA")
    
    print("Displaying graphs. Close the windows to end the script.")
    plt.show()

if __name__ == "__main__":
    main()
