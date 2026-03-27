# =============================================================================
# src/models.py  –  Classifier definitions, training, and evaluation
# =============================================================================

import numpy as np
from sklearn.svm              import SVC
from sklearn.ensemble         import (RandomForestClassifier,
                                      AdaBoostClassifier,
                                      GradientBoostingClassifier,
                                      VotingClassifier)
from sklearn.neighbors        import (KNeighborsClassifier,
                                      NearestCentroid)
from sklearn.tree             import DecisionTreeClassifier
from sklearn.naive_bayes      import GaussianNB
from sklearn.linear_model     import LogisticRegression
from sklearn.neural_network   import MLPClassifier
from sklearn.metrics          import (accuracy_score, precision_score,
                                      recall_score, f1_score,
                                      confusion_matrix, roc_curve, auc)
from sklearn.model_selection  import cross_val_score

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


# ── Build individual classifiers ─────────────────────────────────────────────

def build_classifiers() -> dict:
    """
    Returns an OrderedDict of (name → unfitted sklearn estimator).
    VC uses the paper's description: hard-voting ensemble of LR + SVM.
    """
    cfg = config.CLASSIFIERS_CFG

    svm = SVC(**cfg["SVM"])
    lr  = LogisticRegression(**cfg["LR"])

    clfs = {
        "SVM": SVC(**cfg["SVM"]),
        "RF" : RandomForestClassifier(**cfg["RF"]),
        "KNN": KNeighborsClassifier(**cfg["KNN"]),
        "DT" : DecisionTreeClassifier(**cfg["DT"]),
        "NB" : GaussianNB(**cfg["NB"]),
        "LR" : LogisticRegression(**cfg["LR"]),
        "AB" : AdaBoostClassifier(**cfg["AB"]),
        "GB" : GradientBoostingClassifier(**cfg["GB"]),
        "MLP": MLPClassifier(**cfg["MLP"]),
        "NCC": NearestCentroid(**cfg["NCC"]),
        "VC" : VotingClassifier(
                    estimators=[("lr", lr), ("svm", svm)],
                    **cfg["VC"],
               ),
    }
    return clfs


# ── Evaluate a single fitted classifier ──────────────────────────────────────

def evaluate(clf, X_test, y_test, pos_label: int = 0) -> dict:
    """
    Compute paper metrics.
    Note: paper uses malignant (0) as the positive class for precision/recall.
    """
    y_pred = clf.predict(X_test)

    acc  = accuracy_score(y_test, y_pred) * 100
    prec = precision_score(y_test, y_pred, pos_label=pos_label,
                           zero_division=0, average="weighted") * 100
    rec  = recall_score(y_test, y_pred, pos_label=pos_label,
                        average="weighted") * 100
    f1   = f1_score(y_test, y_pred, pos_label=pos_label,
                    average="weighted") * 100
    err  = 100.0 - acc

    cm = confusion_matrix(y_test, y_pred)

    # ROC / AUC (needs predict_proba or decision_function)
    fpr, tpr, roc_auc = None, None, None
    if hasattr(clf, "predict_proba"):
        proba = clf.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, proba)
        roc_auc      = auc(fpr, tpr)
    elif hasattr(clf, "decision_function"):
        scores = clf.decision_function(X_test)
        fpr, tpr, _ = roc_curve(y_test, scores)
        roc_auc      = auc(fpr, tpr)

    return dict(
        accuracy  = round(acc,  2),
        precision = round(prec, 2),
        recall    = round(rec,  2),
        f1        = round(f1,   2),
        error     = round(err,  3),
        cm        = cm,
        fpr       = fpr,
        tpr       = tpr,
        roc_auc   = roc_auc,
        y_pred    = y_pred,
    )


# ── Full training + evaluation pipeline ──────────────────────────────────────

def train_and_evaluate(X_train, X_test, y_train, y_test,
                       use_pca: bool = True) -> dict:
    """
    Train all 11 classifiers, evaluate, return nested results dict.

    Parameters
    ----------
    X_train, X_test : array-like  – already scaled+PCA'd (use_pca=True)
                                     or raw-scaled (use_pca=False)
    use_pca         : bool         – label for logging only
    """
    clfs    = build_classifiers()
    results = {}

    for name, clf in clfs.items():
        clf.fit(X_train, y_train)
        metrics = evaluate(clf, X_test, y_test)

        # 10-fold CV accuracy
        cv_scores = cross_val_score(clf, X_train, y_train,
                                    cv=config.CV_FOLDS, scoring="accuracy")
        metrics["cv_mean"] = round(cv_scores.mean() * 100, 2)
        metrics["cv_std"]  = round(cv_scores.std()  * 100, 2)
        metrics["clf"]     = clf

        results[name] = metrics
        tag = "PCA" if use_pca else "raw"
        print(f"  [{tag}] {name:4s}  acc={metrics['accuracy']:.2f}%  "
              f"prec={metrics['precision']:.2f}%  "
              f"rec={metrics['recall']:.2f}%  "
              f"f1={metrics['f1']:.2f}%  "
              f"err={metrics['error']:.3f}%")

    return results
