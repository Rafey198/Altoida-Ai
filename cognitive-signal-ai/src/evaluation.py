"""
evaluation.py
=============

Model evaluation utilities: single-model metrics, cross-validation, confusion
matrices, classification reports, model comparison tables and best-model
selection.

All functions return plain Python / pandas objects so they can be rendered
easily by the Streamlit UI.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import label_binarize


def _safe_roc_auc_ovr(y_true, y_proba, classes) -> Optional[float]:
    """Compute one-vs-rest macro ROC-AUC, returning ``None`` if not possible."""
    try:
        y_bin = label_binarize(y_true, classes=classes)
        if y_bin.shape[1] == 1:  # degenerate (single class present)
            return None
        return float(roc_auc_score(y_bin, y_proba, average="macro", multi_class="ovr"))
    except Exception:
        return None


def evaluate_model(model, X_test, y_test, classes: Optional[List[int]] = None) -> Dict:
    """Evaluate a fitted model on a held-out test set.

    Returns a dictionary with accuracy, macro precision/recall/F1, ROC-AUC OvR
    (if computable), the confusion matrix and a text classification report.
    """
    if classes is None:
        classes = sorted(np.unique(y_test).tolist())

    y_pred = model.predict(X_test)

    # Probabilities for ROC-AUC (not all estimators expose predict_proba).
    y_proba = None
    if hasattr(model, "predict_proba"):
        try:
            y_proba = model.predict_proba(X_test)
        except Exception:
            y_proba = None

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_precision": float(
            precision_score(y_test, y_pred, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_test, y_pred, average="macro", zero_division=0)
        ),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "roc_auc_ovr": _safe_roc_auc_ovr(y_test, y_proba, classes)
        if y_proba is not None
        else None,
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=classes).tolist(),
        "classification_report": classification_report(
            y_test, y_pred, zero_division=0
        ),
        "classes": classes,
        "y_pred": np.asarray(y_pred).tolist(),
    }
    return metrics


def cross_validate_model(
    model,
    X,
    y,
    n_splits: int = 5,
    scoring: str = "f1_macro",
    random_state: int = 42,
) -> Dict[str, float]:
    """Run stratified k-fold cross-validation and return mean/std of the score."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scores = cross_val_score(model, X, y, cv=skf, scoring=scoring, n_jobs=-1)
    return {
        "scores": scores.tolist(),
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores)),
        "scoring": scoring,
        "n_splits": n_splits,
    }


def build_comparison_table(results: Dict[str, Dict]) -> pd.DataFrame:
    """Turn a {model_name: metrics} dict into a tidy comparison DataFrame."""
    rows = []
    for name, m in results.items():
        rows.append(
            {
                "Model": name,
                "Accuracy": m.get("accuracy"),
                "Macro Precision": m.get("macro_precision"),
                "Macro Recall": m.get("macro_recall"),
                "Macro F1": m.get("macro_f1"),
                "ROC-AUC (OvR)": m.get("roc_auc_ovr"),
                "CV Macro F1 (mean)": m.get("cv_mean"),
                "CV Macro F1 (std)": m.get("cv_std"),
            }
        )
    table = pd.DataFrame(rows)
    if not table.empty:
        table = table.sort_values("Macro F1", ascending=False).reset_index(drop=True)
    return table


def select_best_model(results: Dict[str, Dict], metric: str = "macro_f1") -> str:
    """Return the name of the best model according to ``metric``."""
    best_name = None
    best_score = -np.inf
    for name, m in results.items():
        score = m.get(metric)
        if score is not None and score > best_score:
            best_score = score
            best_name = name
    return best_name


def get_misclassified(X_test, y_test, y_pred) -> pd.DataFrame:
    """Return a DataFrame of misclassified rows for error analysis."""
    y_test = np.asarray(y_test)
    y_pred = np.asarray(y_pred)
    mask = y_test != y_pred
    out = X_test.copy()
    out = out.loc[mask] if hasattr(out, "loc") else out[mask]
    out = out.copy()
    out["true_label"] = y_test[mask]
    out["predicted_label"] = y_pred[mask]
    return out
