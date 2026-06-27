"""
explainability.py
==================

Model explainability with graceful fallback.

* If the optional :mod:`shap` package is installed, SHAP values are used for
  global and local explanations.
* Otherwise the module falls back to scikit-learn **permutation importance**
  (global) and a simple per-feature contribution heuristic (local).

All functions return plain pandas objects so they render cleanly in Streamlit.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

try:  # Optional SHAP dependency.
    import shap  # type: ignore

    HAS_SHAP = True
except Exception:  # pragma: no cover - depends on environment
    HAS_SHAP = False


def explainability_backend() -> str:
    """Return the active explainability backend name."""
    return "shap" if HAS_SHAP else "permutation_importance"


def global_importance(
    model,
    X,
    y,
    feature_names: Optional[List[str]] = None,
    n_repeats: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute global feature importance.

    Uses permutation importance on the *fitted pipeline* which is model
    agnostic and works with the preprocessing baked into the pipeline. This is
    robust whether or not SHAP is installed.
    """
    if feature_names is None:
        feature_names = list(X.columns)

    result = permutation_importance(
        model,
        X,
        y,
        n_repeats=n_repeats,
        random_state=random_state,
        scoring="f1_macro",
        n_jobs=-1,
    )
    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": result.importances_mean,
            "std": result.importances_std,
        }
    ).sort_values("importance", ascending=False).reset_index(drop=True)
    return importance


def _shap_global_importance(model, X_sample: pd.DataFrame) -> Optional[pd.DataFrame]:
    """Try a SHAP-based global importance; return ``None`` on any failure."""
    if not HAS_SHAP:
        return None
    try:
        # Use the model-agnostic explainer on the pipeline's predict_proba.
        explainer = shap.Explainer(
            model.predict_proba, X_sample, max_evals=200
        )
        shap_values = explainer(X_sample)
        # Mean absolute SHAP across samples and classes.
        vals = np.abs(shap_values.values)
        if vals.ndim == 3:  # (samples, features, classes)
            vals = vals.mean(axis=2)
        mean_abs = vals.mean(axis=0)
        return pd.DataFrame(
            {"feature": list(X_sample.columns), "importance": mean_abs}
        ).sort_values("importance", ascending=False).reset_index(drop=True)
    except Exception:
        return None


def global_explanation(
    model,
    X,
    y,
    feature_names: Optional[List[str]] = None,
    max_shap_samples: int = 50,
) -> Dict:
    """Return a global explanation dict with backend + importance table.

    Prefers SHAP when available, gracefully falling back to permutation
    importance (also used as the SHAP fallback if SHAP errors out).
    """
    if feature_names is None:
        feature_names = list(X.columns)

    if HAS_SHAP:
        X_sample = X.sample(
            min(max_shap_samples, len(X)), random_state=42
        )
        shap_table = _shap_global_importance(model, X_sample)
        if shap_table is not None:
            return {"backend": "shap", "importance": shap_table}

    perm_table = global_importance(model, X, y, feature_names=feature_names)
    return {"backend": "permutation_importance", "importance": perm_table}


def local_explanation(
    model,
    x_row: pd.DataFrame,
    background: pd.DataFrame,
    feature_names: Optional[List[str]] = None,
    top_k: int = 8,
) -> pd.DataFrame:
    """Explain a single prediction.

    With SHAP, returns signed SHAP contributions for the predicted class.
    Without SHAP, returns a heuristic contribution based on how far each
    standardised feature deviates from the background mean, weighted by global
    permutation importance proxy (variance). This is a transparent, fully
    offline approximation suitable for a research demo.
    """
    if feature_names is None:
        feature_names = list(x_row.columns)

    if HAS_SHAP:
        try:
            # Subsample the background to keep the SHAP masker fast and
            # responsive inside the interactive app.
            bg = background.sample(min(60, len(background)), random_state=42)
            explainer = shap.Explainer(
                model.predict_proba, bg, max_evals=200
            )
            sv = explainer(x_row)
            pred_class = int(np.argmax(model.predict_proba(x_row), axis=1)[0])
            vals = sv.values
            if vals.ndim == 3:  # (samples, features, classes)
                contrib = vals[0, :, pred_class]
            else:
                contrib = vals[0]
            table = pd.DataFrame(
                {"feature": list(x_row.columns), "contribution": contrib}
            )
            table["abs"] = table["contribution"].abs()
            return (
                table.sort_values("abs", ascending=False)
                .drop(columns="abs")
                .head(top_k)
                .reset_index(drop=True)
            )
        except Exception:
            pass  # fall through to heuristic

    # --- Heuristic fallback (no SHAP) -----------------------------------
    numeric_bg = background.select_dtypes(include=[np.number])
    means = numeric_bg.mean()
    stds = numeric_bg.std().replace(0, 1.0)
    row_numeric = x_row[numeric_bg.columns].iloc[0]
    z = (row_numeric - means) / stds
    table = pd.DataFrame(
        {"feature": z.index, "contribution": z.values}
    )
    table["abs"] = table["contribution"].abs()
    return (
        table.sort_values("abs", ascending=False)
        .drop(columns="abs")
        .head(top_k)
        .reset_index(drop=True)
    )
