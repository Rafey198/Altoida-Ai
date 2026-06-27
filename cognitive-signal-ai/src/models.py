"""
models.py
=========

Model factory for the CognitiveSignal AI demo.

This module builds a dictionary of candidate classifiers wrapped in
scikit-learn ``Pipeline`` objects (preprocessing + estimator). It is designed
to degrade *gracefully*: advanced gradient-boosting libraries (XGBoost,
LightGBM, CatBoost) are used only when they are installed, otherwise the demo
falls back to scikit-learn's :class:`GradientBoostingClassifier`.

The neural/tabular model is a scikit-learn :class:`MLPClassifier` which acts as
a lightweight, always-deployable "TabTransformer-style" fallback.
"""

from __future__ import annotations

from typing import Dict, List

import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from .preprocessing import build_preprocessor

# ---------------------------------------------------------------------------
# Optional dependency detection. We never hard-fail if a library is missing.
# ---------------------------------------------------------------------------
try:  # XGBoost
    from xgboost import XGBClassifier  # type: ignore

    HAS_XGBOOST = True
except Exception:  # pragma: no cover - depends on environment
    HAS_XGBOOST = False

try:  # LightGBM
    from lightgbm import LGBMClassifier  # type: ignore

    HAS_LIGHTGBM = True
except Exception:  # pragma: no cover
    HAS_LIGHTGBM = False

try:  # CatBoost
    from catboost import CatBoostClassifier  # type: ignore

    HAS_CATBOOST = True
except Exception:  # pragma: no cover
    HAS_CATBOOST = False


def available_optional_backends() -> Dict[str, bool]:
    """Report which optional gradient boosting backends are installed."""
    return {
        "xgboost": HAS_XGBOOST,
        "lightgbm": HAS_LIGHTGBM,
        "catboost": HAS_CATBOOST,
    }


def _make_pipeline(df: pd.DataFrame, feature_columns: List[str], estimator) -> Pipeline:
    """Wrap an estimator with the shared preprocessing transformer."""
    pre = build_preprocessor(df, feature_columns)
    return Pipeline(steps=[("pre", pre), ("clf", estimator)])


def build_models(
    df: pd.DataFrame,
    feature_columns: List[str],
    random_state: int = 42,
) -> Dict[str, Pipeline]:
    """Build the dictionary of candidate model pipelines.

    Parameters
    ----------
    df:
        The (engineered) dataframe - used to configure the preprocessor.
    feature_columns:
        Columns to feed into the models.
    random_state:
        Seed for reproducibility.
    """
    models: Dict[str, Pipeline] = {}

    # --- Baseline models -------------------------------------------------
    models["Logistic Regression"] = _make_pipeline(
        df,
        feature_columns,
        # ``multi_class`` was removed in recent scikit-learn; the default
        # (multinomial) handles the 3-class problem automatically.
        LogisticRegression(max_iter=2000),
    )
    models["Random Forest"] = _make_pipeline(
        df,
        feature_columns,
        RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            random_state=random_state,
            n_jobs=-1,
        ),
    )

    # --- Advanced gradient boosting (best available) ---------------------
    if HAS_XGBOOST:
        models["XGBoost"] = _make_pipeline(
            df,
            feature_columns,
            # ``num_class`` is inferred automatically by the sklearn wrapper.
            XGBClassifier(
                n_estimators=300,
                max_depth=4,
                learning_rate=0.08,
                subsample=0.9,
                colsample_bytree=0.9,
                eval_metric="mlogloss",
                random_state=random_state,
                n_jobs=-1,
                tree_method="hist",
            ),
        )
    if HAS_LIGHTGBM:
        models["LightGBM"] = _make_pipeline(
            df,
            feature_columns,
            LGBMClassifier(
                n_estimators=300,
                learning_rate=0.08,
                max_depth=-1,
                random_state=random_state,
                n_jobs=-1,
                verbose=-1,
            ),
        )
    if HAS_CATBOOST:
        models["CatBoost"] = _make_pipeline(
            df,
            feature_columns,
            CatBoostClassifier(
                iterations=300,
                depth=5,
                learning_rate=0.08,
                random_state=random_state,
                verbose=False,
            ),
        )

    # Fallback gradient boosting if none of the advanced libs are present.
    if not (HAS_XGBOOST or HAS_LIGHTGBM or HAS_CATBOOST):
        models["Gradient Boosting"] = _make_pipeline(
            df,
            feature_columns,
            GradientBoostingClassifier(random_state=random_state),
        )

    # --- Neural / tabular fallback (always available) --------------------
    models["MLP (Tabular NN)"] = _make_pipeline(
        df,
        feature_columns,
        MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            alpha=1e-3,
            max_iter=600,
            early_stopping=True,
            random_state=random_state,
        ),
    )

    return models


def primary_advanced_model_name() -> str:
    """Return the name of the preferred advanced boosting model available."""
    if HAS_XGBOOST:
        return "XGBoost"
    if HAS_LIGHTGBM:
        return "LightGBM"
    if HAS_CATBOOST:
        return "CatBoost"
    return "Gradient Boosting"
