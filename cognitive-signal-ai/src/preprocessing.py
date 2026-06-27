"""
preprocessing.py
================

Data loading and preprocessing utilities.

The module exposes:

* :func:`load_data` - load the bundled sample CSV (generating it on the fly if
  missing) so the deployed app always has data.
* :func:`build_preprocessor` - a scikit-learn ``ColumnTransformer`` that scales
  numeric features and one-hot encodes the categorical ``gender`` column.
* :func:`get_train_test_split` - a stratified train/test split helper.
"""

from __future__ import annotations

import os
from typing import List, Optional, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data_generator import TARGET_COLUMN, save_dataset
from .feature_engineering import engineer_features

# Columns treated as categorical (everything else numeric).
CATEGORICAL_FEATURES = ["gender"]

DEFAULT_DATA_FILENAME = "sample_multimodal_cognitive_data.csv"


def get_default_data_path() -> str:
    """Return the absolute path to the bundled sample dataset.

    Uses only relative resolution from this file (no absolute Windows paths)
    so it works on any OS and on Streamlit Community Cloud.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "..", "data", DEFAULT_DATA_FILENAME)
    return os.path.normpath(path)


def load_data(path: Optional[str] = None, engineer: bool = True) -> pd.DataFrame:
    """Load the dataset, generating the sample CSV if it does not exist.

    Parameters
    ----------
    path:
        Optional explicit CSV path. Defaults to the bundled sample dataset.
    engineer:
        If ``True`` (default) the engineered composite features are added.
    """
    if path is None:
        path = get_default_data_path()

    # Make sure the bundled sample exists so the demo always works.
    if not os.path.exists(path):
        save_dataset(path, overwrite=False)

    df = pd.read_csv(path)
    if engineer:
        df = engineer_features(df)
    return df


def _make_numeric_features(df: pd.DataFrame, feature_columns: List[str]) -> List[str]:
    """Return the numeric subset of ``feature_columns`` present in ``df``."""
    return [
        c
        for c in feature_columns
        if c in df.columns and c not in CATEGORICAL_FEATURES
    ]


def build_preprocessor(df: pd.DataFrame, feature_columns: List[str]) -> ColumnTransformer:
    """Build a ``ColumnTransformer`` for the supplied feature columns.

    Numeric columns are standardised; ``gender`` (if present) is one-hot
    encoded. Unknown categories are handled gracefully at inference time.
    """
    numeric_features = _make_numeric_features(df, feature_columns)
    categorical_features = [
        c for c in feature_columns if c in CATEGORICAL_FEATURES and c in df.columns
    ]

    transformers = []
    if numeric_features:
        transformers.append(("num", StandardScaler(), numeric_features))
    if categorical_features:
        # ``sparse_output`` keyword is used in modern scikit-learn (>=1.2).
        try:
            ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        except TypeError:  # pragma: no cover - very old sklearn fallback
            ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)
        transformers.append(("cat", ohe, categorical_features))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def get_train_test_split(
    df: pd.DataFrame,
    feature_columns: List[str],
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train/test split returning (X_train, X_test, y_train, y_test)."""
    available = [c for c in feature_columns if c in df.columns]
    X = df[available].copy()
    y = df[TARGET_COLUMN].copy()
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
