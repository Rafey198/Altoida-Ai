"""
fusion.py
=========

Late-fusion stacking ensemble.

A separate base classifier is trained on each modality (clinical, speech, text,
behavioural). Their predicted class probabilities are concatenated and a
meta-classifier (logistic regression) is trained on top to produce the final
risk prediction.

Out-of-fold predictions (via ``cross_val_predict``) are used to build the
meta-features so the meta-classifier does not overfit to the base models'
training predictions.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline

from .feature_engineering import FEATURE_GROUPS
from .preprocessing import build_preprocessor


def _make_base_estimator(df: pd.DataFrame, columns: List[str], random_state: int) -> Pipeline:
    """Build a per-modality base pipeline (preprocessing + random forest)."""
    pre = build_preprocessor(df, columns)
    clf = RandomForestClassifier(
        n_estimators=200,
        random_state=random_state,
        n_jobs=-1,
    )
    return Pipeline(steps=[("pre", pre), ("clf", clf)])


class LateFusionEnsemble(BaseEstimator, ClassifierMixin):
    """Late-fusion stacking ensemble over the four feature modalities.

    Parameters
    ----------
    df_template:
        A dataframe used purely to configure the per-modality preprocessors
        (its columns/dtypes must match the data passed to :meth:`fit`).
    random_state:
        Seed for reproducibility.
    cv:
        Number of folds used to generate out-of-fold meta-features.
    """

    def __init__(self, df_template: pd.DataFrame, random_state: int = 42, cv: int = 5):
        self.df_template = df_template
        self.random_state = random_state
        self.cv = cv

    def fit(self, X: pd.DataFrame, y):
        self.modalities_ = list(FEATURE_GROUPS.keys())
        self.classes_ = np.unique(y)
        self.base_models_: Dict[str, Pipeline] = {}

        meta_features = []
        for modality in self.modalities_:
            cols = [c for c in FEATURE_GROUPS[modality] if c in X.columns]
            base = _make_base_estimator(self.df_template, cols, self.random_state)

            # Out-of-fold probabilities -> meta features (avoids leakage).
            oof_proba = cross_val_predict(
                base,
                X[cols],
                y,
                cv=self.cv,
                method="predict_proba",
                n_jobs=-1,
            )
            meta_features.append(oof_proba)

            # Refit the base model on the full data for inference.
            base.fit(X[cols], y)
            self.base_models_[modality] = base

        meta_X = np.hstack(meta_features)
        self.meta_model_ = LogisticRegression(max_iter=2000)
        self.meta_model_.fit(meta_X, y)
        return self

    def _stack_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Concatenate per-modality probabilities for the meta-classifier."""
        parts = []
        for modality in self.modalities_:
            base = self.base_models_[modality]
            cols = [c for c in FEATURE_GROUPS[modality] if c in X.columns]
            parts.append(base.predict_proba(X[cols]))
        return np.hstack(parts)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        meta_X = self._stack_proba(X)
        return self.meta_model_.predict_proba(meta_X)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    def modality_predictions(self, X: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Return each modality's predicted probabilities (for inspection)."""
        return {
            modality: self.base_models_[modality].predict_proba(
                X[[c for c in FEATURE_GROUPS[modality] if c in X.columns]]
            )
            for modality in self.modalities_
        }


def build_fusion_model(df_template: pd.DataFrame, random_state: int = 42) -> LateFusionEnsemble:
    """Convenience factory for the late-fusion ensemble."""
    return LateFusionEnsemble(df_template=df_template, random_state=random_state)
