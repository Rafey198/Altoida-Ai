"""
ablation.py
===========

Ablation study: measure how predictive performance changes as different
modality combinations are made available to the model.

A single model type (random forest, for a fair comparison) is trained and
cross-validated on each feature subset:

    * clinical only
    * speech only
    * text only
    * behavioural only
    * clinical + speech
    * clinical + speech + text
    * all features
"""

from __future__ import annotations

from typing import Dict, List

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from .evaluation import cross_validate_model
from .feature_engineering import FEATURE_GROUPS
from .preprocessing import build_preprocessor

# Ordered ablation configurations -> list of modalities included.
ABLATION_CONFIGS: Dict[str, List[str]] = {
    "Clinical only": ["clinical"],
    "Speech only": ["speech"],
    "Text only": ["text"],
    "Behavioral only": ["behavioral"],
    "Clinical + Speech": ["clinical", "speech"],
    "Clinical + Speech + Text": ["clinical", "speech", "text"],
    "All features": ["clinical", "speech", "text", "behavioral"],
}


def _columns_for(modalities: List[str], df: pd.DataFrame) -> List[str]:
    cols: List[str] = []
    for m in modalities:
        cols.extend([c for c in FEATURE_GROUPS[m] if c in df.columns])
    return cols


def run_ablation(
    df: pd.DataFrame,
    y,
    n_splits: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Run the ablation study and return a results DataFrame.

    Columns: Configuration, #Features, CV Macro F1 (mean), CV Macro F1 (std).
    """
    rows = []
    for name, modalities in ABLATION_CONFIGS.items():
        cols = _columns_for(modalities, df)
        if not cols:
            continue
        pre = build_preprocessor(df, cols)
        model = Pipeline(
            steps=[
                ("pre", pre),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        cv = cross_validate_model(
            model,
            df[cols],
            y,
            n_splits=n_splits,
            scoring="f1_macro",
            random_state=random_state,
        )
        rows.append(
            {
                "Configuration": name,
                "Modalities": ", ".join(modalities),
                "#Features": len(cols),
                "CV Macro F1 (mean)": round(cv["mean"], 4),
                "CV Macro F1 (std)": round(cv["std"], 4),
            }
        )

    return pd.DataFrame(rows)
