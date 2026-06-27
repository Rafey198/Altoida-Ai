"""
feature_engineering.py
=======================

Central definition of the multimodal feature groups plus a few light-weight
engineered/composite features.

Keeping the feature group definitions in one place means the modelling,
fusion, ablation and explainability modules all agree on which columns belong
to the *clinical*, *speech*, *text* and *behavioural* modalities.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from .data_generator import (
    BEHAVIORAL_FEATURES,
    CLINICAL_FEATURES,
    SPEECH_FEATURES,
    TARGET_COLUMN,
    TEXT_FEATURES,
)

# ---------------------------------------------------------------------------
# Modality -> feature columns. ``gender`` is categorical but lives with the
# clinical block; it is handled by the preprocessing pipeline.
# ---------------------------------------------------------------------------
FEATURE_GROUPS: Dict[str, List[str]] = {
    "clinical": list(CLINICAL_FEATURES),
    "speech": list(SPEECH_FEATURES),
    "text": list(TEXT_FEATURES),
    "behavioral": list(BEHAVIORAL_FEATURES),
}

# Flat list of all raw modelling features (excludes the target).
ALL_FEATURES: List[str] = (
    FEATURE_GROUPS["clinical"]
    + FEATURE_GROUPS["speech"]
    + FEATURE_GROUPS["text"]
    + FEATURE_GROUPS["behavioral"]
)

# Engineered/composite features added by :func:`engineer_features`.
ENGINEERED_FEATURES: List[str] = [
    "cognitive_composite",
    "speech_fluency_index",
    "linguistic_quality_index",
    "mobility_index",
]


def get_feature_group_columns(group: str) -> List[str]:
    """Return the raw columns for a single modality (case-insensitive)."""
    return list(FEATURE_GROUPS[group.lower()])


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add interpretable composite indices to the dataframe.

    These composites summarise each modality into a single score. They are
    useful both for visualisation and to give the models additional,
    higher-level signal. The function is *idempotent* and never mutates the
    input frame.
    """
    out = df.copy()

    # Cognitive composite: average of normalised cognitive scores (higher is
    # healthier). MMSE is on a 0-30 scale, the rest on 0-100.
    out["cognitive_composite"] = (
        (out["mmse_score"] / 30.0)
        + (out["memory_score"] / 100.0)
        + (out["attention_score"] / 100.0)
        + (out["executive_function_score"] / 100.0)
    ) / 4.0

    # Speech fluency index: higher articulation & pitch variability, fewer
    # pauses -> more fluent speech.
    out["speech_fluency_index"] = (
        (out["articulation_rate"] / 7.0)
        + (out["pitch_variability"] / 40.0)
        - (out["speech_pause_rate"] / 60.0)
    )

    # Linguistic quality index: richer, more coherent language with fewer
    # repetitions / filler words.
    out["linguistic_quality_index"] = (
        out["lexical_diversity"]
        + out["semantic_coherence_score"]
        - out["word_repetition_rate"]
        - out["filler_word_rate"]
    )

    # Mobility index: stable gait and higher activity -> better mobility.
    out["mobility_index"] = (
        out["walking_stability"]
        + (out["activity_level"] / 10.0)
        + (out["daily_steps"] / 14000.0)
        - out["gait_variability"]
    )

    return out


def get_modelling_features(include_engineered: bool = True) -> List[str]:
    """Return the full list of feature columns used for modelling."""
    feats = list(ALL_FEATURES)
    if include_engineered:
        feats = feats + list(ENGINEERED_FEATURES)
    return feats


def split_X_y(df: pd.DataFrame, include_engineered: bool = True):
    """Split an (already engineered) dataframe into feature matrix and target."""
    feats = get_modelling_features(include_engineered=include_engineered)
    available = [c for c in feats if c in df.columns]
    X = df[available].copy()
    y = df[TARGET_COLUMN].copy() if TARGET_COLUMN in df.columns else None
    return X, y
