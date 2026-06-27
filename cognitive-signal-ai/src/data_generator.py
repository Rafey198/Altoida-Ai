"""
data_generator.py
==================

Synthetic multimodal dataset generator for the **CognitiveSignal AI** research
demo.

The goal of this module is to create a *realistic but fully synthetic* dataset
that mimics the kind of multimodal signals used in AI-based cognitive screening
research (clinical/cognitive scores, speech/acoustic style features, linguistic
style features and behavioural/activity features).

IMPORTANT
---------
The data produced here is **100% synthetic**. It contains no real patient
records and must never be interpreted as clinical data. The generator is driven
by a single latent "cognitive health" variable so that the relationships
between features and the risk label are logically consistent:

    Lower MMSE, lower memory, higher reaction time, higher speech pause rate,
    lower lexical diversity, lower walking stability and lower activity level
    should all generally increase cognitive risk.

The output is a :class:`pandas.DataFrame` (and an optional CSV) with the
columns required by the rest of the application.
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Column groups (kept here so the generator stays self contained). The same
# logical grouping is re-exported from ``feature_engineering`` for modelling.
# ---------------------------------------------------------------------------
CLINICAL_FEATURES = [
    "age",
    "gender",
    "education_years",
    "mmse_score",
    "memory_score",
    "attention_score",
    "executive_function_score",
    "reaction_time_ms",
]

SPEECH_FEATURES = [
    "speech_pause_rate",
    "articulation_rate",
    "pitch_variability",
    "energy_variability",
    "mfcc_mean",
    "mfcc_std",
]

TEXT_FEATURES = [
    "lexical_diversity",
    "word_repetition_rate",
    "sentence_complexity",
    "semantic_coherence_score",
    "filler_word_rate",
]

BEHAVIORAL_FEATURES = [
    "sleep_hours",
    "activity_level",
    "walking_stability",
    "gait_variability",
    "daily_steps",
    "movement_entropy",
]

TARGET_COLUMN = "cognitive_risk_label"

RISK_LABELS = {0: "Low Risk", 1: "Moderate Risk", 2: "High Risk"}


def _clip(values: np.ndarray, low: float, high: float) -> np.ndarray:
    """Clip an array to a [low, high] range (simple readability helper)."""
    return np.clip(values, low, high)


def generate_dataset(n_samples: int = 1500, random_state: int = 42) -> pd.DataFrame:
    """Generate a synthetic multimodal cognitive screening dataset.

    Parameters
    ----------
    n_samples:
        Number of synthetic participants to generate.
    random_state:
        Seed for reproducibility.

    Returns
    -------
    pandas.DataFrame
        DataFrame with clinical, speech, text and behavioural features plus a
        3-class ``cognitive_risk_label`` target.
    """
    rng = np.random.default_rng(random_state)

    # ------------------------------------------------------------------
    # 1. Latent "cognitive impairment" factor in [0, 1].
    #    0  -> healthy cognition, 1 -> strong impairment.
    #    We use a Beta distribution skewed towards healthy so that the
    #    "Low Risk" class is the most common (realistic screening setting).
    # ------------------------------------------------------------------
    impairment = rng.beta(a=2.0, b=3.0, size=n_samples)

    # Age correlates with impairment but is not deterministic.
    age = _clip(
        55 + 35 * impairment + rng.normal(0, 6, n_samples),
        50,
        95,
    )

    gender = rng.integers(0, 2, size=n_samples)  # 0 = female, 1 = male

    # More education is mildly protective (cognitive reserve).
    education_years = _clip(
        16 - 8 * impairment + rng.normal(0, 2.5, n_samples),
        4,
        22,
    )

    # ------------------------------------------------------------------
    # 2. Clinical / cognitive scores. Lower = worse (except reaction time).
    # ------------------------------------------------------------------
    mmse_score = _clip(
        30 - 12 * impairment + rng.normal(0, 1.5, n_samples),
        5,
        30,
    )
    memory_score = _clip(
        100 - 55 * impairment + rng.normal(0, 7, n_samples),
        10,
        100,
    )
    attention_score = _clip(
        100 - 45 * impairment + rng.normal(0, 8, n_samples),
        15,
        100,
    )
    executive_function_score = _clip(
        100 - 50 * impairment + rng.normal(0, 8, n_samples),
        10,
        100,
    )
    # Reaction time INCREASES with impairment.
    reaction_time_ms = _clip(
        450 + 500 * impairment + rng.normal(0, 50, n_samples),
        300,
        1200,
    )

    # ------------------------------------------------------------------
    # 3. Speech / acoustic style features.
    # ------------------------------------------------------------------
    speech_pause_rate = _clip(  # pauses per minute, higher = worse
        10 + 35 * impairment + rng.normal(0, 4, n_samples),
        2,
        60,
    )
    articulation_rate = _clip(  # syllables/sec, lower = worse
        5.5 - 2.5 * impairment + rng.normal(0, 0.4, n_samples),
        1.5,
        7.0,
    )
    pitch_variability = _clip(  # reduced pitch range with impairment
        30 - 15 * impairment + rng.normal(0, 4, n_samples),
        5,
        40,
    )
    energy_variability = _clip(
        0.8 - 0.4 * impairment + rng.normal(0, 0.08, n_samples),
        0.1,
        1.0,
    )
    mfcc_mean = _clip(
        -10 + 6 * impairment + rng.normal(0, 1.5, n_samples),
        -15,
        5,
    )
    mfcc_std = _clip(
        12 - 5 * impairment + rng.normal(0, 1.5, n_samples),
        2,
        18,
    )

    # ------------------------------------------------------------------
    # 4. Text / linguistic style features.
    # ------------------------------------------------------------------
    lexical_diversity = _clip(  # type-token ratio, lower = worse
        0.75 - 0.35 * impairment + rng.normal(0, 0.05, n_samples),
        0.2,
        0.9,
    )
    word_repetition_rate = _clip(  # higher = worse
        0.05 + 0.3 * impairment + rng.normal(0, 0.03, n_samples),
        0.0,
        0.5,
    )
    sentence_complexity = _clip(  # mean dependency depth, lower = worse
        4.5 - 2.5 * impairment + rng.normal(0, 0.5, n_samples),
        1.0,
        6.0,
    )
    semantic_coherence_score = _clip(  # higher = better
        0.85 - 0.45 * impairment + rng.normal(0, 0.06, n_samples),
        0.2,
        0.98,
    )
    filler_word_rate = _clip(  # higher = worse
        0.02 + 0.18 * impairment + rng.normal(0, 0.02, n_samples),
        0.0,
        0.35,
    )

    # ------------------------------------------------------------------
    # 5. Behavioural / activity features.
    # ------------------------------------------------------------------
    sleep_hours = _clip(  # mild U-shape; impaired tend to sleep less/irregular
        7.0 - 1.5 * impairment + rng.normal(0, 0.8, n_samples),
        3.5,
        10.0,
    )
    activity_level = _clip(  # 0-10 self report, lower = worse
        7.5 - 4.5 * impairment + rng.normal(0, 1.0, n_samples),
        0.5,
        10.0,
    )
    walking_stability = _clip(  # higher = better
        0.9 - 0.45 * impairment + rng.normal(0, 0.06, n_samples),
        0.2,
        1.0,
    )
    gait_variability = _clip(  # higher = worse
        0.05 + 0.25 * impairment + rng.normal(0, 0.03, n_samples),
        0.01,
        0.45,
    )
    daily_steps = _clip(  # lower = worse
        8500 - 5500 * impairment + rng.normal(0, 900, n_samples),
        500,
        14000,
    )
    movement_entropy = _clip(  # variety of daily movement, lower = worse
        2.6 - 1.3 * impairment + rng.normal(0, 0.25, n_samples),
        0.5,
        3.2,
    )

    # ------------------------------------------------------------------
    # 6. Build the risk label from a noisy version of the latent factor.
    #    This keeps the relationship strong but not perfectly separable.
    # ------------------------------------------------------------------
    risk_continuous = impairment + rng.normal(0, 0.07, n_samples)
    # Thresholds chosen to give a realistic class balance (majority low risk).
    cognitive_risk_label = np.where(
        risk_continuous < 0.33,
        0,
        np.where(risk_continuous < 0.62, 1, 2),
    ).astype(int)

    data = {
        "age": np.round(age, 1),
        "gender": gender,
        "education_years": np.round(education_years, 1),
        "mmse_score": np.round(mmse_score, 1),
        "memory_score": np.round(memory_score, 1),
        "attention_score": np.round(attention_score, 1),
        "executive_function_score": np.round(executive_function_score, 1),
        "reaction_time_ms": np.round(reaction_time_ms, 1),
        "speech_pause_rate": np.round(speech_pause_rate, 2),
        "articulation_rate": np.round(articulation_rate, 2),
        "pitch_variability": np.round(pitch_variability, 2),
        "energy_variability": np.round(energy_variability, 3),
        "mfcc_mean": np.round(mfcc_mean, 3),
        "mfcc_std": np.round(mfcc_std, 3),
        "lexical_diversity": np.round(lexical_diversity, 3),
        "word_repetition_rate": np.round(word_repetition_rate, 3),
        "sentence_complexity": np.round(sentence_complexity, 2),
        "semantic_coherence_score": np.round(semantic_coherence_score, 3),
        "filler_word_rate": np.round(filler_word_rate, 3),
        "sleep_hours": np.round(sleep_hours, 1),
        "activity_level": np.round(activity_level, 2),
        "walking_stability": np.round(walking_stability, 3),
        "gait_variability": np.round(gait_variability, 3),
        "daily_steps": np.round(daily_steps).astype(int),
        "movement_entropy": np.round(movement_entropy, 3),
        TARGET_COLUMN: cognitive_risk_label,
    }

    return pd.DataFrame(data)


def save_dataset(
    path: str,
    n_samples: int = 1500,
    random_state: int = 42,
    overwrite: bool = False,
) -> str:
    """Generate and persist the dataset to ``path`` as CSV.

    Returns the path written. If the file already exists and ``overwrite`` is
    ``False`` the existing file is kept (so the deployed app always has data).
    """
    if os.path.exists(path) and not overwrite:
        return path

    os.makedirs(os.path.dirname(path), exist_ok=True)
    df = generate_dataset(n_samples=n_samples, random_state=random_state)
    df.to_csv(path, index=False)
    return path


if __name__ == "__main__":
    # Allow running ``python src/data_generator.py`` to (re)create the sample CSV.
    here = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(here, "..", "data", "sample_multimodal_cognitive_data.csv")
    out_path = os.path.normpath(out_path)
    save_dataset(out_path, overwrite=True)
    print(f"Sample dataset written to: {out_path}")
