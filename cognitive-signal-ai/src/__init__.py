"""CognitiveSignal AI source package.

Exposes the core modules used by the Streamlit app. All modules are written to
degrade gracefully when optional dependencies (XGBoost, LightGBM, CatBoost,
SHAP) are not installed.
"""

__all__ = [
    "data_generator",
    "preprocessing",
    "feature_engineering",
    "models",
    "fusion",
    "evaluation",
    "explainability",
    "ablation",
    "report_generator",
]
