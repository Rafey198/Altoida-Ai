"""
report_generator.py
====================

Build a downloadable, research-style Markdown report summarising the project,
dataset, model architecture, comparison, best-model metrics, ablation results,
explainability summary, limitations, disclaimer and future work.
"""

from __future__ import annotations

from datetime import datetime
from typing import Dict, Optional

import pandas as pd

PROJECT_TITLE = "CognitiveSignal AI: Advanced Multimodal Learning for Early Cognitive Risk Screening"

DISCLAIMER = (
    "This system is for academic and research demonstration only. It is not a "
    "medical diagnosis tool or clinical decision system. Any real cognitive "
    "health assessment must be performed by qualified healthcare professionals."
)


def _df_to_md(df: Optional[pd.DataFrame]) -> str:
    """Render a DataFrame as a Markdown table (with a graceful fallback)."""
    if df is None or len(df) == 0:
        return "_Not available._\n"
    try:
        return df.round(4).to_markdown(index=False) + "\n"
    except Exception:
        return "```\n" + df.round(4).to_string(index=False) + "\n```\n"


def generate_report(
    comparison_table: Optional[pd.DataFrame] = None,
    best_model_name: Optional[str] = None,
    best_model_metrics: Optional[Dict] = None,
    ablation_table: Optional[pd.DataFrame] = None,
    importance_table: Optional[pd.DataFrame] = None,
    explain_backend: str = "permutation_importance",
    dataset_info: Optional[Dict] = None,
    backends: Optional[Dict[str, bool]] = None,
) -> str:
    """Assemble the full Markdown report string."""
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")

    lines = []
    lines.append(f"# {PROJECT_TITLE}\n")
    lines.append(f"_Research report generated on {now}_\n")
    lines.append(f"\n> **Disclaimer:** {DISCLAIMER}\n")

    # --- 1. Dataset description -----------------------------------------
    lines.append("\n## 1. Dataset Description\n")
    if dataset_info:
        lines.append(
            f"- Samples: **{dataset_info.get('n_samples', 'N/A')}**\n"
            f"- Features (raw + engineered): **{dataset_info.get('n_features', 'N/A')}**\n"
            f"- Classes: **Low / Moderate / High risk (3-class)**\n"
        )
        dist = dataset_info.get("class_distribution")
        if dist:
            lines.append(f"- Class distribution: {dist}\n")
    lines.append(
        "\nThe dataset is **fully synthetic** and generated to mimic multimodal "
        "cognitive screening signals across four modalities: clinical/cognitive, "
        "speech/acoustic-style, text/linguistic-style and behavioural/activity "
        "features. It contains no real patient data.\n"
    )

    # --- 2. Model architecture ------------------------------------------
    lines.append("\n## 2. Model Architecture\n")
    lines.append(
        "Candidate models include baselines (Logistic Regression, Random Forest), "
        "advanced gradient boosting (XGBoost / LightGBM / CatBoost when installed, "
        "otherwise scikit-learn Gradient Boosting), and a neural tabular fallback "
        "(scikit-learn MLPClassifier, a deployable TabTransformer-style model).\n"
    )
    lines.append(
        "\nA **late-fusion stacking ensemble** trains a separate base model on "
        "each modality (clinical, speech, text, behavioural), concatenates their "
        "predicted probabilities, and trains a logistic-regression meta-classifier "
        "on the out-of-fold probabilities.\n"
    )
    if backends:
        avail = ", ".join(k for k, v in backends.items() if v) or "none"
        lines.append(f"\n- Optional boosting backends available: **{avail}**\n")

    # --- 3. Model comparison --------------------------------------------
    lines.append("\n## 3. Model Comparison\n")
    lines.append(_df_to_md(comparison_table))

    # --- 4. Best model metrics ------------------------------------------
    lines.append("\n## 4. Best Model\n")
    if best_model_name:
        lines.append(f"Selected best model (by macro F1): **{best_model_name}**\n")
    if best_model_metrics:
        lines.append(
            f"\n- Accuracy: {best_model_metrics.get('accuracy'):.4f}\n"
            if best_model_metrics.get("accuracy") is not None
            else ""
        )
        lines.append(
            f"- Macro Precision: {best_model_metrics.get('macro_precision'):.4f}\n"
            if best_model_metrics.get("macro_precision") is not None
            else ""
        )
        lines.append(
            f"- Macro Recall: {best_model_metrics.get('macro_recall'):.4f}\n"
            if best_model_metrics.get("macro_recall") is not None
            else ""
        )
        lines.append(
            f"- Macro F1: {best_model_metrics.get('macro_f1'):.4f}\n"
            if best_model_metrics.get("macro_f1") is not None
            else ""
        )
        if best_model_metrics.get("roc_auc_ovr") is not None:
            lines.append(
                f"- ROC-AUC (OvR): {best_model_metrics.get('roc_auc_ovr'):.4f}\n"
            )
        if best_model_metrics.get("classification_report"):
            lines.append("\n```\n" + best_model_metrics["classification_report"] + "\n```\n")

    # --- 5. Ablation study ----------------------------------------------
    lines.append("\n## 5. Ablation Study\n")
    lines.append(
        "Performance (5-fold CV macro F1) of a Random Forest trained on different "
        "modality combinations:\n\n"
    )
    lines.append(_df_to_md(ablation_table))

    # --- 6. Explainability summary --------------------------------------
    lines.append("\n## 6. Explainability Summary\n")
    lines.append(f"Active explainability backend: **{explain_backend}**.\n\n")
    if importance_table is not None and len(importance_table) > 0:
        lines.append("Top global features:\n\n")
        lines.append(_df_to_md(importance_table.head(10)))

    # --- 7. Limitations -------------------------------------------------
    lines.append("\n## 7. Limitations\n")
    lines.append(
        "- The dataset is synthetic; relationships are designed, not observed in "
        "real patients.\n"
        "- Speech and text features are *style-level numeric proxies*, not extracted "
        "from real audio or transcripts.\n"
        "- No clinical validation has been performed.\n"
        "- Results should not be generalised to real populations.\n"
    )

    # --- 8. Disclaimer --------------------------------------------------
    lines.append("\n## 8. Disclaimer\n")
    lines.append(f"> {DISCLAIMER}\n")

    # --- 9. Future work -------------------------------------------------
    lines.append("\n## 9. Future Work\n")
    lines.append(
        "- Real speech/audio upload and processing\n"
        "- wav2vec 2.0 speech embeddings\n"
        "- openSMILE acoustic feature extraction\n"
        "- BERT-based transcript embeddings\n"
        "- Wearable sensor time-series modelling\n"
        "- Clinical validation studies\n"
        "- Larger, real-world, multi-site datasets\n"
    )

    return "".join(lines)
