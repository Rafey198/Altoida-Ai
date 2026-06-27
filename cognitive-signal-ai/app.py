"""
CognitiveSignal AI - Advanced Multimodal Learning for Early Cognitive Risk Screening
====================================================================================

Streamlit research demo.

Run locally with::

    streamlit run app.py

This is an **academic / research demonstration only**. It is NOT a medical
diagnosis tool. See the disclaimer shown on the Home, Risk Prediction and
Research Report pages.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Ensure the project root is importable so ``src`` works as a package both
# locally and on Streamlit Community Cloud (uses relative paths only).
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.ablation import run_ablation  # noqa: E402
from src.data_generator import RISK_LABELS, TARGET_COLUMN  # noqa: E402
from src.evaluation import (  # noqa: E402
    build_comparison_table,
    cross_validate_model,
    evaluate_model,
    get_misclassified,
    select_best_model,
)
from src.explainability import (  # noqa: E402
    explainability_backend,
    global_explanation,
    local_explanation,
)
from src.feature_engineering import (  # noqa: E402
    ALL_FEATURES,
    ENGINEERED_FEATURES,
    FEATURE_GROUPS,
    engineer_features,
    get_modelling_features,
)
from src.fusion import build_fusion_model  # noqa: E402
from src.models import (  # noqa: E402
    available_optional_backends,
    build_models,
    primary_advanced_model_name,
)
from src.preprocessing import (  # noqa: E402
    get_default_data_path,
    get_train_test_split,
    load_data,
)
from src.report_generator import DISCLAIMER, PROJECT_TITLE, generate_report  # noqa: E402

# ---------------------------------------------------------------------------
# Page configuration & constants
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="CognitiveSignal AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

RISK_COLORS = {0: "#2ecc71", 1: "#f39c12", 2: "#e74c3c"}
RANDOM_STATE = 42


def show_disclaimer():
    """Render the mandatory research/academic disclaimer banner."""
    st.warning(f"**Disclaimer:** {DISCLAIMER}")


# ---------------------------------------------------------------------------
# Cached data / model helpers (cache keeps the app responsive).
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_data() -> pd.DataFrame:
    """Load (and engineer) the bundled synthetic dataset."""
    return load_data()


@st.cache_resource(show_spinner=True)
def train_all_models():
    """Train all candidate models + fusion model and evaluate them.

    Returns a dict with fitted models, metrics, comparison table, best model
    name, and the train/test split used.
    """
    df = get_data()
    features = get_modelling_features(include_engineered=True)
    features = [f for f in features if f in df.columns]

    X_train, X_test, y_train, y_test = get_train_test_split(
        df, features, test_size=0.2, random_state=RANDOM_STATE
    )
    classes = sorted(df[TARGET_COLUMN].unique().tolist())

    models = build_models(df, features, random_state=RANDOM_STATE)
    fitted = {}
    results = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        metrics = evaluate_model(model, X_test, y_test, classes=classes)
        cv = cross_validate_model(
            model, df[features], df[TARGET_COLUMN], n_splits=5,
            scoring="f1_macro", random_state=RANDOM_STATE,
        )
        metrics["cv_mean"] = cv["mean"]
        metrics["cv_std"] = cv["std"]
        fitted[name] = model
        results[name] = metrics

    # Late-fusion ensemble.
    fusion = build_fusion_model(df, random_state=RANDOM_STATE)
    fusion.fit(X_train, y_train)
    fusion_metrics = evaluate_model(fusion, X_test, y_test, classes=classes)
    fusion_metrics["cv_mean"] = None
    fusion_metrics["cv_std"] = None
    fitted["Late-Fusion Ensemble"] = fusion
    results["Late-Fusion Ensemble"] = fusion_metrics

    comparison = build_comparison_table(results)
    best_name = select_best_model(results, metric="macro_f1")

    return {
        "df": df,
        "features": features,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "classes": classes,
        "fitted": fitted,
        "results": results,
        "comparison": comparison,
        "best_name": best_name,
    }


def metric_cards(metrics: dict):
    """Render the key metrics as Streamlit metric cards."""
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accuracy", f"{metrics['accuracy']:.3f}")
    c2.metric("Macro Precision", f"{metrics['macro_precision']:.3f}")
    c3.metric("Macro Recall", f"{metrics['macro_recall']:.3f}")
    c4.metric("Macro F1", f"{metrics['macro_f1']:.3f}")
    roc = metrics.get("roc_auc_ovr")
    c5.metric("ROC-AUC (OvR)", f"{roc:.3f}" if roc is not None else "N/A")


def plot_confusion(cm, classes):
    """Plot a confusion matrix heatmap with Plotly."""
    labels = [RISK_LABELS[c] for c in classes]
    fig = px.imshow(
        cm,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Blues",
        labels=dict(x="Predicted", y="True", color="Count"),
    )
    fig.update_layout(title="Confusion Matrix", height=420)
    return fig


# ===========================================================================
# PAGES
# ===========================================================================
def page_home():
    st.title("🧠 CognitiveSignal AI")
    st.subheader("Advanced Multimodal Learning for Early Cognitive Risk Screening")
    show_disclaimer()

    st.markdown(
        """
**CognitiveSignal AI** is a research prototype that explores how *multimodal*
machine learning can support **early screening of cognitive risk**. It fuses
four families of signals into a single risk estimate:

- 🩺 **Clinical / cognitive** — MMSE, memory, attention, executive function, reaction time
- 🗣️ **Speech / acoustic-style** — pause rate, articulation rate, pitch & energy variability, MFCC statistics
- 📝 **Text / linguistic-style** — lexical diversity, repetition, sentence complexity, semantic coherence, filler words
- 🚶 **Behavioural / activity** — sleep, activity level, gait stability & variability, daily steps, movement entropy

### What this demo showcases
- A realistic **synthetic multimodal dataset**
- Baseline, advanced gradient boosting, and neural tabular models
- A **late-fusion stacking ensemble** across modalities
- Rigorous **evaluation** (5-fold CV, ROC-AUC OvR, confusion matrices)
- **Explainability** (SHAP when available, permutation importance fallback)
- An **ablation study** across modality combinations
- A downloadable **research report**
        """
    )

    backends = available_optional_backends()
    st.info(
        "Optional backends detected — "
        + ", ".join(f"{k}: {'✅' if v else '❌'}" for k, v in backends.items())
        + f" | Explainability backend: **{explainability_backend()}**"
    )

    st.markdown(
        "Use the sidebar to navigate. Start with **Dataset** to explore the data, "
        "then **Model Training** to train the models."
    )


def page_dataset():
    st.title("📊 Dataset")
    df = get_data()

    st.markdown(
        "The dataset is **fully synthetic** and generated to be logically "
        "consistent with cognitive screening research. No real or private "
        "medical data is used."
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Samples", f"{len(df):,}")
    c2.metric("Raw features", f"{len(ALL_FEATURES)}")
    c3.metric("Engineered features", f"{len(ENGINEERED_FEATURES)}")

    st.subheader("Class distribution")
    dist = df[TARGET_COLUMN].map(RISK_LABELS).value_counts()
    fig = px.bar(
        x=dist.index,
        y=dist.values,
        color=dist.index,
        labels={"x": "Risk class", "y": "Count"},
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig.update_layout(showlegend=False, height=360)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Sample rows")
    st.dataframe(df.head(25), use_container_width=True)

    with st.expander("Feature groups (modalities)"):
        for group, cols in FEATURE_GROUPS.items():
            st.markdown(f"**{group.capitalize()}**: {', '.join(cols)}")
        st.markdown(f"**Engineered**: {', '.join(ENGINEERED_FEATURES)}")

    st.subheader("Summary statistics")
    st.dataframe(df.describe().T, use_container_width=True)

    st.subheader("Feature correlation with risk")
    numeric = df.select_dtypes(include=[np.number])
    corr = numeric.corr()[TARGET_COLUMN].drop(TARGET_COLUMN).sort_values()
    fig2 = px.bar(
        x=corr.values,
        y=corr.index,
        orientation="h",
        labels={"x": "Correlation with risk label", "y": ""},
        color=corr.values,
        color_continuous_scale="RdYlGn_r",
    )
    fig2.update_layout(height=600, showlegend=False)
    st.plotly_chart(fig2, use_container_width=True)

    st.caption(f"Data file (relative path): `{os.path.relpath(get_default_data_path(), PROJECT_ROOT)}`")


def page_feature_engineering():
    st.title("🛠️ Feature Engineering")
    df = get_data()

    st.markdown(
        """
In addition to the raw multimodal features, we compute four interpretable
**composite indices**, each summarising one modality:

- **cognitive_composite** — normalised average of MMSE, memory, attention, executive function
- **speech_fluency_index** — articulation & pitch variability minus pause rate
- **linguistic_quality_index** — lexical diversity + coherence − repetition − filler words
- **mobility_index** — walking stability + activity + steps − gait variability

These provide higher-level signal and aid interpretation.
        """
    )

    st.subheader("Engineered feature distributions by risk class")
    feature = st.selectbox("Select an engineered feature", ENGINEERED_FEATURES)
    fig = px.violin(
        df,
        x=df[TARGET_COLUMN].map(RISK_LABELS),
        y=feature,
        color=df[TARGET_COLUMN].map(RISK_LABELS),
        box=True,
        points=False,
        labels={"x": "Risk class", "color": "Risk class"},
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig.update_layout(height=460)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Engineered feature values")
    st.dataframe(
        df[ENGINEERED_FEATURES + [TARGET_COLUMN]].head(20),
        use_container_width=True,
    )


def page_model_training():
    st.title("🤖 Model Training")
    st.markdown(
        "Click below to train all candidate models and the late-fusion "
        "ensemble. Results are cached for the session."
    )

    backends = available_optional_backends()
    st.caption(
        f"Advanced boosting backend in use: **{primary_advanced_model_name()}** "
        f"(xgboost: {backends['xgboost']}, lightgbm: {backends['lightgbm']}, "
        f"catboost: {backends['catboost']})"
    )

    if st.button("🚀 Train models", type="primary"):
        with st.spinner("Training models (this runs once and is cached)..."):
            train_all_models()
        st.success("Training complete! Explore the other pages.")

    if "trained" not in st.session_state:
        st.session_state["trained"] = False

    # Train automatically and show summary.
    bundle = train_all_models()
    st.session_state["trained"] = True

    st.subheader("Model comparison")
    st.dataframe(bundle["comparison"].round(4), use_container_width=True)
    st.success(f"🏆 Best model (by macro F1): **{bundle['best_name']}**")

    st.subheader("Macro F1 by model")
    comp = bundle["comparison"].dropna(subset=["Macro F1"])
    fig = px.bar(
        comp,
        x="Macro F1",
        y="Model",
        orientation="h",
        color="Macro F1",
        color_continuous_scale="Viridis",
    )
    fig.update_layout(height=420, yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, use_container_width=True)


def page_evaluation():
    st.title("📈 Advanced Evaluation")
    bundle = train_all_models()
    results = bundle["results"]

    model_name = st.selectbox(
        "Select a model to inspect", list(results.keys()),
        index=list(results.keys()).index(bundle["best_name"]),
    )
    metrics = results[model_name]

    metric_cards(metrics)

    c1, c2 = st.columns([1, 1])
    with c1:
        st.subheader("Confusion matrix")
        cm = np.array(metrics["confusion_matrix"])
        st.plotly_chart(
            plot_confusion(cm, metrics["classes"]), use_container_width=True
        )
    with c2:
        st.subheader("Classification report")
        st.code(metrics["classification_report"])
        if metrics.get("cv_mean") is not None:
            st.metric(
                "5-fold CV Macro F1",
                f"{metrics['cv_mean']:.3f} ± {metrics['cv_std']:.3f}",
            )

    st.subheader("Model comparison table")
    st.dataframe(bundle["comparison"].round(4), use_container_width=True)
    st.success(f"🏆 Best model (by macro F1): **{bundle['best_name']}**")

    # ---- Error analysis ------------------------------------------------
    st.subheader("Error analysis — misclassified samples")
    model = bundle["fitted"][model_name]
    y_pred = model.predict(bundle["X_test"])
    mis = get_misclassified(bundle["X_test"], bundle["y_test"], y_pred)
    if len(mis) == 0:
        st.info("No misclassified samples on the test set for this model.")
    else:
        mis_display = mis.copy()
        mis_display["true_label"] = mis_display["true_label"].map(RISK_LABELS)
        mis_display["predicted_label"] = mis_display["predicted_label"].map(RISK_LABELS)
        st.dataframe(mis_display.head(20), use_container_width=True)
        st.markdown(
            "**Possible reasons for misclassification:** borderline cases between "
            "adjacent risk bands (e.g. Low vs Moderate), conflicting signals across "
            "modalities (healthy clinical scores but degraded speech/behaviour), "
            "and the natural noise injected into the synthetic data. Such overlap is "
            "expected and motivates calibrated confidence and human review."
        )


def page_prediction():
    st.title("🔮 Risk Prediction")
    show_disclaimer()

    bundle = train_all_models()
    df = bundle["df"]

    st.markdown(
        "Enter feature values below. Defaults are set to dataset medians. The "
        "**Late-Fusion Ensemble** produces the final risk estimate."
    )

    # Build an input form grouped by modality.
    defaults = df.median(numeric_only=True)
    inputs = {}

    with st.form("prediction_form"):
        for group, cols in FEATURE_GROUPS.items():
            st.markdown(f"#### {group.capitalize()} features")
            grid = st.columns(3)
            for i, col in enumerate(cols):
                with grid[i % 3]:
                    if col == "gender":
                        inputs[col] = st.selectbox(
                            "gender (0=F, 1=M)", [0, 1],
                            index=int(defaults.get(col, 0)),
                        )
                    else:
                        col_series = df[col]
                        inputs[col] = st.number_input(
                            col,
                            value=float(defaults.get(col, 0.0)),
                            min_value=float(col_series.min()),
                            max_value=float(col_series.max()),
                            step=float(max((col_series.max() - col_series.min()) / 100.0, 0.01)),
                        )
        threshold = st.slider(
            "High-confidence threshold (uncertainty warning below this)",
            0.4, 0.95, 0.6, 0.05,
        )
        submitted = st.form_submit_button("Predict risk", type="primary")

    if submitted:
        # Build a single-row dataframe and engineer features.
        raw = pd.DataFrame([inputs])
        engineered = engineer_features(raw)
        features = bundle["features"]
        for f in features:
            if f not in engineered.columns:
                engineered[f] = defaults.get(f, 0.0)
        x_row = engineered[features]

        model = bundle["fitted"]["Late-Fusion Ensemble"]
        proba = model.predict_proba(x_row)[0]
        pred_class = int(np.argmax(proba))
        confidence = float(np.max(proba))

        st.markdown("---")
        c1, c2 = st.columns([1, 1])
        with c1:
            color = RISK_COLORS[pred_class]
            st.markdown(
                f"<h2 style='color:{color}'>Predicted: {RISK_LABELS[pred_class]}</h2>",
                unsafe_allow_html=True,
            )
            st.metric("Confidence", f"{confidence:.1%}")
            if confidence < threshold:
                st.error(
                    "⚠️ Low-confidence prediction — the model is uncertain. "
                    "Interpret with extra caution; human review is essential."
                )
            else:
                st.success("Confidence above the selected threshold.")
        with c2:
            prob_df = pd.DataFrame(
                {
                    "Risk class": [RISK_LABELS[i] for i in range(len(proba))],
                    "Probability": proba,
                }
            )
            fig = px.bar(
                prob_df, x="Risk class", y="Probability", color="Risk class",
                color_discrete_map={RISK_LABELS[i]: RISK_COLORS[i] for i in range(3)},
            )
            fig.update_layout(showlegend=False, height=320, yaxis_range=[0, 1])
            st.plotly_chart(fig, use_container_width=True)

        # Top contributing features (local explanation).
        st.subheader("Top contributing features")
        local = local_explanation(
            model, x_row, bundle["X_train"], feature_names=features, top_k=8
        )
        st.dataframe(local, use_container_width=True)

        st.subheader("Careful interpretation")
        st.info(
            "This estimate reflects patterns in **synthetic** data only. A risk "
            "band is **not a diagnosis**. Cognitive concerns must be evaluated by "
            "qualified healthcare professionals using validated clinical tools."
        )
        show_disclaimer()


def page_explainability():
    st.title("🔍 Explainability")
    bundle = train_all_models()

    st.markdown(
        f"Active explainability backend: **{explainability_backend()}** "
        "(SHAP is used when installed; otherwise permutation importance)."
    )

    model_name = st.selectbox(
        "Model to explain", list(bundle["fitted"].keys()),
        index=list(bundle["fitted"].keys()).index(bundle["best_name"]),
    )
    model = bundle["fitted"][model_name]

    st.subheader("Global feature importance")
    with st.spinner("Computing global importance..."):
        glob = global_explanation(
            model,
            bundle["X_test"],
            bundle["y_test"],
            feature_names=bundle["features"],
        )
    imp = glob["importance"]
    st.caption(f"Backend: {glob['backend']}")
    fig = px.bar(
        imp.head(15).iloc[::-1],
        x="importance",
        y="feature",
        orientation="h",
        color="importance",
        color_continuous_scale="Viridis",
    )
    fig.update_layout(height=520, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(imp, use_container_width=True)

    st.subheader("Local explanation for one prediction")
    idx = st.number_input(
        "Test sample index", min_value=0,
        max_value=len(bundle["X_test"]) - 1, value=0,
    )
    x_row = bundle["X_test"].iloc[[idx]]
    true_label = bundle["y_test"].iloc[idx]
    pred = int(model.predict(x_row)[0])
    st.write(
        f"True: **{RISK_LABELS[int(true_label)]}** | "
        f"Predicted: **{RISK_LABELS[pred]}**"
    )
    local = local_explanation(
        model, x_row, bundle["X_train"], feature_names=bundle["features"], top_k=10
    )
    fig2 = px.bar(
        local.iloc[::-1],
        x="contribution",
        y="feature",
        orientation="h",
        color="contribution",
        color_continuous_scale="RdBu",
    )
    fig2.update_layout(height=460, showlegend=False)
    st.plotly_chart(fig2, use_container_width=True)


def page_ablation():
    st.title("🧪 Ablation Study")
    bundle = train_all_models()
    df = bundle["df"]

    st.markdown(
        "How does performance change as we add modalities? A Random Forest is "
        "cross-validated (5-fold, macro F1) on each feature subset."
    )

    with st.spinner("Running ablation study..."):
        ablation = run_ablation(
            df, df[TARGET_COLUMN], n_splits=5, random_state=RANDOM_STATE
        )

    st.dataframe(ablation, use_container_width=True)

    fig = px.bar(
        ablation,
        x="CV Macro F1 (mean)",
        y="Configuration",
        orientation="h",
        error_x="CV Macro F1 (std)",
        color="CV Macro F1 (mean)",
        color_continuous_scale="Tealgrn",
    )
    fig.update_layout(height=460, yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, use_container_width=True)

    st.session_state["ablation_table"] = ablation
    st.markdown(
        "**Interpretation:** combining modalities generally improves performance "
        "over any single modality, which is the central hypothesis behind a "
        "multimodal fusion approach."
    )


def page_report():
    st.title("📄 Research Report")
    show_disclaimer()

    bundle = train_all_models()
    df = bundle["df"]

    best_metrics = bundle["results"][bundle["best_name"]]

    # Reuse ablation if already computed this session, else compute.
    ablation = st.session_state.get("ablation_table")
    if ablation is None:
        with st.spinner("Computing ablation for the report..."):
            ablation = run_ablation(
                df, df[TARGET_COLUMN], n_splits=5, random_state=RANDOM_STATE
            )

    with st.spinner("Computing global importance for the report..."):
        glob = global_explanation(
            bundle["fitted"][bundle["best_name"]],
            bundle["X_test"],
            bundle["y_test"],
            feature_names=bundle["features"],
        )

    dataset_info = {
        "n_samples": len(df),
        "n_features": len(bundle["features"]),
        "class_distribution": df[TARGET_COLUMN].map(RISK_LABELS).value_counts().to_dict(),
    }

    report_md = generate_report(
        comparison_table=bundle["comparison"],
        best_model_name=bundle["best_name"],
        best_model_metrics=best_metrics,
        ablation_table=ablation,
        importance_table=glob["importance"],
        explain_backend=glob["backend"],
        dataset_info=dataset_info,
        backends=available_optional_backends(),
    )

    st.download_button(
        "⬇️ Download research report (Markdown)",
        data=report_md,
        file_name="cognitive_signal_ai_report.md",
        mime="text/markdown",
        type="primary",
    )

    st.markdown("---")
    st.markdown(report_md)


def page_about():
    st.title("ℹ️ About")
    st.markdown(
        f"""
### {PROJECT_TITLE}

CognitiveSignal AI is an **independent research prototype** built to
demonstrate a modern, multimodal machine-learning pipeline for early cognitive
risk screening. It is inspired by the broad field of AI-based cognitive
screening research but does **not** reproduce any specific funded project
title or proprietary system.

**Tech stack:** Python, Streamlit, pandas, numpy, scikit-learn, matplotlib,
plotly, joblib, with optional XGBoost/LightGBM/CatBoost and SHAP.

**Architecture highlights**
- Multimodal synthetic dataset (clinical, speech, text, behavioural)
- Baseline, advanced boosting and neural tabular models
- Late-fusion stacking ensemble
- Cross-validated evaluation, explainability and ablation
- Downloadable research report

**Author note:** This is a portfolio/research demo intended to showcase ML
engineering and multimodal modelling — not a product.
        """
    )
    show_disclaimer()


# ===========================================================================
# Router
# ===========================================================================
PAGES = {
    "Home": page_home,
    "Dataset": page_dataset,
    "Feature Engineering": page_feature_engineering,
    "Model Training": page_model_training,
    "Advanced Evaluation": page_evaluation,
    "Risk Prediction": page_prediction,
    "Explainability": page_explainability,
    "Ablation Study": page_ablation,
    "Research Report": page_report,
    "About": page_about,
}


def main():
    st.sidebar.title("🧠 CognitiveSignal AI")
    st.sidebar.caption("Advanced Multimodal Cognitive Risk Screening — research demo")
    choice = st.sidebar.radio("Navigate", list(PAGES.keys()))
    st.sidebar.markdown("---")
    st.sidebar.info(
        "Academic / research demonstration only. Not a medical diagnosis tool."
    )
    PAGES[choice]()


if __name__ == "__main__":
    main()
