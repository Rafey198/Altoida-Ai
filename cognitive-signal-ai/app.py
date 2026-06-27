"""
CognitiveSignal AI - Advanced Multimodal Learning for Early Cognitive Risk Screening
====================================================================================

Streamlit research demo with a polished, modern "AI research dashboard" UI.

Run locally with::

    streamlit run app.py

This is an **academic / research demonstration only**. It is NOT a medical
diagnosis tool. See the disclaimer shown on the Home, Risk Prediction and
Research Report pages.

NOTE ON THE UI OVERHAUL
-----------------------
The machine-learning pipeline (data, training, fusion, evaluation,
explainability, ablation, report) is unchanged. All visual upgrades live in
``src/ui.py`` (CSS theme, glassmorphism cards, gradients, animations and
deployment-safe Plotly 3D / radar / gauge visuals). Sections updated for the UI
are marked with ``# [UI]`` comments.
"""

from __future__ import annotations

import os
import sys
import time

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

# [UI] Import the presentation layer (theme + components + Plotly visuals).
from src import ui  # noqa: E402

# ---------------------------------------------------------------------------
# Page configuration & constants
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="CognitiveSignal AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# [UI] Shared, professional risk colour palette (from the UI module).
RISK_COLORS = ui.RISK_COLORS
RANDOM_STATE = 42

# Gradients used by the feature-group cards.
GROUP_STYLES = {
    "clinical": ("🩺", "linear-gradient(135deg,#4F46E5,#6366F1)"),
    "speech": ("🗣️", "linear-gradient(135deg,#7C3AED,#A855F7)"),
    "text": ("📝", "linear-gradient(135deg,#0891B2,#06B6D4)"),
    "behavioral": ("🚶", "linear-gradient(135deg,#0D9488,#14B8A6)"),
}


# ---------------------------------------------------------------------------
# Cached data / model helpers (cache keeps the app responsive). UNCHANGED LOGIC.
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_data() -> pd.DataFrame:
    """Load (and engineer) the bundled synthetic dataset."""
    return load_data()


@st.cache_resource(show_spinner=False)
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


def get_trained_bundle():
    """[UI] Train (once) with a smooth progress indicator, then cache."""
    # Show progress only the first time (cache miss); reruns are instant.
    if "models_ready" not in st.session_state:
        progress = st.progress(0, text="Initialising multimodal models...")
        steps = [
            "Loading synthetic multimodal dataset...",
            "Training baseline & advanced models...",
            "Cross-validating (5-fold stratified)...",
            "Building late-fusion stacking ensemble...",
            "Finalising evaluation...",
        ]
        for i, msg in enumerate(steps[:-1]):
            progress.progress(int((i + 1) / len(steps) * 70), text=msg)
            time.sleep(0.12)
        bundle = train_all_models()
        progress.progress(100, text="Models ready.")
        time.sleep(0.2)
        progress.empty()
        st.session_state["models_ready"] = True
        return bundle
    return train_all_models()


def plot_confusion(cm, classes):
    """[UI] Confusion matrix heatmap with the shared modern style."""
    labels = [RISK_LABELS[c] for c in classes]
    fig = px.imshow(
        cm,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Purples",
        labels=dict(x="Predicted", y="True", color="Count"),
    )
    return ui.style_fig(fig, height=420, title="Confusion Matrix")


# ===========================================================================
# PAGES
# ===========================================================================
def page_home():
    # [UI] Animated gradient hero section.
    ui.render_hero(
        title="🧠 CognitiveSignal AI",
        subtitle="Advanced Multimodal Learning for Early Cognitive Risk Screening — "
        "fusing clinical, speech, language and behavioural signals into an "
        "interpretable risk estimate.",
        badges=[
            "Multimodal Fusion",
            "Explainable AI",
            "3D Risk Clusters",
            "Research Prototype",
        ],
    )

    df = get_data()
    backends = available_optional_backends()

    # [UI] Headline metric cards (modern dashboard style).
    ui.metric_cards(
        [
            {"label": "Samples", "value": f"{len(df):,}", "icon": "📊", "accent": ui.COLORS["indigo"]},
            {"label": "Modalities", "value": "4", "icon": "🧩", "accent": ui.COLORS["cyan"]},
            {"label": "Features", "value": f"{len(ALL_FEATURES)+len(ENGINEERED_FEATURES)}", "icon": "🔬", "accent": ui.COLORS["violet"]},
            {"label": "Risk Classes", "value": "3", "icon": "🎯", "accent": ui.COLORS["teal"]},
        ]
    )

    ui.disclaimer_box(DISCLAIMER)

    # [UI] Animated modality cards.
    ui.section_title("Four Signal Modalities", "The system fuses complementary streams of evidence")
    cols = st.columns(2)
    preview = {
        "clinical": ["mmse_score", "memory_score", "attention_score", "reaction_time_ms"],
        "speech": ["speech_pause_rate", "articulation_rate", "pitch_variability"],
        "text": ["lexical_diversity", "semantic_coherence_score", "filler_word_rate"],
        "behavioral": ["walking_stability", "gait_variability", "daily_steps"],
    }
    titles = {"clinical": "Clinical / Cognitive", "speech": "Speech / Acoustic",
              "text": "Text / Linguistic", "behavioral": "Behavioural / Activity"}
    for i, group in enumerate(["clinical", "speech", "text", "behavioral"]):
        icon, grad = GROUP_STYLES[group]
        with cols[i % 2]:
            st.markdown(
                ui.feature_group_card(titles[group], icon, grad, preview[group]),
                unsafe_allow_html=True,
            )

    # [UI] What the demo showcases + start guidance.
    ui.section_title("What This Demo Showcases")
    c1, c2 = st.columns([1.3, 1])
    with c1:
        st.markdown(
            """
- 🧪 A realistic **synthetic multimodal dataset** (no private medical data)
- 🤖 Baseline, advanced gradient boosting & neural tabular models
- 🔗 A **late-fusion stacking ensemble** across modalities
- 📈 Rigorous **evaluation** (5-fold CV, ROC-AUC OvR, confusion matrices)
- 🔍 **Explainability** (SHAP with permutation-importance fallback)
- 🧬 An **ablation study** and a downloadable **research report**
            """
        )
    with c2:
        st.markdown(
            f"""
            <div class="cs-glass">
                <h4 style="margin-top:0;">🚀 Start the demo</h4>
                <p style="color:#475569;margin:0;">Use the sidebar to navigate:</p>
                <ol style="color:#475569;margin:8px 0 0 18px;padding:0;">
                    <li><b>Dataset</b> — explore the 3D risk space</li>
                    <li><b>Model Training</b> — train & compare</li>
                    <li><b>Risk Prediction</b> — try the live form</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        f"<p style='color:#64748B'>Optional backends — "
        + " · ".join(f"<b>{k}</b>: {'✅' if v else '❌'}" for k, v in backends.items())
        + f" · Explainability: <b>{explainability_backend()}</b></p>",
        unsafe_allow_html=True,
    )


def page_dataset():
    ui.section_title("📊 Dataset", "Fully synthetic, logically-consistent multimodal cognitive data")

    df = get_data()
    missing = int(df.isna().sum().sum())

    # [UI] Summary cards.
    ui.metric_cards(
        [
            {"label": "Samples", "value": f"{len(df):,}", "icon": "📦", "accent": ui.COLORS["indigo"]},
            {"label": "Raw Features", "value": f"{len(ALL_FEATURES)}", "icon": "🧮", "accent": ui.COLORS["cyan"]},
            {"label": "Engineered", "value": f"{len(ENGINEERED_FEATURES)}", "icon": "⚙️", "accent": ui.COLORS["violet"]},
            {"label": "Missing Values", "value": f"{missing}", "icon": "✅", "accent": ui.COLORS["emerald"]},
        ]
    )

    c1, c2 = st.columns([1, 1])
    with c1:
        # [UI] Class distribution.
        st.markdown("##### Class distribution")
        dist = df[TARGET_COLUMN].map(RISK_LABELS).value_counts()
        order = [RISK_LABELS[i] for i in range(3) if RISK_LABELS[i] in dist.index]
        fig = px.bar(
            x=order,
            y=[dist[o] for o in order],
            color=order,
            color_discrete_map={RISK_LABELS[i]: RISK_COLORS[i] for i in range(3)},
            labels={"x": "Risk class", "y": "Count"},
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(ui.style_fig(fig, height=340), use_container_width=True)
    with c2:
        # [UI] Missing-values chart (data quality).
        st.markdown("##### Data completeness (missing values per feature)")
        miss = df.isna().sum()
        fig_m = px.bar(
            x=miss.values, y=miss.index, orientation="h",
            labels={"x": "Missing", "y": ""},
            color_discrete_sequence=[ui.COLORS["emerald"]],
        )
        st.plotly_chart(ui.style_fig(fig_m, height=340), use_container_width=True)
        if missing == 0:
            st.success("No missing values — the dataset is complete.")

    # [UI] 3D multimodal risk cluster space (Plotly, Cloud-safe).
    ui.section_title("🧬 3D Multimodal Risk Cluster Space", "Interactive — rotate, zoom and hover")
    axis_options = ALL_FEATURES
    a1, a2, a3 = st.columns(3)
    with a1:
        x_ax = st.selectbox("X axis", axis_options, index=axis_options.index("memory_score"))
    with a2:
        y_ax = st.selectbox("Y axis", axis_options, index=axis_options.index("speech_pause_rate"))
    with a3:
        z_ax = st.selectbox("Z axis", axis_options, index=axis_options.index("walking_stability"))
    fig3d = ui.feature_space_3d(df, RISK_LABELS, TARGET_COLUMN, x=x_ax, y=y_ax, z=z_ax)
    st.plotly_chart(fig3d, use_container_width=True)

    with st.expander("🔎 Sample rows & feature groups"):
        st.dataframe(df.head(25), use_container_width=True)
        for group, cols in FEATURE_GROUPS.items():
            st.markdown(f"**{group.capitalize()}**: {', '.join(cols)}")
        st.markdown(f"**Engineered**: {', '.join(ENGINEERED_FEATURES)}")

    # [UI] Correlation with risk.
    ui.section_title("Feature correlation with risk")
    numeric = df.select_dtypes(include=[np.number])
    corr = numeric.corr()[TARGET_COLUMN].drop(TARGET_COLUMN).sort_values()
    fig2 = px.bar(
        x=corr.values, y=corr.index, orientation="h",
        labels={"x": "Correlation with risk label", "y": ""},
        color=corr.values, color_continuous_scale="RdYlGn_r",
    )
    fig2.update_layout(showlegend=False)
    st.plotly_chart(ui.style_fig(fig2, height=620), use_container_width=True)

    st.caption(f"Data file (relative path): `{os.path.relpath(get_default_data_path(), PROJECT_ROOT)}`")


def page_feature_engineering():
    ui.section_title("🛠️ Feature Engineering", "Modality grouping and interpretable composite indices")
    df = get_data()

    # [UI] Feature group cards (clinical / speech / text / behavioural).
    cols = st.columns(2)
    titles = {"clinical": "Clinical / Cognitive", "speech": "Speech / Acoustic",
              "text": "Text / Linguistic", "behavioral": "Behavioural / Activity"}
    for i, group in enumerate(["clinical", "speech", "text", "behavioral"]):
        icon, grad = GROUP_STYLES[group]
        with cols[i % 2]:
            st.markdown(
                ui.feature_group_card(titles[group], icon, grad, FEATURE_GROUPS[group]),
                unsafe_allow_html=True,
            )

    st.markdown(
        """
        <div class="cs-glass">
        <h4 style="margin-top:0;">Engineered composite indices</h4>
        <ul style="color:#475569;margin:0;">
          <li><b>cognitive_composite</b> — normalised average of MMSE, memory, attention, executive function</li>
          <li><b>speech_fluency_index</b> — articulation & pitch variability minus pause rate</li>
          <li><b>linguistic_quality_index</b> — lexical diversity + coherence − repetition − filler words</li>
          <li><b>mobility_index</b> — walking stability + activity + steps − gait variability</li>
        </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    ui.section_title("Engineered feature distributions by risk class")
    feature = st.selectbox("Select an engineered feature", ENGINEERED_FEATURES)
    fig = px.violin(
        df, x=df[TARGET_COLUMN].map(RISK_LABELS), y=feature,
        color=df[TARGET_COLUMN].map(RISK_LABELS), box=True, points=False,
        labels={"x": "Risk class", "color": "Risk class"},
        color_discrete_map={RISK_LABELS[i]: RISK_COLORS[i] for i in range(3)},
    )
    st.plotly_chart(ui.style_fig(fig, height=460), use_container_width=True)
    st.dataframe(df[ENGINEERED_FEATURES + [TARGET_COLUMN]].head(20), use_container_width=True)


def page_model_training():
    ui.section_title("🤖 Model Training", "Train & compare baselines, boosting, neural and fusion models")

    backends = available_optional_backends()
    st.markdown(
        f"<div class='cs-glass'>Advanced boosting backend in use: "
        f"<b>{primary_advanced_model_name()}</b> &nbsp;·&nbsp; "
        f"xgboost: {'✅' if backends['xgboost'] else '❌'} &nbsp; "
        f"lightgbm: {'✅' if backends['lightgbm'] else '❌'} &nbsp; "
        f"catboost: {'✅' if backends['catboost'] else '❌'}</div>",
        unsafe_allow_html=True,
    )

    # [UI] Smooth progress indicator during (first) training.
    bundle = get_trained_bundle()

    best = bundle["best_name"]
    bm = bundle["results"][best]

    # [UI] Best-model headline cards.
    ui.section_title("🏆 Best model", best)
    ui.metric_cards(
        [
            {"label": "Accuracy", "value": f"{bm['accuracy']:.3f}", "icon": "🎯", "accent": ui.COLORS["indigo"]},
            {"label": "Macro F1", "value": f"{bm['macro_f1']:.3f}", "icon": "📐", "accent": ui.COLORS["violet"]},
            {"label": "Macro Recall", "value": f"{bm['macro_recall']:.3f}", "icon": "🔁", "accent": ui.COLORS["cyan"]},
            {"label": "ROC-AUC (OvR)", "value": f"{bm['roc_auc_ovr']:.3f}" if bm.get("roc_auc_ovr") else "N/A", "icon": "📈", "accent": ui.COLORS["teal"]},
        ]
    )

    # [UI] Animated model performance race.
    race = ui.animated_metric_race(bundle["comparison"])
    if race is not None:
        st.plotly_chart(race, use_container_width=True)

    st.subheader("Model comparison")
    st.dataframe(bundle["comparison"].round(4), use_container_width=True)


def page_evaluation():
    ui.section_title("📈 Advanced Evaluation", "Per-model metrics, confusion matrix, CV and error analysis")
    bundle = get_trained_bundle()
    results = bundle["results"]

    model_name = st.selectbox(
        "Select a model to inspect", list(results.keys()),
        index=list(results.keys()).index(bundle["best_name"]),
    )
    metrics = results[model_name]

    # [UI] Metric dashboard cards.
    ui.metric_cards(
        [
            {"label": "Accuracy", "value": f"{metrics['accuracy']:.3f}", "icon": "🎯", "accent": ui.COLORS["indigo"]},
            {"label": "Macro Precision", "value": f"{metrics['macro_precision']:.3f}", "icon": "🔬", "accent": ui.COLORS["cyan"]},
            {"label": "Macro Recall", "value": f"{metrics['macro_recall']:.3f}", "icon": "🔁", "accent": ui.COLORS["violet"]},
            {"label": "Macro F1", "value": f"{metrics['macro_f1']:.3f}", "icon": "📐", "accent": ui.COLORS["teal"]},
            {"label": "ROC-AUC (OvR)", "value": f"{metrics['roc_auc_ovr']:.3f}" if metrics.get("roc_auc_ovr") else "N/A", "icon": "📈", "accent": ui.COLORS["emerald"]},
        ]
    )

    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("##### Confusion matrix")
        cm = np.array(metrics["confusion_matrix"])
        st.plotly_chart(plot_confusion(cm, metrics["classes"]), use_container_width=True)
    with c2:
        st.markdown("##### Cross-validation (5-fold stratified)")
        if metrics.get("cv_mean") is not None:
            st.plotly_chart(
                ui.confidence_gauge(metrics["cv_mean"], ui.COLORS["indigo"]),
                use_container_width=True,
            )
            st.caption(
                f"CV Macro F1: {metrics['cv_mean']:.3f} ± {metrics['cv_std']:.3f}"
            )
        else:
            st.info("Cross-validation not computed for the fusion ensemble.")
        st.markdown("##### Classification report")
        st.code(metrics["classification_report"])

    st.subheader("Model comparison table")
    st.dataframe(bundle["comparison"].round(4), use_container_width=True)
    st.success(f"🏆 Best model (by macro F1): **{bundle['best_name']}**")

    # ---- Error analysis ------------------------------------------------
    ui.section_title("🔬 Error analysis", "Misclassified test samples")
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
            "**Possible reasons:** borderline cases between adjacent risk bands, "
            "conflicting signals across modalities (healthy clinical scores but "
            "degraded speech/behaviour), and the natural noise in the synthetic data. "
            "Such overlap motivates calibrated confidence and human review."
        )


def page_prediction():
    ui.section_title("🔮 Risk Prediction", "Enter a profile to estimate cognitive risk")
    ui.disclaimer_box(DISCLAIMER)

    bundle = get_trained_bundle()
    df = bundle["df"]
    defaults = df.median(numeric_only=True)
    inputs = {}

    # [UI] Clean grouped input form.
    with st.form("prediction_form"):
        for group, cols in FEATURE_GROUPS.items():
            icon, _ = GROUP_STYLES[group]
            st.markdown(f"#### {icon} {group.capitalize()} features")
            grid = st.columns(3)
            for i, col in enumerate(cols):
                with grid[i % 3]:
                    if col == "gender":
                        inputs[col] = st.selectbox(
                            "gender (0=F, 1=M)", [0, 1], index=int(defaults.get(col, 0))
                        )
                    else:
                        s = df[col]
                        inputs[col] = st.number_input(
                            col, value=float(defaults.get(col, 0.0)),
                            min_value=float(s.min()), max_value=float(s.max()),
                            step=float(max((s.max() - s.min()) / 100.0, 0.01)),
                        )
        threshold = st.slider(
            "High-confidence threshold (uncertainty warning below this)",
            0.4, 0.95, 0.6, 0.05,
        )
        submitted = st.form_submit_button("🔮 Predict risk", type="primary")

    if submitted:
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
        color = RISK_COLORS[pred_class]

        st.markdown("---")
        # [UI] Big risk result card + confidence gauge.
        c1, c2 = st.columns([1, 1])
        with c1:
            ui.risk_result_card(RISK_LABELS[pred_class], confidence, color)
            if confidence < threshold:
                st.error("⚠️ Low-confidence prediction — interpret with extra caution; human review is essential.")
            else:
                st.success("Confidence above the selected threshold.")
        with c2:
            st.plotly_chart(ui.confidence_gauge(confidence, color), use_container_width=True)

        c3, c4 = st.columns([1, 1])
        with c3:
            st.markdown("##### Class probabilities")
            prob_df = pd.DataFrame(
                {"Risk class": [RISK_LABELS[i] for i in range(len(proba))], "Probability": proba}
            )
            fig = px.bar(
                prob_df, x="Risk class", y="Probability", color="Risk class",
                color_discrete_map={RISK_LABELS[i]: RISK_COLORS[i] for i in range(3)},
            )
            fig.update_layout(showlegend=False, yaxis_range=[0, 1])
            st.plotly_chart(ui.style_fig(fig, height=360), use_container_width=True)
        with c4:
            # [UI] Interactive radar/spider chart for the modality profile.
            st.markdown("##### Modality health profile")
            comp_cols = ENGINEERED_FEATURES
            mins, maxs = df[comp_cols].min(), df[comp_cols].max()
            rng = (maxs - mins).replace(0, 1.0)
            patient = ((engineered[comp_cols].iloc[0] - mins) / rng).clip(0, 1)
            population = ((df[comp_cols].mean() - mins) / rng).clip(0, 1)
            radar_labels = ["Cognitive", "Speech", "Linguistic", "Mobility"]
            st.plotly_chart(
                ui.radar_profile(radar_labels, patient.values, population.values),
                use_container_width=True,
            )

        # [UI] Top contributing features.
        ui.section_title("Top contributing features")
        local = local_explanation(model, x_row, bundle["X_train"], feature_names=features, top_k=8)
        fig_c = px.bar(
            local.iloc[::-1], x="contribution", y="feature", orientation="h",
            color="contribution", color_continuous_scale="RdBu",
        )
        fig_c.update_layout(showlegend=False)
        st.plotly_chart(ui.style_fig(fig_c, height=380), use_container_width=True)

        st.info(
            "This estimate reflects patterns in **synthetic** data only. A risk band "
            "is **not a diagnosis**. Cognitive concerns must be evaluated by qualified "
            "healthcare professionals using validated clinical tools."
        )
        ui.disclaimer_box(DISCLAIMER)


def page_explainability():
    ui.section_title("🔍 Explainability", f"Backend: {explainability_backend()} (SHAP when available, else permutation importance)")
    bundle = get_trained_bundle()

    model_name = st.selectbox(
        "Model to explain", list(bundle["fitted"].keys()),
        index=list(bundle["fitted"].keys()).index(bundle["best_name"]),
    )
    model = bundle["fitted"][model_name]

    st.subheader("Global feature importance")
    with st.spinner("Computing global importance..."):
        glob = global_explanation(
            model, bundle["X_test"], bundle["y_test"], feature_names=bundle["features"]
        )
    imp = glob["importance"]
    st.caption(f"Backend: {glob['backend']}")
    fig = px.bar(
        imp.head(15).iloc[::-1], x="importance", y="feature", orientation="h",
        color="importance", color_continuous_scale="Viridis",
    )
    fig.update_layout(showlegend=False)
    st.plotly_chart(ui.style_fig(fig, height=520), use_container_width=True)
    st.dataframe(imp, use_container_width=True)

    st.subheader("Local explanation for one prediction")
    idx = st.number_input(
        "Test sample index", min_value=0, max_value=len(bundle["X_test"]) - 1, value=0
    )
    x_row = bundle["X_test"].iloc[[idx]]
    true_label = bundle["y_test"].iloc[idx]
    pred = int(model.predict(x_row)[0])
    cc1, cc2 = st.columns(2)
    cc1.markdown(
        f"<div class='cs-glass'>True: <b style='color:{RISK_COLORS[int(true_label)]}'>{RISK_LABELS[int(true_label)]}</b></div>",
        unsafe_allow_html=True,
    )
    cc2.markdown(
        f"<div class='cs-glass'>Predicted: <b style='color:{RISK_COLORS[pred]}'>{RISK_LABELS[pred]}</b></div>",
        unsafe_allow_html=True,
    )
    local = local_explanation(model, x_row, bundle["X_train"], feature_names=bundle["features"], top_k=10)
    fig2 = px.bar(
        local.iloc[::-1], x="contribution", y="feature", orientation="h",
        color="contribution", color_continuous_scale="RdBu",
    )
    fig2.update_layout(showlegend=False)
    st.plotly_chart(ui.style_fig(fig2, height=460), use_container_width=True)


def page_ablation():
    ui.section_title("🧪 Ablation Study", "How performance grows as modalities are combined")
    bundle = get_trained_bundle()
    df = bundle["df"]

    with st.spinner("Running ablation study (5-fold CV)..."):
        ablation = run_ablation(df, df[TARGET_COLUMN], n_splits=5, random_state=RANDOM_STATE)
    st.session_state["ablation_table"] = ablation

    c1, c2 = st.columns([1.2, 1])
    with c1:
        fig = px.bar(
            ablation, x="CV Macro F1 (mean)", y="Configuration", orientation="h",
            error_x="CV Macro F1 (std)", color="CV Macro F1 (mean)",
            color_continuous_scale="Tealgrn",
        )
        fig.update_layout(yaxis={"categoryorder": "total ascending"}, showlegend=False)
        st.plotly_chart(ui.style_fig(fig, height=460, title="Modality combinations"), use_container_width=True)
    with c2:
        # [UI] Trend line showing the additive benefit of modalities.
        fig2 = px.line(
            ablation, x="Configuration", y="CV Macro F1 (mean)", markers=True,
            color_discrete_sequence=[ui.COLORS["indigo"]],
        )
        fig2.update_xaxes(tickangle=35)
        st.plotly_chart(ui.style_fig(fig2, height=460, title="Performance trend"), use_container_width=True)

    st.dataframe(ablation, use_container_width=True)
    st.markdown(
        "<div class='cs-glass'><b>Interpretation:</b> combining modalities generally "
        "improves performance over any single modality — the central hypothesis behind "
        "a multimodal fusion approach.</div>",
        unsafe_allow_html=True,
    )


def page_report():
    ui.section_title("📄 Research Report", "Auto-generated, downloadable research summary")
    ui.disclaimer_box(DISCLAIMER)

    bundle = get_trained_bundle()
    df = bundle["df"]
    best_metrics = bundle["results"][bundle["best_name"]]

    ablation = st.session_state.get("ablation_table")
    if ablation is None:
        with st.spinner("Computing ablation for the report..."):
            ablation = run_ablation(df, df[TARGET_COLUMN], n_splits=5, random_state=RANDOM_STATE)

    with st.spinner("Computing global importance for the report..."):
        glob = global_explanation(
            bundle["fitted"][bundle["best_name"]],
            bundle["X_test"], bundle["y_test"], feature_names=bundle["features"],
        )

    dataset_info = {
        "n_samples": len(df),
        "n_features": len(bundle["features"]),
        "class_distribution": df[TARGET_COLUMN].map(RISK_LABELS).value_counts().to_dict(),
    }
    report_md = generate_report(
        comparison_table=bundle["comparison"], best_model_name=bundle["best_name"],
        best_model_metrics=best_metrics, ablation_table=ablation,
        importance_table=glob["importance"], explain_backend=glob["backend"],
        dataset_info=dataset_info, backends=available_optional_backends(),
    )

    # [UI] Clean download panel.
    st.markdown(
        "<div class='cs-glass'><h4 style='margin-top:0;'>⬇️ Download the report</h4>"
        "<p style='color:#475569;margin:0;'>A complete Markdown research report including "
        "dataset description, model architecture, comparison, best-model metrics, ablation "
        "results, explainability summary, limitations, disclaimer and future work.</p></div>",
        unsafe_allow_html=True,
    )
    st.download_button(
        "⬇️ Download research report (Markdown)", data=report_md,
        file_name="cognitive_signal_ai_report.md", mime="text/markdown", type="primary",
    )

    with st.expander("📖 Preview report", expanded=True):
        st.markdown(report_md)


def page_about():
    ui.render_hero(
        title="ℹ️ About CognitiveSignal AI",
        subtitle="An independent research prototype demonstrating a modern, multimodal "
        "machine-learning pipeline for early cognitive risk screening.",
        badges=["Python", "Streamlit", "scikit-learn", "Plotly", "SHAP"],
    )

    # [UI] Visual pipeline diagram.
    ui.section_title("End-to-end pipeline")
    ui.pipeline_diagram(
        ["Multimodal data", "Feature engineering", "Per-modality models",
         "Late-fusion ensemble", "Risk + explanation"]
    )

    st.markdown(
        f"""
        <div class="cs-glass">
        <p style="color:#475569;">CognitiveSignal AI is inspired by the broad field of
        AI-based cognitive screening research but does <b>not</b> reproduce any specific
        funded project title or proprietary system. It is built to showcase ML engineering
        and multimodal modelling — <b>not a product</b>.</p>
        <p style="color:#475569;margin:0;"><b>Tech stack:</b> Python, Streamlit, pandas,
        numpy, scikit-learn, matplotlib, plotly, joblib, with optional
        XGBoost/LightGBM/CatBoost and SHAP.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    ui.metric_cards(
        [
            {"label": "Modalities fused", "value": "4", "icon": "🧩", "accent": ui.COLORS["indigo"]},
            {"label": "Candidate models", "value": "5+", "icon": "🤖", "accent": ui.COLORS["violet"]},
            {"label": "CV folds", "value": "5", "icon": "🔁", "accent": ui.COLORS["cyan"]},
            {"label": "Pages", "value": "10", "icon": "🗂️", "accent": ui.COLORS["teal"]},
        ]
    )
    ui.disclaimer_box(DISCLAIMER)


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
    # [UI] Inject the global theme once per run.
    ui.load_css()

    st.sidebar.markdown(
        "<h2 style='margin-bottom:0;'>🧠 CognitiveSignal AI</h2>"
        "<p style='font-size:0.82rem;opacity:0.8;margin-top:4px;'>Advanced Multimodal "
        "Cognitive Risk Screening — research demo</p>",
        unsafe_allow_html=True,
    )
    choice = st.sidebar.radio("Navigate", list(PAGES.keys()))
    st.sidebar.markdown("---")
    st.sidebar.info("Academic / research demonstration only. Not a medical diagnosis tool.")
    PAGES[choice]()


if __name__ == "__main__":
    main()
