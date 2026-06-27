"""
ui.py
=====

Presentation layer for the CognitiveSignal AI Streamlit app.

This module centralises all of the *visual* concerns so that ``app.py`` stays
focused on wiring pages together. It provides:

* :func:`load_css` - injects a modern glassmorphism / gradient theme.
* Reusable HTML components (hero, section titles, metric cards, disclaimer,
  pipeline diagram, etc.).
* Lightweight, deployment-safe Plotly visual helpers (3D feature space, radar
  profile, confidence gauge, animated metric race, styled charts).

Everything here is pure Python + Streamlit + Plotly, so it deploys cleanly on
Streamlit Community Cloud with no heavy frontend dependencies and works
offline. An *optional* Lottie animation helper is included with a safe
no-op fallback when ``streamlit-lottie`` is not installed.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Professional AI / healthcare colour palette
# ---------------------------------------------------------------------------
COLORS = {
    "indigo": "#6366F1",
    "violet": "#8B5CF6",
    "cyan": "#06B6D4",
    "teal": "#14B8A6",
    "emerald": "#10B981",  # Low risk
    "amber": "#F59E0B",    # Moderate risk
    "rose": "#EF4444",     # High risk
    "slate": "#1E293B",
    "muted": "#64748B",
}

# Risk class -> colour (aligned across the whole app).
RISK_COLORS = {0: COLORS["emerald"], 1: COLORS["amber"], 2: COLORS["rose"]}

# Shared categorical palette for charts.
CHART_SEQUENCE = [
    COLORS["indigo"],
    COLORS["cyan"],
    COLORS["violet"],
    COLORS["teal"],
    COLORS["amber"],
    COLORS["rose"],
]

# Optional Lottie support (safe fallback if not installed).
try:  # pragma: no cover - depends on environment
    from streamlit_lottie import st_lottie  # type: ignore

    HAS_LOTTIE = True
except Exception:  # pragma: no cover
    HAS_LOTTIE = False


# ===========================================================================
# 1. Global CSS theme (gradients, glassmorphism, animations)
# ===========================================================================
def load_css() -> None:
    """Inject the global CSS theme. Call once near the top of the app."""
    st.markdown(
        """
        <style>
        /* ---- Imported font ------------------------------------------- */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"]  {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        /* ---- App background: soft layered gradient ------------------- */
        .stApp {
            background:
                radial-gradient(1200px 600px at 10% -10%, rgba(99,102,241,0.12), transparent 60%),
                radial-gradient(1000px 500px at 110% 10%, rgba(6,182,212,0.12), transparent 55%),
                linear-gradient(180deg, #F7F8FC 0%, #EEF1F9 100%);
            background-attachment: fixed;
        }

        /* ---- Keyframe animations (lightweight, CSS-only) ------------- */
        @keyframes fadeInUp {
            from { opacity: 0; transform: translateY(16px); }
            to   { opacity: 1; transform: translateY(0); }
        }
        @keyframes gradientShift {
            0%   { background-position: 0% 50%; }
            50%  { background-position: 100% 50%; }
            100% { background-position: 0% 50%; }
        }
        @keyframes float {
            0%   { transform: translateY(0px); }
            50%  { transform: translateY(-10px); }
            100% { transform: translateY(0px); }
        }
        @keyframes pulseGlow {
            0%   { box-shadow: 0 0 0 0 rgba(99,102,241,0.45); }
            70%  { box-shadow: 0 0 0 14px rgba(99,102,241,0); }
            100% { box-shadow: 0 0 0 0 rgba(99,102,241,0); }
        }

        /* ---- Hero section -------------------------------------------- */
        .cs-hero {
            position: relative;
            border-radius: 26px;
            padding: 48px 40px;
            margin: 4px 0 26px 0;
            color: #fff;
            background: linear-gradient(120deg, #4F46E5, #7C3AED, #06B6D4, #4F46E5);
            background-size: 300% 300%;
            animation: gradientShift 14s ease infinite, fadeInUp 0.7s ease both;
            box-shadow: 0 24px 60px -20px rgba(79,70,229,0.55);
            overflow: hidden;
        }
        .cs-hero::after {
            content: "";
            position: absolute;
            top: -60px; right: -40px;
            width: 240px; height: 240px;
            background: radial-gradient(circle, rgba(255,255,255,0.30), transparent 70%);
            border-radius: 50%;
            animation: float 6s ease-in-out infinite;
        }
        .cs-hero h1 {
            font-size: 2.5rem; font-weight: 800; margin: 0 0 8px 0;
            letter-spacing: -0.5px; line-height: 1.1;
        }
        .cs-hero p.subtitle {
            font-size: 1.12rem; font-weight: 500; opacity: 0.95; margin: 0;
            max-width: 760px;
        }
        .cs-hero .badge-row { margin-top: 18px; }
        .cs-badge {
            display: inline-block; padding: 6px 14px; margin: 4px 8px 0 0;
            background: rgba(255,255,255,0.18); border: 1px solid rgba(255,255,255,0.35);
            border-radius: 999px; font-size: 0.82rem; font-weight: 600;
            backdrop-filter: blur(6px);
        }

        /* ---- Gradient section titles --------------------------------- */
        .cs-section-title {
            font-size: 1.55rem; font-weight: 800; margin: 6px 0 4px 0;
            background: linear-gradient(90deg, #4F46E5, #06B6D4);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
            background-clip: text;
        }
        .cs-section-sub { color: #64748B; margin: 0 0 14px 0; font-size: 0.95rem; }

        /* ---- Glassmorphism metric cards ------------------------------ */
        .cs-card-row {
            display: flex; flex-wrap: wrap; gap: 16px; margin: 6px 0 18px 0;
        }
        .cs-card {
            flex: 1 1 160px;
            background: rgba(255,255,255,0.72);
            border: 1px solid rgba(255,255,255,0.7);
            border-radius: 18px;
            padding: 18px 20px;
            box-shadow: 0 10px 30px -12px rgba(30,41,59,0.25);
            backdrop-filter: blur(10px);
            transition: transform 0.25s ease, box-shadow 0.25s ease;
            animation: fadeInUp 0.6s ease both;
        }
        .cs-card:hover {
            transform: translateY(-6px);
            box-shadow: 0 20px 40px -14px rgba(79,70,229,0.40);
        }
        .cs-card .icon {
            font-size: 1.5rem; margin-bottom: 6px; display: inline-block;
        }
        .cs-card .label {
            color: #64748B; font-size: 0.82rem; font-weight: 600;
            text-transform: uppercase; letter-spacing: 0.04em;
        }
        .cs-card .value {
            font-size: 1.7rem; font-weight: 800; color: #1E293B; line-height: 1.2;
        }
        .cs-card .delta { font-size: 0.8rem; font-weight: 600; }

        /* ---- Generic glass panel ------------------------------------- */
        .cs-glass {
            background: rgba(255,255,255,0.66);
            border: 1px solid rgba(255,255,255,0.7);
            border-radius: 20px; padding: 22px 24px; margin: 8px 0 16px 0;
            box-shadow: 0 12px 34px -16px rgba(30,41,59,0.30);
            backdrop-filter: blur(10px);
            animation: fadeInUp 0.6s ease both;
        }

        /* ---- Disclaimer / highlight box ------------------------------ */
        .cs-disclaimer {
            border-left: 5px solid #F59E0B;
            background: linear-gradient(90deg, rgba(245,158,11,0.14), rgba(245,158,11,0.04));
            border-radius: 14px; padding: 16px 20px; margin: 12px 0;
            color: #7c4a03; font-size: 0.92rem; font-weight: 500;
        }
        .cs-disclaimer b { color: #92400e; }

        /* ---- Feature group cards ------------------------------------- */
        .cs-feature-card {
            border-radius: 18px; padding: 18px 20px; margin-bottom: 14px;
            color: #fff; box-shadow: 0 12px 30px -14px rgba(30,41,59,0.45);
            transition: transform 0.25s ease; animation: fadeInUp 0.6s ease both;
        }
        .cs-feature-card:hover { transform: translateY(-5px) scale(1.01); }
        .cs-feature-card h4 { margin: 0 0 8px 0; font-size: 1.1rem; font-weight: 700; }
        .cs-feature-card .chips span {
            display: inline-block; background: rgba(255,255,255,0.22);
            border-radius: 999px; padding: 3px 10px; margin: 3px 4px 0 0;
            font-size: 0.76rem; font-weight: 600;
        }

        /* ---- Big risk result card ------------------------------------ */
        .cs-risk-card {
            border-radius: 24px; padding: 30px; text-align: center; color: #fff;
            box-shadow: 0 22px 50px -18px rgba(30,41,59,0.5);
            animation: fadeInUp 0.6s ease both, pulseGlow 2.4s ease-out 1;
        }
        .cs-risk-card .risk-label { font-size: 2.2rem; font-weight: 800; margin: 6px 0; }
        .cs-risk-card .risk-conf { font-size: 1.05rem; opacity: 0.95; }

        /* ---- Pipeline step pills ------------------------------------- */
        .cs-pipeline { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
        .cs-pipe-step {
            background: rgba(255,255,255,0.8); border: 1px solid rgba(99,102,241,0.25);
            border-radius: 14px; padding: 12px 16px; font-weight: 600; color: #1E293B;
            box-shadow: 0 8px 22px -14px rgba(30,41,59,0.4);
            animation: fadeInUp 0.6s ease both;
        }
        .cs-pipe-arrow { color: #8B5CF6; font-size: 1.4rem; font-weight: 800; }

        /* ---- Buttons ------------------------------------------------- */
        .stButton > button, .stDownloadButton > button {
            border-radius: 12px; border: none; font-weight: 700;
            background: linear-gradient(90deg, #4F46E5, #7C3AED);
            color: #fff; padding: 0.55rem 1.2rem;
            box-shadow: 0 10px 24px -12px rgba(79,70,229,0.7);
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 16px 30px -12px rgba(79,70,229,0.85);
            color: #fff;
        }

        /* ---- Sidebar ------------------------------------------------- */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #1E1B4B 0%, #312E81 60%, #1E3A8A 100%);
        }
        section[data-testid="stSidebar"] * { color: #E0E7FF !important; }
        section[data-testid="stSidebar"] .stRadio label { color: #E0E7FF !important; }

        /* ---- Tabs / dataframes slight polish ------------------------- */
        .stTabs [data-baseweb="tab-list"] { gap: 6px; }
        .stTabs [data-baseweb="tab"] {
            border-radius: 10px 10px 0 0; font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ===========================================================================
# 2. HTML components
# ===========================================================================
def render_hero(title: str, subtitle: str, badges: Optional[Sequence[str]] = None) -> None:
    """Render the animated gradient hero banner."""
    badge_html = ""
    if badges:
        chips = "".join(f"<span class='cs-badge'>{b}</span>" for b in badges)
        badge_html = f"<div class='badge-row'>{chips}</div>"
    st.markdown(
        f"""
        <div class="cs-hero">
            <h1>{title}</h1>
            <p class="subtitle">{subtitle}</p>
            {badge_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_title(title: str, subtitle: str = "") -> None:
    """Render a gradient section header with an optional subtitle."""
    sub = f"<p class='cs-section-sub'>{subtitle}</p>" if subtitle else ""
    st.markdown(
        f"<div class='cs-section-title'>{title}</div>{sub}",
        unsafe_allow_html=True,
    )


def metric_cards(items: List[Dict]) -> None:
    """Render a responsive row of glassmorphism metric cards.

    Each item: {"label", "value", "icon" (emoji), "accent" (hex), optional "delta"}.
    """
    cards = []
    for it in items:
        accent = it.get("accent", COLORS["indigo"])
        delta = it.get("delta", "")
        delta_html = (
            f"<div class='delta' style='color:{accent}'>{delta}</div>" if delta else ""
        )
        cards.append(
            f"""
            <div class="cs-card">
                <div class="icon" style="color:{accent}">{it.get('icon','')}</div>
                <div class="label">{it.get('label','')}</div>
                <div class="value">{it.get('value','')}</div>
                {delta_html}
            </div>
            """
        )
    st.markdown(
        f"<div class='cs-card-row'>{''.join(cards)}</div>", unsafe_allow_html=True
    )


def disclaimer_box(text: str) -> None:
    """Render the styled academic/research disclaimer highlight box."""
    st.markdown(
        f"<div class='cs-disclaimer'>⚠️ <b>Disclaimer:</b> {text}</div>",
        unsafe_allow_html=True,
    )


def feature_group_card(title: str, icon: str, gradient: str, features: Sequence[str]) -> str:
    """Return HTML for a single colourful feature-group card."""
    chips = "".join(f"<span>{f}</span>" for f in features)
    return f"""
        <div class="cs-feature-card" style="background:{gradient}">
            <h4>{icon} {title}</h4>
            <div class="chips">{chips}</div>
        </div>
    """


def risk_result_card(label: str, confidence: float, color: str) -> None:
    """Render the large gradient risk result card."""
    grad = f"linear-gradient(135deg, {color}, {color}cc)"
    st.markdown(
        f"""
        <div class="cs-risk-card" style="background:{grad}">
            <div style="font-size:0.95rem; letter-spacing:0.08em; text-transform:uppercase; opacity:0.9;">Predicted Cognitive Risk</div>
            <div class="risk-label">{label}</div>
            <div class="risk-conf">Model confidence: <b>{confidence:.1%}</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def pipeline_diagram(steps: Sequence[str]) -> None:
    """Render the architecture pipeline as animated step pills."""
    parts = []
    for i, step in enumerate(steps):
        parts.append(f"<div class='cs-pipe-step'>{step}</div>")
        if i < len(steps) - 1:
            parts.append("<span class='cs-pipe-arrow'>→</span>")
    st.markdown(
        f"<div class='cs-pipeline'>{''.join(parts)}</div>", unsafe_allow_html=True
    )


def optional_lottie(url_or_path: str, height: int = 200) -> bool:
    """Render a Lottie animation if available, else no-op (returns False).

    Kept fully optional so the app never breaks on Streamlit Cloud. Only used
    when ``streamlit-lottie`` is installed AND a local JSON asset is supplied.
    """
    if not HAS_LOTTIE:
        return False
    try:  # pragma: no cover - optional path
        import json
        import os

        if os.path.exists(url_or_path):
            with open(url_or_path, "r", encoding="utf-8") as fh:
                st_lottie(json.load(fh), height=height)
            return True
    except Exception:
        return False
    return False


# ===========================================================================
# 3. Plotly visual helpers (deployment-safe, no heavy deps)
# ===========================================================================
def style_fig(fig: go.Figure, height: int = 420, title: str = "") -> go.Figure:
    """Apply a consistent, transparent, modern style to any Plotly figure."""
    fig.update_layout(
        height=height,
        title=title or None,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=COLORS["slate"], size=13),
        title_font=dict(size=18, color=COLORS["slate"]),
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(bgcolor="rgba(255,255,255,0.5)", bordercolor="rgba(0,0,0,0.05)"),
    )
    return fig


def feature_space_3d(
    df: pd.DataFrame,
    risk_labels: Dict[int, str],
    target_col: str,
    x: str = "memory_score",
    y: str = "speech_pause_rate",
    z: str = "walking_stability",
) -> go.Figure:
    """Interactive 3D scatter of the multimodal feature space coloured by risk.

    Uses three interpretable axes spanning three modalities so the clusters are
    meaningful. Pure Plotly -> works on Streamlit Cloud with no heavy deps.
    """
    plot_df = df.copy()
    plot_df["Risk"] = plot_df[target_col].map(risk_labels)
    fig = px.scatter_3d(
        plot_df,
        x=x,
        y=y,
        z=z,
        color="Risk",
        color_discrete_map={risk_labels[k]: RISK_COLORS[k] for k in risk_labels},
        opacity=0.78,
        hover_data={x: True, y: True, z: True, "Risk": True},
    )
    fig.update_traces(marker=dict(size=4, line=dict(width=0.5, color="white")))
    fig.update_layout(
        scene=dict(
            xaxis_title=x.replace("_", " ").title(),
            yaxis_title=y.replace("_", " ").title(),
            zaxis_title=z.replace("_", " ").title(),
            xaxis=dict(backgroundcolor="rgba(240,242,250,0.6)"),
            yaxis=dict(backgroundcolor="rgba(240,242,250,0.6)"),
            zaxis=dict(backgroundcolor="rgba(240,242,250,0.6)"),
        ),
        legend_title_text="Cognitive Risk",
    )
    return style_fig(fig, height=560, title="3D Multimodal Risk Cluster Space")


def pca_feature_space_3d(
    X: pd.DataFrame, y, risk_labels: Dict[int, str]
) -> Optional[go.Figure]:
    """3D scatter of the first 3 PCA components (scikit-learn only, safe)."""
    try:
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler

        numeric = X.select_dtypes(include=[np.number]).fillna(0)
        comps = PCA(n_components=3, random_state=42).fit_transform(
            StandardScaler().fit_transform(numeric)
        )
        plot_df = pd.DataFrame(comps, columns=["PC1", "PC2", "PC3"])
        plot_df["Risk"] = pd.Series(list(y)).map(risk_labels).values
        fig = px.scatter_3d(
            plot_df,
            x="PC1",
            y="PC2",
            z="PC3",
            color="Risk",
            color_discrete_map={risk_labels[k]: RISK_COLORS[k] for k in risk_labels},
            opacity=0.78,
        )
        fig.update_traces(marker=dict(size=4, line=dict(width=0.5, color="white")))
        return style_fig(fig, height=560, title="3D PCA Projection of All Features")
    except Exception:
        return None


def radar_profile(
    labels: Sequence[str],
    patient_values: Sequence[float],
    population_values: Sequence[float],
) -> go.Figure:
    """Spider/radar chart comparing a single profile against the population."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=list(population_values) + [population_values[0]],
            theta=list(labels) + [labels[0]],
            fill="toself",
            name="Population average",
            line=dict(color=COLORS["muted"]),
            fillcolor="rgba(100,116,139,0.18)",
        )
    )
    fig.add_trace(
        go.Scatterpolar(
            r=list(patient_values) + [patient_values[0]],
            theta=list(labels) + [labels[0]],
            fill="toself",
            name="This profile",
            line=dict(color=COLORS["indigo"], width=3),
            fillcolor="rgba(99,102,241,0.28)",
        )
    )
    fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 1])))
    return style_fig(fig, height=420, title="Modality Health Profile (higher = healthier)")


def confidence_gauge(confidence: float, color: str) -> go.Figure:
    """A Plotly gauge indicator for prediction confidence."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=confidence * 100,
            number={"suffix": "%", "font": {"size": 34}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": color},
                "bgcolor": "rgba(0,0,0,0)",
                "steps": [
                    {"range": [0, 50], "color": "rgba(239,68,68,0.18)"},
                    {"range": [50, 75], "color": "rgba(245,158,11,0.18)"},
                    {"range": [75, 100], "color": "rgba(16,185,129,0.18)"},
                ],
            },
            title={"text": "Confidence"},
        )
    )
    return style_fig(fig, height=300)


def animated_metric_race(comparison: pd.DataFrame) -> Optional[go.Figure]:
    """Animated bar 'race' cycling through metrics for each model.

    Pure Plotly animation (play/pause controls) - lightweight and Cloud-safe.
    """
    metric_cols = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1"]
    present = [c for c in metric_cols if c in comparison.columns]
    if comparison.empty or not present:
        return None
    long = comparison.melt(
        id_vars="Model", value_vars=present, var_name="Metric", value_name="Score"
    ).dropna(subset=["Score"])
    fig = px.bar(
        long,
        x="Score",
        y="Model",
        color="Model",
        animation_frame="Metric",
        orientation="h",
        range_x=[0, 1],
        color_discrete_sequence=CHART_SEQUENCE,
        text=long["Score"].round(3),
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False, yaxis={"categoryorder": "total ascending"})
    return style_fig(fig, height=440, title="Animated Model Performance (press ▶)")
