"""
utils.py
--------
Utility helpers for feature importance data and Plotly chart construction.
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from predictor import load_model, FEATURE_ORDER


# ---------------------------------------------------------------------------
# Feature importance
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_feature_importance_df() -> pd.DataFrame:
    """
    Return a DataFrame with feature names and their normalised importances,
    sorted descending.
    """
    model = load_model()
    importances = model.feature_importances_
    df = pd.DataFrame({"feature": FEATURE_ORDER, "importance": importances})
    df = df.sort_values("importance", ascending=False).reset_index(drop=True)
    df["importance_pct"] = (df["importance"] * 100).round(2)
    return df


def build_importance_chart(df: pd.DataFrame) -> go.Figure:
    """
    Build a stylised horizontal bar chart of feature importances.

    Parameters
    ----------
    df : pd.DataFrame
        Output of get_feature_importance_df().

    Returns
    -------
    plotly.graph_objects.Figure
    """
    # Colour gradient – most important = brightest
    max_val = df["importance"].max()
    colours = [
        f"rgba(99, 210, 255, {0.35 + 0.65 * (v / max_val):.2f})"
        for v in df["importance"]
    ]

    fig = go.Figure(
        go.Bar(
            x=df["importance_pct"],
            y=df["feature"],
            orientation="h",
            marker=dict(
                color=colours,
                line=dict(color="rgba(99,210,255,0.4)", width=1),
            ),
            text=[f"{p:.1f}%" for p in df["importance_pct"]],
            textposition="outside",
            textfont=dict(color="#e0e0e0", size=13),
            hovertemplate="<b>%{y}</b><br>Importance: %{x:.2f}%<extra></extra>",
        )
    )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#c9d1d9"),
        xaxis=dict(
            title="Importance (%)",
            gridcolor="rgba(255,255,255,0.06)",
            tickfont=dict(size=12),
            showline=False,
            range=[0, df["importance_pct"].max() * 1.2],
        ),
        yaxis=dict(
            tickfont=dict(size=13),
            showgrid=False,
            autorange="reversed",
        ),
        margin=dict(l=10, r=40, t=20, b=30),
        height=320,
    )

    return fig


def score_grade(score: float) -> tuple[str, str]:
    """
    Map a predicted score to a letter grade and a CSS colour hex.

    Returns
    -------
    (grade_label, hex_colour)
    """
    if score >= 90:
        return "A+", "#4ade80"
    elif score >= 80:
        return "A", "#86efac"
    elif score >= 70:
        return "B", "#63d2ff"
    elif score >= 60:
        return "C", "#f9a825"
    elif score >= 50:
        return "D", "#fb923c"
    else:
        return "F", "#f87171"
