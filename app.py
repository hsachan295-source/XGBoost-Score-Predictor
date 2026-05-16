"""
app.py
------
Main Streamlit entry-point for the XGBoost Student Score Predictor.
Run with:  streamlit run app.py
"""

import streamlit as st
from predictor import predict_score, get_model_params, load_encoders
from utils import get_feature_importance_df, build_importance_chart, score_grade

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="XGBoost Score Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Global CSS – dark premium theme
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
/* ── Import Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ── Hide Streamlit top white header / toolbar ── */
[data-testid="stHeader"],
[data-testid="stToolbar"],
header[data-testid="stHeader"],
.stDeployButton,
#MainMenu,
footer {
    display: none !important;
    visibility: hidden !important;
    height: 0 !important;
}

/* Remove the top padding Streamlit adds for its header */
.block-container {
    padding-top: 1.5rem !important;
}

/* ── Background ── */
.stApp {
    background: linear-gradient(135deg, #0d1117 0%, #161b22 60%, #0d1117 100%);
    color: #c9d1d9;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #161b22 0%, #0d1117 100%);
    border-right: 1px solid rgba(99,210,255,0.12);
}
[data-testid="stSidebar"] .stSlider label,
[data-testid="stSidebar"] .stSelectbox label {
    color: #8b949e;
    font-size: 0.78rem;
    font-weight: 500;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}

/* ── Slider: min/max range numbers (the ends of the bar) ── */
[data-testid="stTickBarMin"],
[data-testid="stTickBarMax"] {
    color: #c9d1d9 !important;
    font-size: 0.8rem !important;
    font-weight: 600 !important;
    opacity: 1 !important;
    visibility: visible !important;
}

/* ── Slider: current value shown above thumb ── */
[data-testid="stSlider"] p,
[data-testid="stSlider"] span,
[data-testid="stSlider"] div[data-testid="stMarkdownContainer"] p {
    color: #63d2ff !important;
    font-size: 0.95rem !important;
    font-weight: 700 !important;
    opacity: 1 !important;
}

/* ── Slider thumb dot ── */
[data-testid="stSlider"] [role="slider"] {
    background-color: #63d2ff !important;
    border: 2px solid #63d2ff !important;
    box-shadow: 0 0 10px rgba(99,210,255,0.7) !important;
}

/* ── Slider filled track ── */
[data-testid="stSlider"] [data-baseweb="slider"] [data-testid="stSliderTrack"] > div:first-child {
    background: rgba(99,210,255,0.25) !important;
}

/* ── General: all small text inside sidebar visible ── */
[data-testid="stSidebar"] small,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] div[class*="tick"] {
    color: #c9d1d9 !important;
    opacity: 1 !important;
}

/* ── Metric cards ── */
.metric-card {
    background: linear-gradient(145deg, rgba(22,27,34,0.95), rgba(13,17,23,0.95));
    border: 1px solid rgba(99,210,255,0.18);
    border-radius: 14px;
    padding: 1.3rem 1.5rem;
    text-align: center;
    transition: border-color 0.3s ease, box-shadow 0.3s ease;
}
.metric-card:hover {
    border-color: rgba(99,210,255,0.45);
    box-shadow: 0 0 18px rgba(99,210,255,0.12);
}
.metric-card .label {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #8b949e;
    margin-bottom: 0.35rem;
}
.metric-card .value {
    font-size: 1.55rem;
    font-weight: 700;
    color: #63d2ff;
}

/* ── Section headers ── */
.section-header {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #8b949e;
    border-bottom: 1px solid rgba(99,210,255,0.1);
    padding-bottom: 0.4rem;
    margin-bottom: 1rem;
}

/* ── Score result panel ── */
.score-panel {
    background: linear-gradient(135deg, rgba(99,210,255,0.08) 0%, rgba(13,17,23,0.95) 100%);
    border: 1px solid rgba(99,210,255,0.25);
    border-radius: 18px;
    padding: 2rem 2.5rem;
    text-align: center;
}
.score-value {
    font-size: 4.5rem;
    font-weight: 800;
    line-height: 1;
    letter-spacing: -2px;
}
.score-label {
    font-size: 0.85rem;
    color: #8b949e;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-top: 0.4rem;
}
.grade-badge {
    display: inline-block;
    font-size: 1.6rem;
    font-weight: 700;
    padding: 0.25rem 1.1rem;
    border-radius: 8px;
    margin-top: 0.8rem;
    letter-spacing: 2px;
}

/* ── Predict button ── */
div[data-testid="stSidebar"] .stButton > button {
    background: linear-gradient(135deg, #1d6fa4, #63d2ff);
    color: #0d1117;
    font-weight: 700;
    font-size: 0.92rem;
    letter-spacing: 0.06em;
    border: none;
    border-radius: 10px;
    padding: 0.65rem 0;
    width: 100%;
    cursor: pointer;
    transition: opacity 0.2s ease, transform 0.15s ease;
}
div[data-testid="stSidebar"] .stButton > button:hover {
    opacity: 0.88;
    transform: translateY(-1px);
}

/* ── Plotly chart background fix ── */
.js-plotly-plot .plotly .bg {
    fill: transparent !important;
}

/* ── Info table ── */
.info-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.88rem;
}
.info-table td {
    padding: 0.5rem 0.6rem;
    border-bottom: 1px solid rgba(255,255,255,0.05);
}
.info-table td:first-child {
    color: #8b949e;
    font-weight: 500;
    width: 50%;
}
.info-table td:last-child {
    color: #63d2ff;
    font-weight: 600;
}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Sidebar – user inputs
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## XGBoost Score Predictor")
    st.markdown(
        "<span style='color:#8b949e;font-size:0.8rem;'>Configure student profile below</span>",
        unsafe_allow_html=True,
    )
    st.divider()

    st.markdown('<div class="section-header">Numeric Features</div>', unsafe_allow_html=True)

    study_hours = st.slider("Study Hours / Day", 0.0, 12.0, 6.0, 0.5)
    class_attendance = st.slider("Class Attendance (%)", 0, 100, 80)
    sleep_hours = st.slider("Sleep Hours / Night", 4.0, 10.0, 7.0, 0.5)

    st.divider()
    st.markdown('<div class="section-header">Categorical Features</div>', unsafe_allow_html=True)

    encoders = load_encoders()

    sleep_quality = st.selectbox(
        "Sleep Quality",
        options=list(encoders["sleep_quality"].classes_),
        index=1,
    )
    study_method = st.selectbox(
        "Study Method",
        options=list(encoders["study_method"].classes_),
        index=4,
    )
    facility_rating = st.selectbox(
        "Facility Rating",
        options=list(encoders["facility_rating"].classes_),
        index=1,
    )
    exam_difficulty = st.selectbox(
        "Exam Difficulty",
        options=list(encoders["exam_difficulty"].classes_),
        index=2,
    )

    st.divider()
    predict_clicked = st.button("Run Prediction", use_container_width=True)


# ---------------------------------------------------------------------------
# Main dashboard
# ---------------------------------------------------------------------------

# Page title
st.markdown(
    """
    <h1 style="font-size:2.1rem;font-weight:800;color:#e6edf3;margin-bottom:0.15rem;">
        Student Score Predictor
    </h1>
    <p style="color:#8b949e;font-size:0.9rem;margin-top:0;">
        XGBoost Regression &nbsp;|&nbsp; 7-Feature Academic Performance Model
    </p>
    """,
    unsafe_allow_html=True,
)

st.divider()

# ── Top row: model info cards ──────────────────────────────────────────────
params = get_model_params()
c1, c2, c3, c4, c5 = st.columns(5)

card_data = [
    ("Algorithm", "XGBoost"),
    ("Estimators", str(params["n_estimators"])),
    ("Max Depth", str(params["max_depth"])),
    ("Learning Rate", str(params["learning_rate"])),
    ("Objective", "Reg:SquaredError"),
]

for col, (label, value) in zip([c1, c2, c3, c4, c5], card_data):
    with col:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="label">{label}</div>
                <div class="value">{value}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown("<br>", unsafe_allow_html=True)

# ── Middle row: prediction result + feature importance ─────────────────────
left_col, right_col = st.columns([1, 1.8], gap="large")

with left_col:
    st.markdown('<div class="section-header">Prediction Result</div>', unsafe_allow_html=True)

    if predict_clicked:
        inputs = {
            "study_hours": study_hours,
            "class_attendance": class_attendance,
            "sleep_hours": sleep_hours,
            "sleep_quality": sleep_quality,
            "study_method": study_method,
            "facility_rating": facility_rating,
            "exam_difficulty": exam_difficulty,
        }

        with st.spinner("Running inference..."):
            score = predict_score(inputs)

        grade, grade_colour = score_grade(score)

        st.markdown(
            f"""
            <div class="score-panel">
                <div class="score-value" style="color:{grade_colour};">{score:.1f}</div>
                <div class="score-label">Predicted Exam Score / 100</div>
                <div class="grade-badge" style="background:{grade_colour}22;color:{grade_colour};border:1px solid {grade_colour}55;">
                    Grade: {grade}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-header">Input Summary</div>', unsafe_allow_html=True)

        rows_html = "".join(
            [
                f"<tr><td>{k.replace('_', ' ').title()}</td><td>{v}</td></tr>"
                for k, v in inputs.items()
            ]
        )
        st.markdown(
            f'<table class="info-table"><tbody>{rows_html}</tbody></table>',
            unsafe_allow_html=True,
        )

    else:
        st.markdown(
            """
            <div class="score-panel" style="padding:3rem 2rem;">
                <div style="font-size:3rem;color:rgba(99,210,255,0.3);">—</div>
                <div class="score-label" style="margin-top:1rem;">
                    Configure inputs in the sidebar<br>and click <strong style="color:#63d2ff;">Run Prediction</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with right_col:
    st.markdown('<div class="section-header">Feature Importance</div>', unsafe_allow_html=True)
    fi_df = get_feature_importance_df()
    fig = build_importance_chart(fi_df)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">Importance Breakdown</div>', unsafe_allow_html=True)

    imp_cols = st.columns(len(fi_df))
    for col, (_, row) in zip(imp_cols, fi_df.iterrows()):
        with col:
            opacity = 0.35 + 0.65 * (row["importance"] / fi_df["importance"].max())
            st.markdown(
                f"""
                <div class="metric-card" style="padding:0.8rem 0.4rem;border-color:rgba(99,210,255,{opacity:.2f});">
                    <div class="label" style="font-size:0.6rem;">{row['feature'].replace('_', ' ')}</div>
                    <div class="value" style="font-size:1rem;">{row['importance_pct']:.1f}%</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

# ── Footer ─────────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    "<p style='text-align:center;color:#484f58;font-size:0.75rem;'>"
    "XGBoost Score Predictor &nbsp;|&nbsp; Built with Streamlit &nbsp;|&nbsp; For Educational Use Only"
    "</p>",
    unsafe_allow_html=True,
)
