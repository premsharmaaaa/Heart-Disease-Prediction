import html as html_lib
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import i18n

i18n.install()
from sklearn.metrics import (
    confusion_matrix,
    matthews_corrcoef,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

# SHAP is optional; prediction remains available if it is not installed.
try:
    import shap
except Exception:
    shap = None

# Gemini is optional. The app can still run without it.
try:
    from google import genai
except ImportError:
    genai = None

# PDF patient report (needs: pip install reportlab matplotlib).
try:
    from report_pdf import build_patient_report
    REPORT_IMPORT_ERROR = None
except Exception as _report_exc:
    build_patient_report = None
    REPORT_IMPORT_ERROR = str(_report_exc)


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="HeartAI | Cardiac Risk Assessment Portal",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# SETTINGS
# =========================================================

MODEL_PATH = Path("models/best_model.pkl")
SCALER_PATH = Path("models/scaler.pkl")
DATASET_PATH = Path("dataset/heart.csv")
COMPARISON_PATH = Path("models/model_comparison.json")
ALL_MODELS_DIR = Path("models/all_models")

# Must match the features (and ORDER) used during model training.
FEATURES = [
    "age",
    "blood_pressure",
    "cholesterol",
    "bmi",
    "glucose_level"
]

FEATURE_LABELS = ["Age", "Blood pressure", "Cholesterol", "BMI", "Glucose"]
FEATURE_UNITS = ["years", "mmHg", "mg/dL", "kg/m²", "mg/dL"]

# Settings of the original training script (train_model.py).
TARGET_COLUMN = "heart_disease"
TRAINING_TEXT_COLUMNS = [
    "full_name", "country", "state", "gender", "first_name",
    "last_name", "hospital", "treatment", "treatment_date"
]
TEST_SIZE = 0.2
RANDOM_STATE = 42

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"

PAGES = [
    "Dashboard",
    "Prediction",
    "Analytics",
    "How It Was Tested",
    "AI Assistant",
    "Project Team"
]

# Chart colours (government-portal palette).
NAVY = "#12315F"
TEAL = "#138808"      # India-green: class 0 / best model
RED = "#B91C1C"
BLUE = "#1F4E9A"
SAFFRON = "#E8730C"
INK = "#0F172A"
MUTED = "#475569"
GRID = "#E2E8F0"


def get_secret(name):
    """Read a value from Streamlit secrets, then from environment variables."""
    try:
        value = st.secrets.get(name, "")
    except Exception:
        value = ""
    return str(value).strip() or os.environ.get(name, "").strip()


# =========================================================
# GOVERNMENT-PORTAL STYLE THEME
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans:wght@400;500;600;700;800&family=Merriweather:wght@700;900&display=swap');

:root {
    color-scheme: light;
    --primary: #1F4E9A;
    --primary-dark: #12315F;
    --navy: #12315F;
    --saffron: #E8730C;
    --green: #138808;
    --bg: #F2F5F9;
    --surface: #FFFFFF;
    --text: #0F172A;
    --muted: #475569;
    --border: #C9D3E0;
    --soft: #EEF2F7;
}

html, body, [class*="css"] {
    font-family: 'Noto Sans', Arial, sans-serif;
}

html, body, .stApp, .main,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stMainBlockContainer"] {
    background: var(--bg) !important;
    color: var(--text) !important;
}

header[data-testid="stHeader"] {
    background: #FFFFFF !important;
    border-bottom: 3px solid var(--primary-dark);
}

header[data-testid="stHeader"] *,
[data-testid="stToolbar"] * {
    color: #334155 !important;
    fill: #334155 !important;
}

.block-container {
    max-width: 1400px;
    padding: 1.2rem 2.2rem 3rem;
}

h1, h2, h3, h4, h5 {
    color: var(--text) !important;
}

[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] *,
.stCaption {
    color: var(--muted) !important;
    font-size: 13px !important;
    line-height: 1.6 !important;
}

/* ---------- Official top bars ---------- */
.tricolor {
    height: 6px;
    background: linear-gradient(90deg,
        var(--saffron) 0 33.33%, #FFFFFF 33.33% 66.66%, var(--green) 66.66% 100%);
    border: 1px solid var(--border);
    border-bottom: 0;
}

.gov-top {
    background: var(--primary-dark);
    color: #DCE6F5 !important;
    font-size: 12px;
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
    padding: 6px 18px;
    letter-spacing: 0.3px;
}

.gov-top span { color: #DCE6F5 !important; }

.gov-banner {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-top: 0;
    padding: 16px 22px;
    display: flex;
    align-items: center;
    gap: 18px;
    margin-bottom: 0;
}

.gov-emblem {
    width: 58px;
    height: 58px;
    border: 2px solid var(--primary-dark);
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    background: #F7FAFF;
    flex: 0 0 auto;
}

.gov-title {
    font-family: 'Merriweather', Georgia, serif;
    font-size: 24px;
    font-weight: 900;
    color: var(--primary-dark) !important;
    line-height: 1.2;
}

.gov-sub {
    font-size: 13px;
    color: var(--muted) !important;
    margin-top: 3px;
}

.gov-nav {
    background: var(--primary);
    display: flex;
    flex-wrap: wrap;
    gap: 0;
    border: 1px solid var(--primary-dark);
    margin-bottom: 18px;
}

.gov-nav span {
    color: #FFFFFF !important;
    font-size: 13px;
    font-weight: 600;
    padding: 9px 18px;
    border-right: 1px solid rgba(255,255,255,0.22);
}

.gov-nav span.active {
    background: var(--saffron);
    color: #FFFFFF !important;
}

.gov-ticker {
    background: #FFF7E8;
    border: 1px solid #F0D58A;
    border-left: 5px solid var(--saffron);
    color: #5E3B05 !important;
    font-size: 13px;
    padding: 8px 14px;
    margin-bottom: 18px;
}

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
    background: var(--primary-dark);
    border-right: 4px solid var(--saffron);
}

[data-testid="stSidebar"] * {
    color: #E6EDF7;
}

[data-testid="stSidebar"] .stRadio label {
    padding: 9px 12px;
    border-radius: 2px;
    font-size: 14px;
    font-weight: 500;
}

[data-testid="stSidebar"] .stRadio label:hover {
    background: rgba(255, 255, 255, 0.10);
}

.brand {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 6px 4px 18px;
    border-bottom: 1px solid #2F4D7E;
    margin-bottom: 18px;
}

.brand-mark {
    width: 42px;
    height: 42px;
    border-radius: 50%;
    border: 2px solid #FFFFFF;
    background: #FFFFFF;
    display: flex;
    align-items: center;
    justify-content: center;
}

.brand-name {
    font-family: 'Merriweather', Georgia, serif;
    font-size: 20px;
    font-weight: 900;
    color: #FFFFFF !important;
    line-height: 1.1;
}

.brand-sub {
    font-size: 10.5px;
    letter-spacing: 1.2px;
    text-transform: uppercase;
    color: #B7C8E2 !important;
    margin-top: 3px;
}

.side-heading {
    color: #FFC889 !important;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.3px;
    text-transform: uppercase;
    margin: 22px 0 8px;
}

.status-box {
    background: #0D2650;
    border: 1px solid #2F4D7E;
    border-radius: 2px;
    padding: 6px 14px;
}

.status-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 8px 0;
    font-size: 13px;
    border-bottom: 1px solid #1E3A66;
}

.status-row:last-child { border-bottom: 0; }

.s-ok { color: #86EFAC !important; font-weight: 700; }
.s-warn { color: #FCD34D !important; font-weight: 700; }
.s-off { color: #CBD5E1 !important; font-weight: 600; }

.side-footer {
    color: #B7C8E2 !important;
    font-size: 11px;
    line-height: 1.6;
    margin-top: 22px;
}

/* ---------- Page header / sections ---------- */
.page-header {
    background: var(--surface);
    border: 1px solid var(--border);
    border-top: 4px solid var(--primary);
    border-radius: 2px;
    padding: 20px 24px;
    margin-bottom: 20px;
}

.page-header h1 {
    font-family: 'Merriweather', Georgia, serif;
    font-size: 24px;
    font-weight: 900;
    margin: 0 0 6px;
    color: var(--primary-dark) !important;
}

.page-header p {
    margin: 0;
    font-size: 14px;
    line-height: 1.65;
    color: var(--muted) !important;
    max-width: 900px;
}

.section-head {
    margin: 28px 0 12px;
    border-bottom: 2px solid var(--primary);
    padding-bottom: 6px;
}

.section-head h3 {
    font-family: 'Merriweather', Georgia, serif;
    font-size: 17px;
    font-weight: 700;
    margin: 0;
    color: var(--primary-dark) !important;
}

.section-head p {
    margin: 4px 0 0;
    font-size: 13px;
    color: var(--muted) !important;
    line-height: 1.6;
}

/* ---------- Dashboard banner ---------- */
.hero {
    background: var(--primary-dark);
    border-bottom: 5px solid var(--saffron);
    border-radius: 2px;
    padding: 28px 32px;
    margin-bottom: 22px;
}

.hero .eyebrow {
    display: inline-block;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.3px;
    text-transform: uppercase;
    color: #FFC889 !important;
}

.hero h1 {
    font-family: 'Merriweather', Georgia, serif;
    color: #FFFFFF !important;
    font-size: 28px;
    line-height: 1.25;
    font-weight: 900;
    margin: 10px 0 10px;
}

.hero p {
    color: #DCE6F5 !important;
    font-size: 14px;
    line-height: 1.7;
    max-width: 780px;
    margin: 0;
}

/* ---------- KPI cards ---------- */
.kpi {
    background: var(--surface);
    border: 1px solid var(--border);
    border-top: 3px solid var(--primary);
    border-radius: 2px;
    padding: 14px 18px;
    min-height: 112px;
}

.kpi-label {
    color: var(--muted) !important;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.8px;
    text-transform: uppercase;
}

.kpi-value {
    color: var(--primary-dark) !important;
    font-size: 27px;
    font-weight: 800;
    line-height: 1.2;
    margin-top: 8px;
    word-break: break-word;
}

.kpi-value.text { font-size: 17px; line-height: 1.35; margin-top: 10px; }
.kpi-value.na { color: #64748B !important; font-size: 17px; font-weight: 600; margin-top: 10px; }

.kpi-note {
    color: var(--muted) !important;
    font-size: 12px;
    line-height: 1.5;
    margin-top: 6px;
}

/* ---------- Callouts ---------- */
.callout {
    border-radius: 2px;
    padding: 13px 18px;
    margin: 6px 0 16px;
    font-size: 14px;
    line-height: 1.65;
    border: 1px solid;
    border-left-width: 5px;
}

.callout strong { color: inherit !important; }

.callout.info    { background: #EAF2FF; border-color: #A9C6F5; color: #14305F !important; }
.callout.success { background: #E8F7EF; border-color: #A7DBBF; color: #0F4A2C !important; }
.callout.warning { background: #FFF6DC; border-color: #F0D58A; color: #5E3B05 !important; }
.callout.error   { background: #FDEBEB; border-color: #F0B4B4; color: #6B1515 !important; }

/* ---------- Prediction result ---------- */
.result-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 8px solid var(--accent, #138808);
    border-radius: 2px;
    padding: 22px 28px;
    margin: 8px 0 18px;
}

.result-eyebrow {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.1px;
    text-transform: uppercase;
    color: var(--muted) !important;
}

.result-title {
    font-family: 'Merriweather', Georgia, serif;
    font-size: 28px;
    font-weight: 900;
    color: var(--text) !important;
    margin: 8px 0 6px;
    line-height: 1.2;
}

.result-sub {
    font-size: 14px;
    line-height: 1.65;
    color: #334155 !important;
    max-width: 880px;
}

.badge-row { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px; }

.badge {
    display: inline-block;
    background: var(--soft);
    border: 1px solid var(--border);
    color: #1E293B !important;
    border-radius: 2px;
    padding: 5px 10px;
    font-size: 12px;
    font-weight: 600;
}

/* ---------- Status chips ---------- */
.chip {
    display: inline-block;
    border-radius: 2px;
    padding: 3px 10px;
    font-size: 12px;
    font-weight: 700;
    white-space: nowrap;
}

.chip.ok   { background: #DCFCE7; color: #14532D !important; }
.chip.warn { background: #FEF3C7; color: #78350F !important; }
.chip.bad  { background: #FEE2E2; color: #7F1D1D !important; }
.chip.off  { background: #E2E8F0; color: #1E293B !important; }

/* ---------- Tables ---------- */
.table-wrap {
    overflow-x: auto;
    border: 1px solid var(--border);
    border-radius: 2px;
    background: var(--surface);
    margin-bottom: 16px;
}

.data-table { width: 100%; border-collapse: collapse; font-size: 13.5px; }

.data-table th {
    background: var(--primary);
    color: #FFFFFF !important;
    text-align: left;
    font-size: 11.5px;
    font-weight: 700;
    letter-spacing: 0.6px;
    text-transform: uppercase;
    padding: 11px 14px;
    border-bottom: 1px solid var(--primary-dark);
    white-space: nowrap;
}

.data-table td {
    color: var(--text) !important;
    padding: 10px 14px;
    border-bottom: 1px solid #E3E9F1;
}

.data-table tr:nth-child(even) td { background: #F7F9FC; }
.data-table tr:last-child td { border-bottom: 0; }
.data-table td.num, .data-table th.num { text-align: right; font-variant-numeric: tabular-nums; }

/* ---------- Charts ---------- */
[data-testid="stPlotlyChart"] {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 2px;
    padding: 6px;
}

/* ---------- Form + inputs ---------- */
[data-testid="stForm"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-top: 4px solid var(--saffron);
    border-radius: 2px;
    padding: 20px 24px;
}

[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label,
.stSlider label, .stSelectbox label {
    color: #1E293B !important;
    font-weight: 600 !important;
    font-size: 14px !important;
    opacity: 1 !important;
}

[data-testid="stSlider"] * { color: #1E293B !important; }

[data-testid="stSlider"] [data-testid="stThumbValue"],
[data-testid="stSlider"] [data-testid="stSliderThumbValue"] {
    color: var(--primary) !important;
    font-weight: 800 !important;
}

.stSelectbox [data-baseweb="select"] > div,
.stTextInput input,
.stNumberInput input {
    background: #FFFFFF !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    border-radius: 2px !important;
}

.stSelectbox [data-baseweb="select"] * { color: var(--text) !important; }

div[data-baseweb="popover"] ul,
div[data-baseweb="popover"] li,
div[data-baseweb="popover"] [role="option"] {
    background: #FFFFFF !important;
    color: var(--text) !important;
}

/* ---------- Buttons ---------- */
.stButton > button,
.stFormSubmitButton > button {
    width: 100%;
    background: var(--primary) !important;
    color: #FFFFFF !important;
    border: 0 !important;
    border-bottom: 3px solid var(--primary-dark) !important;
    border-radius: 2px !important;
    font-weight: 700 !important;
    min-height: 44px;
    white-space: nowrap;
}

.stButton > button *,
.stFormSubmitButton > button * { color: #FFFFFF !important; }

.stButton > button:hover,
.stFormSubmitButton > button:hover { background: var(--primary-dark) !important; }

.stDownloadButton > button {
    background: #FFFFFF !important;
    color: var(--primary) !important;
    border: 1px solid var(--primary) !important;
    border-radius: 2px !important;
    font-weight: 700 !important;
}

.stDownloadButton > button * { color: var(--primary) !important; }

/* ---------- Tabs / expanders / spinner ---------- */
button[data-baseweb="tab"],
button[data-baseweb="tab"] p {
    color: var(--muted) !important;
    font-weight: 600 !important;
    font-size: 14px !important;
}

button[data-baseweb="tab"][aria-selected="true"],
button[data-baseweb="tab"][aria-selected="true"] p { color: var(--primary-dark) !important; }

[data-baseweb="tab-highlight"] { background: var(--saffron) !important; height: 3px !important; }
[data-baseweb="tab-border"] { background: var(--border) !important; }

[data-testid="stExpander"] {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 2px;
}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary * { color: var(--text) !important; font-weight: 600; }

[data-testid="stSpinner"] * { color: #334155 !important; }

/* ---------- Disclaimer ---------- */
.disclaimer {
    background: #FFF8E1;
    border: 1px solid #EBCF86;
    border-left: 5px solid var(--saffron);
    border-radius: 2px;
    padding: 14px 18px;
    color: #4A3606 !important;
    font-size: 13.5px;
    line-height: 1.7;
    margin: 22px 0 6px;
}

.disclaimer strong { color: #3A2A04 !important; }

/* ---------- Chat ---------- */
[data-testid="stChatMessage"] {
    background: #FFFFFF !important;
    border: 1px solid var(--border) !important;
    border-radius: 2px !important;
    padding: 12px 16px;
}

[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li {
    color: var(--text) !important;
    font-size: 15px !important;
    line-height: 1.7 !important;
}

[data-testid="stBottom"],
[data-testid="stBottomBlockContainer"] { background: var(--bg) !important; }

div[data-testid="stChatInput"] {
    background: #FFFFFF !important;
    border: 1px solid var(--border) !important;
    border-radius: 2px !important;
}

div[data-testid="stChatInput"] > div { background: #FFFFFF !important; }

div[data-testid="stChatInput"] textarea {
    color: var(--text) !important;
    background: #FFFFFF !important;
    font-size: 16px !important;
}

div[data-testid="stChatInput"] textarea::placeholder { color: #64748B !important; }

.codeblock {
    background: #0F172A;
    color: #E2E8F0 !important;
    font-family: Consolas, 'Courier New', monospace;
    border-radius: 2px;
    padding: 12px 16px;
    font-size: 13.5px;
    margin: 6px 0 14px;
}

/* ---------- Team ---------- */
.team-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-top: 4px solid var(--primary);
    border-radius: 2px;
    padding: 24px;
    text-align: center;
}

.avatar {
    width: 64px;
    height: 64px;
    border-radius: 50%;
    background: var(--primary-dark);
    border: 3px solid var(--saffron);
    color: #FFFFFF !important;
    font-size: 22px;
    font-weight: 800;
    display: flex;
    align-items: center;
    justify-content: center;
    margin: 0 auto 14px;
}

.team-name { font-size: 17px; font-weight: 800; color: var(--text) !important; }
.team-roll { font-size: 13px; font-weight: 700; color: var(--primary) !important; margin-top: 4px; }
.team-role { font-size: 13px; color: var(--muted) !important; margin-top: 6px; }

/* ---------- Footer ---------- */
.footer {
    background: var(--primary-dark);
    border-top: 5px solid var(--saffron);
    border-radius: 2px;
    padding: 20px;
    text-align: center;
    margin-top: 32px;
    font-size: 12.5px;
    line-height: 1.7;
    color: #C5D3E6 !important;
}

.footer strong { color: #FFC889 !important; }
.footer .foot-title {
    font-family: 'Merriweather', Georgia, serif;
    font-weight: 900;
    letter-spacing: 1.2px;
    color: #FFFFFF !important;
    margin-bottom: 6px;
}

[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
[data-testid="stSidebar"] [data-testid="stRadio"] [data-testid="stWidgetLabel"] * {
    color: #E6EDF7 !important;
}

.stTextInput input::placeholder { color: #64748B !important; opacity: 1; }

@media (max-width: 900px) {
    .block-container { padding: 1rem 1rem 2rem; }
    .hero { padding: 22px 20px; }
    .result-title { font-size: 22px; }
    .gov-title { font-size: 19px; }
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# SMALL UI HELPERS
# =========================================================

class Html(str):
    """Marks a table cell as already-safe HTML."""


def esc(value):
    return html_lib.escape(str(value))


def render(markup):
    """Render HTML. Leading spaces are stripped so Markdown never turns
    indented HTML into a code block."""
    cleaned = "\n".join(
        line.strip() for line in markup.strip().splitlines() if line.strip()
    )
    st.markdown(cleaned, unsafe_allow_html=True)


def portal_header(active_page):
    """Official-style top bar, title banner and navigation strip."""
    nav = "".join(
        f'<span class="{"active" if p == active_page else ""}">{esc(p)}</span>'
        for p in PAGES
    )
    render(f"""
    <div class="tricolor"></div>
    <div class="gov-top">
        <span>Academic Project Portal &nbsp;|&nbsp; Department of Computer Science</span>
        <span>CSJM University, Kanpur</span>
    </div>
    <div class="gov-banner">
        <div class="gov-emblem">
            <svg width="30" height="30" viewBox="0 0 24 24" fill="#B91C1C">
                <path d="M12 21.35l-1.45-1.32C5.4 15.36 2 12.28 2 8.5 2 5.42 4.42 3 7.5 3c1.74 0 3.41.81 4.5 2.09C13.09 3.81 14.76 3 16.5 3 19.58 3 22 5.42 22 8.5c0 3.78-3.4 6.86-8.55 11.54L12 21.35z"/>
            </svg>
        </div>
        <div>
            <div class="gov-title">HeartAI Cardiac Risk Assessment Portal</div>
            <div class="gov-sub">Machine-learning based cardiovascular screening &middot; Multi-algorithm comparison &middot; Explainable AI</div>
        </div>
    </div>
    <div class="gov-nav">{nav}</div>
    """)


def page_header(title, description):
    render(f"""
    <div class="page-header">
        <h1>{esc(title)}</h1>
        <p>{esc(description)}</p>
    </div>
    """)


def section_head(title, subtitle=""):
    sub = f"<p>{esc(subtitle)}</p>" if subtitle else ""
    render(f'<div class="section-head"><h3>{esc(title)}</h3>{sub}</div>')


def callout(text, kind="info", title=None):
    heading = f"<strong>{esc(title)}</strong><br>" if title else ""
    render(f'<div class="callout {kind}">{heading}{esc(text)}</div>')


def chip(text, kind="off"):
    return Html(f'<span class="chip {kind}">{esc(text)}</span>')


def kpi(label, value, note="", kind="number"):
    """kind: number | text | na"""
    css = "" if kind == "number" else f" {kind}"
    render(f"""
    <div class="kpi">
        <div class="kpi-label">{esc(label)}</div>
        <div class="kpi-value{css}">{esc(value)}</div>
        <div class="kpi-note">{esc(note)}</div>
    </div>
    """)


def html_table(headers, rows, numeric_columns=()):
    head = "".join(
        f'<th class="{"num" if i in numeric_columns else ""}">{esc(h)}</th>'
        for i, h in enumerate(headers)
    )
    body = ""
    for row in rows:
        cells = ""
        for i, value in enumerate(row):
            content = value if isinstance(value, Html) else esc(value)
            cls = ' class="num"' if i in numeric_columns else ""
            cells += f"<td{cls}>{content}</td>"
        body += f"<tr>{cells}</tr>"
    render(f"""
    <div class="table-wrap"><table class="data-table">
    <thead><tr>{head}</tr></thead><tbody>{body}</tbody>
    </table></div>
    """)


def disclaimer(text=None):
    text = text or (
        "HeartAI is an academic machine-learning project. It is not a "
        "certified medical device and cannot diagnose heart disease. "
        "Do not use this result to start, stop, or change medication. "
        "Seek medical advice for health concerns."
    )
    render(f'<div class="disclaimer"><strong>Medical disclaimer:</strong> {esc(text)}</div>')


def style_figure(fig, height=340, title=None):
    """Apply explicit, high-contrast styling to a Plotly figure."""
    axis = dict(
        gridcolor=GRID,
        linecolor="#94A3B8",
        zerolinecolor="#94A3B8",
        tickfont=dict(color="#334155", size=12),
        title_font=dict(color="#1E293B", size=13),
    )
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=height,
        font=dict(color="#1E293B", size=13, family="Noto Sans, Arial, sans-serif"),
        margin=dict(l=24, r=24, t=64 if title else 24, b=44),
        legend=dict(
            font=dict(color="#1E293B", size=12),
            bgcolor="rgba(255,255,255,0)"
        ),
        hoverlabel=dict(bgcolor="#FFFFFF", font=dict(color="#0F172A")),
    )
    if title:
        fig.update_layout(
            title=dict(
                text=title,
                font=dict(color=NAVY, size=16),
                x=0.0,
                xanchor="left"
            )
        )
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def show_chart(fig):
    # theme=None stops Streamlit from recolouring the chart text.
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False})


def fmt_num(value, digits=4):
    return "n/a" if value is None else f"{value:.{digits}f}"


def fmt_pct(value, digits=1):
    return "n/a" if value is None else f"{value * 100:.{digits}f}%"


def safe_div(numerator, denominator):
    return None if denominator == 0 else numerator / denominator


# =========================================================
# LOAD MODEL, SCALER AND ALL ALGORITHMS
# =========================================================

def saved_models_usable():
    """True only if the scaler, the best model and every algorithm listed in
    the comparison file open with the libraries installed on THIS server."""
    try:
        joblib.load(SCALER_PATH)
        joblib.load(MODEL_PATH)
        with open(COMPARISON_PATH) as f:
            results = json.load(f)["results"]
        for row in results:
            joblib.load(ALL_MODELS_DIR / row["file"])
        return len(results) >= 9
    except Exception:
        return False


@st.cache_resource(show_spinner="Preparing all algorithms (first start only, please wait)...")
def ensure_models():
    """Pickle files only work with the library versions that created them.
    If they are missing or cannot be opened, run train_model.py here so they
    match this server. Returns an error message, or None on success."""
    if saved_models_usable():
        return None

    script = Path(__file__).resolve().parent / "train_model.py"
    run = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True
    )
    if run.returncode != 0:
        return "Automatic training failed: " + run.stderr.strip()[-600:]
    return None


@st.cache_resource
def load_model_files(signature):
    """`signature` reloads the files whenever they change on disk."""
    if not MODEL_PATH.exists():
        return None, None, "models/best_model.pkl was not found."

    if not SCALER_PATH.exists():
        return None, None, "models/scaler.pkl was not found."

    try:
        loaded_model = joblib.load(MODEL_PATH)
        loaded_scaler = joblib.load(SCALER_PATH)
        return loaded_model, loaded_scaler, None

    except Exception as exc:
        return None, None, str(exc)


@st.cache_resource
def load_all_models(signature):
    """Load every trained algorithm and the comparison table written by
    train_model.py. `signature` refreshes the cache when the file changes.

    Returns (models, comparison, failures). `failures` lists every algorithm
    that could NOT be loaded and why, so nothing is skipped silently."""
    if not COMPARISON_PATH.exists():
        return {}, None, []
    try:
        with open(COMPARISON_PATH) as f:
            comparison = json.load(f)
    except Exception as exc:
        return {}, None, [{
            "model": "model_comparison.json",
            "file": str(COMPARISON_PATH),
            "reason": f"Could not read the comparison file: {exc}",
        }]

    loaded = {}
    failures = []
    for row in comparison.get("results", []):
        path = ALL_MODELS_DIR / row["file"]
        if not path.exists():
            failures.append({
                "model": row["model"],
                "file": str(path),
                "reason": "File not found on this server",
            })
            continue
        try:
            loaded[row["model"]] = joblib.load(path)
        except Exception as exc:
            failures.append({
                "model": row["model"],
                "file": str(path),
                "reason": f"{type(exc).__name__}: {str(exc)[:160]}",
            })
    return loaded, comparison, failures


training_error = ensure_models()
model, scaler, model_error = load_model_files(tuple(
    p.stat().st_mtime if p.exists() else 0
    for p in (MODEL_PATH, SCALER_PATH)
))
model_error = training_error or model_error

_comparison_stamp = (
    COMPARISON_PATH.stat().st_mtime if COMPARISON_PATH.exists() else 0
)
ALL_MODELS, COMPARISON, MODEL_LOAD_FAILURES = load_all_models(_comparison_stamp)
BEST_NAME = COMPARISON["best_model"] if COMPARISON else None

# Shows "Random Forest" / "XGBoost" etc. instead of the Python class name.
# If the algorithms have not been compared yet, NO algorithm name is shown
# (the old code showed the class name of whatever model was saved last).
MODEL_NAME = BEST_NAME or ("Saved model (not compared yet)" if model is not None else None)


def best_row():
    if not COMPARISON:
        return None
    for row in COMPARISON["results"]:
        if row["model"] == BEST_NAME:
            return row
    return None


def cv_available():
    """True when train_model.py stored k-fold cross-validation scores."""
    return bool(COMPARISON) and bool(COMPARISON.get("results")) and all(
        "cv_mean" in r for r in COMPARISON["results"]
    )


def rank_key(r):
    """Same rule as train_model.py: CV accuracy first, then test accuracy,
    F1 and ROC-AUC as tie-breakers."""
    auc = r["auc"] if r.get("auc") is not None else 0
    if cv_available():
        return (r["cv_mean"], r["accuracy"], r["f1"], auc)
    return (r["accuracy"], r["f1"], auc)


def ranked_results():
    if not COMPARISON:
        return []
    return sorted(COMPARISON["results"], key=rank_key, reverse=True)


def fmt_count(value):
    return "n/a" if value is None else f"{int(value):,}"


# =========================================================
# GEMINI CLIENT
# =========================================================

@st.cache_resource
def get_gemini_client(api_key):
    if genai is None:
        return None

    return genai.Client(api_key=api_key)


# =========================================================
# MODEL HELPERS (do not change the prediction logic)
# =========================================================

def get_input_columns():
    """Column names for the model input. IMPORTANT: the ORDER must be
    identical to training."""
    names = getattr(scaler, "feature_names_in_", None)
    if names is not None and len(names) == len(FEATURES):
        return list(names)
    return list(FEATURES)


def class1_probability(raw_inputs):
    """Probability of class 1 for raw (unscaled) inputs. Used by SHAP."""
    raw_inputs = np.asarray(raw_inputs, dtype=float)
    if raw_inputs.ndim == 1:
        raw_inputs = raw_inputs.reshape(1, -1)
    raw_frame = pd.DataFrame(raw_inputs, columns=get_input_columns())
    scaled_inputs = scaler.transform(raw_frame)

    if hasattr(model, "predict_proba"):
        probabilities = np.asarray(model.predict_proba(scaled_inputs))
        classes = list(getattr(model, "classes_", [0, 1]))
        if 1 in classes:
            return probabilities[:, classes.index(1)]
        return probabilities[:, -1]

    return np.asarray(model.predict(scaled_inputs), dtype=float)


def predict_all(scaled_input):
    """Run the same scaled input through every trained algorithm."""
    rows = []
    for name, mdl in ALL_MODELS.items():
        try:
            pred = int(mdl.predict(scaled_input)[0])
            prob = None
            if hasattr(mdl, "predict_proba"):
                classes = list(mdl.classes_)
                if 1 in classes:
                    prob = float(
                        mdl.predict_proba(scaled_input)[0][classes.index(1)]
                    )
            rows.append({"model": name, "prediction": pred, "probability": prob})
        except Exception:
            continue
    return rows


def scaler_statistics():
    """Real training statistics stored inside the saved scaler (or None)."""
    if scaler is None:
        return None
    mean = getattr(scaler, "mean_", None)
    scale = getattr(scaler, "scale_", None)
    if mean is None or scale is None or len(mean) != len(FEATURES):
        return None
    seen = getattr(scaler, "n_samples_seen_", None)
    return {
        "mean": np.asarray(mean, dtype=float),
        "scale": np.asarray(scale, dtype=float),
        "samples": int(np.max(seen)) if seen is not None else None,
    }


def compute_shap(values, probability):
    """SHAP values for the current input (best model).

    Reference profile = the real training mean stored in the saved scaler."""
    stats = scaler_statistics()
    if stats is None:
        raise ValueError(
            "The saved scaler does not contain training means, so a "
            "data-based SHAP reference profile is unavailable."
        )

    reference = stats["mean"].reshape(1, -1)
    current = np.asarray(values, dtype=float).reshape(1, -1)

    explainer = shap.KernelExplainer(class1_probability, reference)
    shap_result = explainer.shap_values(current, nsamples=80)

    if isinstance(shap_result, list):
        shap_array = np.asarray(shap_result[-1], dtype=float)
    else:
        shap_array = np.asarray(shap_result, dtype=float)

    if shap_array.ndim == 3:
        shap_array = shap_array[0, :, -1]
    elif shap_array.ndim == 2:
        shap_array = shap_array[0]
    elif shap_array.ndim != 1:
        raise ValueError(f"Unexpected SHAP result shape: {shap_array.shape}")

    if len(shap_array) != len(FEATURES):
        raise ValueError(
            "SHAP returned a different number of features than the model input."
        )

    return {
        "values": [float(v) for v in shap_array],
        "base": float(np.ravel(explainer.expected_value)[-1]),
        "output": float(class1_probability(current)[0]),
        "reference": [float(v) for v in reference[0]],
    }


# =========================================================
# DATASET + HELD-OUT EVALUATION (real data only)
# =========================================================

@st.cache_data(show_spinner="Reading dataset and evaluating the saved model...")
def load_and_evaluate(signature, feature_names, n_features, _model, _scaler):
    """Load dataset/heart.csv and, if the original train/test split can be
    verified against the saved scaler, evaluate the saved (best) model on the
    held-out test split."""

    df = None
    for encoding in ("utf-8", "latin1"):
        try:
            df = pd.read_csv(signature[0], encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
        except Exception as exc:
            return {"status": "error", "message": f"Could not read the dataset: {exc}"}

    if df is None:
        return {"status": "error", "message": "Could not decode the dataset file."}

    if TARGET_COLUMN not in df.columns:
        return {
            "status": "error",
            "message": f"The dataset has no '{TARGET_COLUMN}' column."
        }

    features = df.drop(
        columns=[TARGET_COLUMN] + TRAINING_TEXT_COLUMNS, errors="ignore"
    )

    if feature_names:
        missing = [c for c in feature_names if c not in features.columns]
        if missing:
            return {
                "status": "error",
                "message": "Columns used by the model are missing from the "
                           f"dataset: {missing}"
            }
        features = features[list(feature_names)]
    else:
        if features.shape[1] != n_features:
            features = features.select_dtypes("number")
        if features.shape[1] != n_features:
            return {
                "status": "error",
                "message": "The number of dataset feature columns does not "
                           "match the number of model inputs."
            }

    features = features.apply(pd.to_numeric, errors="coerce")
    target = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")

    if features.isnull().any().any() or target.isnull().any():
        return {
            "status": "error",
            "message": "The dataset contains missing or non-numeric values "
                       "in the model columns."
        }

    if not set(target.unique()).issubset({0, 1}):
        return {
            "status": "error",
            "message": f"'{TARGET_COLUMN}' must contain only 0 and 1."
        }

    target = target.astype(int)

    result = {
        "status": "ok",
        "message": "",
        "X": features,
        "y": target,
        "eval": None,
    }

    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    try:
        seen = int(np.max(np.asarray(_scaler.n_samples_seen_)))
        verified = (
            len(X_train) == seen
            and np.allclose(
                _scaler.mean_,
                X_train.mean().to_numpy(dtype=float),
                rtol=1e-5, atol=1e-8
            )
            and np.allclose(
                _scaler.scale_,
                X_train.std(ddof=0).to_numpy(dtype=float),
                rtol=1e-5, atol=1e-8
            )
        )
    except Exception:
        verified = False

    if not verified:
        result["eval"] = {
            "status": "unverified",
            "message": (
                "The original train/test split could not be reproduced: the "
                "statistics stored in the saved scaler do not match this "
                "dataset split. To avoid reporting misleading numbers, model "
                "performance is not shown. Re-train the model and evaluate it "
                "on a held-out test set to obtain verified metrics."
            ),
        }
        return result

    try:
        test_input = (
            X_test if getattr(_scaler, "feature_names_in_", None) is not None
            else X_test.to_numpy()
        )
        scaled_test = _scaler.transform(test_input)
        predicted = np.asarray(_model.predict(scaled_test)).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_test, predicted, labels=[0, 1]
        ).ravel()
        tn, fp, fn, tp = int(tn), int(fp), int(fn), int(tp)
        total = tn + fp + fn + tp

        probability = None
        if hasattr(_model, "predict_proba"):
            classes = list(getattr(_model, "classes_", [0, 1]))
            if 1 in classes:
                probability = np.asarray(
                    _model.predict_proba(scaled_test)
                )[:, classes.index(1)]

        auc = None
        roc = None
        if probability is not None:
            try:
                auc = float(roc_auc_score(y_test, probability))
                fpr, tpr, _ = roc_curve(y_test, probability)
                roc = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
            except Exception:
                auc, roc = None, None

        try:
            mcc = float(matthews_corrcoef(y_test, predicted))
        except Exception:
            mcc = None

        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        f1 = safe_div(2 * tp, 2 * tp + fp + fn)

        result["eval"] = {
            "status": "verified",
            "message": "",
            "n_train": int(len(X_train)),
            "n_test": int(total),
            "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "metrics": {
                "accuracy": safe_div(tp + tn, total),
                "precision": precision,
                "recall": recall,
                "specificity": safe_div(tn, tn + fp),
                "f1": f1,
                "auc": auc,
                "mcc": mcc,
                "npv": safe_div(tn, tn + fn),
            },
            "roc": roc,
        }

    except Exception as exc:
        result["eval"] = {
            "status": "error",
            "message": f"The saved model could not be evaluated: {exc}",
        }

    return result


def get_analysis():
    """Cached dataset bundle + evaluation, or a status dict."""
    if model is None or scaler is None:
        return {"status": "no_model", "message": "Model or scaler not loaded."}

    if not DATASET_PATH.exists():
        return {"status": "missing", "message": "dataset/heart.csv was not found."}

    signature = (
        str(DATASET_PATH),
        DATASET_PATH.stat().st_mtime,
        MODEL_PATH.stat().st_mtime,
        SCALER_PATH.stat().st_mtime,
    )
    names = getattr(scaler, "feature_names_in_", None)
    names = tuple(str(n) for n in names) if names is not None else None
    n_features = int(getattr(scaler, "n_features_in_", len(FEATURES)))

    return load_and_evaluate(signature, names, n_features, model, scaler)


DATA_MISSING_MESSAGE = (
    "Data not available. Please provide the required dataset "
    "(dataset/heart.csv) to display this analysis."
)


# =========================================================
# ALGORITHM COMPARISON (all 9 models)
# =========================================================

def comparison_figure():
    rows = sorted(COMPARISON["results"], key=lambda r: r["accuracy"])
    fig = go.Figure(go.Bar(
        x=[r["accuracy"] * 100 for r in rows],
        y=[r["model"] for r in rows],
        orientation="h",
        marker_color=BLUE,
        text=[f"{r['accuracy'] * 100:.2f}%" for r in rows],
        textposition="outside",
        cliponaxis=False,
        textfont=dict(color="#1E293B", size=12),
        hovertemplate="%{y}: %{x:.2f}%<extra></extra>"
    ))
    style_figure(
        fig, 420,
        f"Test accuracy of all {len(rows)} algorithms (held-out test set)"
    )
    lowest = min(r["accuracy"] for r in rows) * 100
    fig.update_xaxes(
        range=[max(0, lowest - 10), min(100, 100.5)],
        ticksuffix="%",
        title_text="Accuracy"
    )
    return fig


def cv_figure():
    """Box plot of the k cross-validation fold scores of every algorithm."""
    rows = list(reversed(ranked_results()))
    folds = COMPARISON.get("cv_folds") or len(rows[0]["cv_scores"])
    fig = go.Figure()
    for r in rows:
        fig.add_trace(go.Box(
            x=[s * 100 for s in r["cv_scores"]],
            name=r["model"],
            orientation="h",
            boxpoints="all",
            jitter=0.4,
            pointpos=0,
            marker=dict(color=BLUE, size=7),
            line=dict(color=BLUE),
            fillcolor="rgba(31, 78, 154, 0.15)",
            showlegend=False,
            hovertemplate="%{y}: %{x:.2f}%<extra></extra>"
        ))
    style_figure(
        fig, 440,
        f"{folds}-fold cross-validated accuracy (each dot is one fold)"
    )
    fig.update_xaxes(ticksuffix="%", title_text="Validation accuracy")
    return fig


def metrics_figure():
    """Grouped bars: precision, recall, F1 for every algorithm."""
    rows = ranked_results()
    names = [r["model"] for r in rows]
    fig = go.Figure()
    for key, label, color in (
        ("precision", "Precision", BLUE),
        ("recall", "Recall", SAFFRON),
        ("f1", "F1-score", TEAL),
    ):
        fig.add_trace(go.Bar(
            x=names, y=[r[key] * 100 for r in rows],
            name=label, marker_color=color
        ))
    style_figure(fig, 380, "Precision, recall and F1 by algorithm")
    fig.update_layout(
        barmode="group",
        legend=dict(
            orientation="h", yanchor="bottom", y=1.0,
            xanchor="right", x=1.0,
            font=dict(color="#1E293B", size=12)
        )
    )
    lowest = min(min(r["precision"], r["recall"], r["f1"]) for r in rows) * 100
    fig.update_yaxes(range=[max(0, lowest - 10), 100], ticksuffix="%")
    fig.update_xaxes(tickangle=-30)
    return fig


PR_COLORS = [
    BLUE, SAFFRON, TEAL, RED, "#7C3AED",
    "#0891B2", "#CA8A04", "#DB2777", "#475569",
]


def pr_figure():
    """Precision-recall curves of every algorithm on the held-out test set.
    Returns None when the comparison file has no curve data."""
    rows = [r for r in ranked_results() if r.get("pr")]
    if not rows:
        return None
    rate = (COMPARISON.get("data_checks") or {}).get("test_positive_rate")
    fig = go.Figure()
    lowest = 1.0
    for i, r in enumerate(rows):
        pr = r["pr"]
        lowest = min(lowest, min(pr["precision"]))
        ap = f" (AP {r['ap']:.3f})" if r.get("ap") is not None else ""
        fig.add_trace(go.Scatter(
            x=pr["recall"], y=pr["precision"], mode="lines",
            name=f"{r['model']}{ap}",
            line=dict(color=PR_COLORS[i % len(PR_COLORS)], width=2),
            hovertemplate=(
                "%{fullData.name}<br>Recall %{x:.3f}<br>"
                "Precision %{y:.3f}<extra></extra>"
            )
        ))
    if rate is not None:
        lowest = min(lowest, rate)
        fig.add_hline(
            y=rate, line_dash="dash", line_color="#64748B",
            annotation_text=f"No-skill baseline ({rate:.2f})",
            annotation_position="bottom left",
            annotation_font_color="#475569"
        )
    style_figure(
        fig, 460,
        "Precision-recall curves of all algorithms (held-out test set)"
    )
    fig.update_xaxes(range=[0, 1], title_text="Recall")
    fig.update_yaxes(
        range=[max(0.0, lowest - 0.05), 1.02], title_text="Precision"
    )
    fig.update_layout(
        legend=dict(font=dict(color="#1E293B", size=12), bgcolor="rgba(255,255,255,0.85)")
    )
    return fig


def render_load_failures():
    """Show which algorithms could not be loaded, and why."""
    if not MODEL_LOAD_FAILURES:
        return
    expected = len(COMPARISON["results"]) if COMPARISON else 0
    callout(
        f"Only {len(ALL_MODELS)} of {expected} algorithms could be loaded, so "
        "the others are missing from the prediction table. Common causes: the "
        "file was not pushed to GitHub (check .gitignore and the 100 MB file "
        "limit), or the scikit-learn / xgboost version on the server differs "
        "from the one used for training.",
        "warning",
        "Some algorithms did not load"
    )
    html_table(
        ["Algorithm", "File", "Reason"],
        [[f["model"], f["file"], f["reason"]] for f in MODEL_LOAD_FAILURES]
    )


def render_comparison(show_metric_chart=False):
    """Charts + table + final-result banner. Used on Dashboard and Analytics.
    The winner is named only AFTER the charts and the table."""
    if not COMPARISON:
        callout(
            "Run 'python train_model.py' to create "
            "models/model_comparison.json and train all algorithms.",
            "warning",
            "Algorithm comparison unavailable"
        )
        return

    best = best_row()
    ranked = ranked_results()
    total = len(ranked)
    use_cv = cv_available()
    folds = COMPARISON.get("cv_folds")

    if use_cv:
        steps = (
            "Step 1: all algorithms were trained on the same training data. "
            f"Step 2: each was scored with {folds}-fold cross-validation on "
            "that training data. Step 3: they were ranked by mean "
            "cross-validated accuracy (test accuracy, F1 and ROC-AUC break "
            "ties). Step 4: the top-ranked algorithm was scored once on the "
            "unseen test records and is used for the final prediction."
        )
    else:
        steps = (
            "Step 1: all algorithms were trained on the same data. "
            "Step 2: each was tested on the same unseen test records. "
            "Step 3: they were ranked by accuracy (F1 and ROC-AUC break "
            "ties). Step 4: the top-ranked algorithm is used for the final "
            "prediction. Re-run train_model.py to add cross-validation."
        )
    callout(steps, "info", "How the final algorithm is chosen")

    render_load_failures()

    if use_cv:
        show_chart(cv_figure())
    show_chart(comparison_figure())

    if show_metric_chart:
        show_chart(metrics_figure())
        pr_fig = pr_figure()
        if pr_fig is not None:
            show_chart(pr_fig)
            st.caption(
                "Precision-recall curves on the held-out test set. AP is the "
                "average precision (area under the curve); the dashed line is "
                "a classifier that guesses at the dataset's positive rate."
            )

    rows = []
    for rank, r in enumerate(ranked, start=1):
        if use_cv:
            rows.append([
                str(rank), r["model"],
                f"{r['cv_mean'] * 100:.2f}% ± {r['cv_std'] * 100:.2f}",
                fmt_num(r["accuracy"]), fmt_num(r["precision"]),
                fmt_num(r["recall"]), fmt_num(r["f1"]), fmt_num(r["auc"])
            ])
        else:
            rows.append([
                str(rank), r["model"], fmt_num(r["accuracy"]),
                fmt_num(r["precision"]), fmt_num(r["recall"]),
                fmt_num(r["f1"]), fmt_num(r["auc"])
            ])
    if use_cv:
        html_table(
            ["Rank", "Algorithm", f"{folds}-fold CV accuracy", "Test accuracy",
             "Precision", "Recall", "F1", "ROC-AUC"],
            rows, numeric_columns=(0, 2, 3, 4, 5, 6, 7)
        )
    else:
        html_table(
            ["Rank", "Algorithm", "Accuracy", "Precision", "Recall", "F1",
             "ROC-AUC"],
            rows, numeric_columns=(0, 2, 3, 4, 5, 6)
        )
    st.caption(
        "All algorithms were trained on the same training split "
        f"(n = {fmt_count(COMPARISON.get('n_train'))}) and evaluated on the "
        f"same held-out test split (n = {fmt_count(COMPARISON.get('n_test'))}). "
        "See the 'How It Was Tested' page for the cross-validation folds, "
        "data checks and precision-recall curves."
    )

    # Final result: revealed last.
    if total > 1:
        runner = ranked[1]
        if use_cv:
            margin = (best["cv_mean"] - runner["cv_mean"]) * 100
            unit = "cross-validated accuracy"
        else:
            margin = (best["accuracy"] - runner["accuracy"]) * 100
            unit = "accuracy"
        detail = (
            f" It leads the runner-up, {runner['model']}, by "
            f"{margin:.2f} percentage points of {unit}."
            if margin > 0 else
            f" It ties with {runner['model']} on {unit} and wins on the "
            f"tie-break metrics."
        )
    else:
        detail = ""

    if use_cv:
        final_text = (
            f"Out of {total} algorithms, {BEST_NAME} had the highest mean "
            f"{folds}-fold cross-validated accuracy "
            f"({best['cv_mean'] * 100:.2f}% ± {best['cv_std'] * 100:.2f}). "
            f"On the unseen test set it scored {best['accuracy'] * 100:.2f}%."
            f"{detail} It is therefore used for the final prediction."
        )
    else:
        final_text = (
            f"Out of {total} algorithms, {BEST_NAME} scored the highest "
            f"accuracy ({best['accuracy'] * 100:.2f}%) on the test set."
            f"{detail} It is therefore used for the final prediction."
        )
    callout(final_text, "success", f"Final result: {BEST_NAME} selected")


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:
    st.radio("Language / भाषा", ["English", "हिन्दी"],
             horizontal=True, key="lang")

    hi = st.session_state.get("lang") == "हिन्दी"
    st.link_button(
        "🏥 पास के हृदय अस्पताल खोजें" if hi else "🏥 Find nearby heart hospitals",
        "https://www.google.com/maps/search/?api=1&query=heart+hospitals+near+me",
        type="primary",
    )
    st.markdown(
        "🚑 **आपातकाल में 112 पर कॉल करें**" if hi
        else "🚑 **Emergency: call 112**"
    )

    render("""
    <div class="brand">
        <div class="brand-mark">
            <svg width="24" height="24" viewBox="0 0 24 24" fill="#B91C1C">
                <path d="M12 21.35l-1.45-1.32C5.4 15.36 2 12.28 2 8.5 2 5.42 4.42 3 7.5 3c1.74 0 3.41.81 4.5 2.09C13.09 3.81 14.76 3 16.5 3 19.58 3 22 5.42 22 8.5c0 3.78-3.4 6.86-8.55 11.54L12 21.35z"/>
            </svg>
        </div>
        <div>
            <div class="brand-name">HeartAI</div>
            <div class="brand-sub">Cardiac Risk Portal</div>
        </div>
    </div>
    """)

    st.markdown(
        '<div class="side-heading">Services</div>',
        unsafe_allow_html=True
    )

    page = st.radio(
        "Navigation",
        PAGES,
        label_visibility="collapsed"
    )

    st.markdown(
        '<div class="side-heading">System status</div>',
        unsafe_allow_html=True
    )

    model_text, model_css = (
        ("Loaded", "s-ok") if model is not None else ("Unavailable", "s-warn")
    )
    _expected = len(COMPARISON["results"]) if COMPARISON else 0
    if ALL_MODELS and len(ALL_MODELS) == _expected:
        algo_text, algo_css = f"{len(ALL_MODELS)} loaded", "s-ok"
    elif ALL_MODELS:
        algo_text, algo_css = f"{len(ALL_MODELS)} of {_expected} loaded", "s-warn"
    else:
        algo_text, algo_css = "Not trained", "s-warn"
    data_text, data_css = (
        ("Found", "s-ok") if DATASET_PATH.exists() else ("Not found", "s-off")
    )
    shap_text, shap_css = (
        ("Installed", "s-ok") if shap is not None else ("Not installed", "s-off")
    )
    if get_secret("GEMINI_API_KEY") and genai is not None:
        gemini_text, gemini_css = "Ready", "s-ok"
    else:
        gemini_text, gemini_css = "Not set up", "s-off"

    render(f"""
    <div class="status-box">
        <div class="status-row"><span>Best model</span><span class="{model_css}">{model_text}</span></div>
        <div class="status-row"><span>Algorithms</span><span class="{algo_css}">{algo_text}</span></div>
        <div class="status-row"><span>Dataset</span><span class="{data_css}">{data_text}</span></div>
        <div class="status-row"><span>SHAP</span><span class="{shap_css}">{shap_text}</span></div>
        <div class="status-row"><span>Gemini</span><span class="{gemini_css}">{gemini_text}</span></div>
    </div>
    <div class="side-footer">
        HeartAI is an academic project.<br>
        Its output is not a medical diagnosis.
    </div>
    """)


# =========================================================
# DASHBOARD
# =========================================================

def page_dashboard():

    render("""
    <div class="hero">
        <span class="eyebrow">AI-assisted cardiac risk screening</span>
        <h1>Cardiac Risk Assessment &mdash; Multi-Algorithm Platform</h1>
        <p>
            Nine machine-learning algorithms are trained on the same data and
            compared with k-fold cross-validation and held-out test metrics.
            The best-performing algorithm is selected automatically and used
            for the final prediction. Every figure on
            this dashboard comes from your trained models, your saved scaler
            or your dataset, and is marked as unavailable when it cannot be
            verified.
        </p>
    </div>
    """)

    if model_error:
        callout(model_error, "error", "The model could not be loaded")

    stats = scaler_statistics()
    analysis = get_analysis()
    evaluation = analysis.get("eval") if analysis else None
    best = best_row()

    section_head("Model overview", "Read directly from the saved models, scaler and dataset.")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        n_in = getattr(model, "n_features_in_", None) if model is not None else None
        kpi(
            "Input features",
            str(int(n_in)) if n_in is not None else str(len(FEATURES)),
            "Clinical parameters used by every algorithm"
        )

    with c2:
        if COMPARISON:
            kpi(
                "Algorithms compared", str(len(COMPARISON["results"])),
                "From models/model_comparison.json"
            )
        else:
            kpi("Algorithms compared", "Unavailable", "Run train_model.py", "na")

    with c3:
        if stats and stats["samples"] is not None:
            kpi("Training samples", f"{stats['samples']:,}", "From the saved scaler")
        else:
            kpi("Training samples", "Unavailable", "Not stored in the scaler", "na")

    with c4:
        if COMPARISON:
            kpi(
                "Test records",
                f"{COMPARISON.get('n_test', 0):,}",
                "Unseen data used to compare the algorithms"
            )
        else:
            kpi("Test records", "Unavailable", "Run train_model.py", "na")

    section_head(
        "Algorithm comparison",
        "All algorithms ranked by cross-validated accuracy; the best one gives the final result."
    )
    render_comparison()

    section_head("System readiness", "What is available in this installation.")

    verified = evaluation is not None and evaluation["status"] == "verified"

    rows = []
    rows.append([
        "Best model",
        chip("Loaded", "ok") if model is not None else chip("Not found", "bad"),
        f"{MODEL_NAME or 'n/a'} ({MODEL_PATH})"
    ])
    _expected = len(COMPARISON["results"]) if COMPARISON else 0
    if ALL_MODELS and len(ALL_MODELS) == _expected:
        rows.append([
            "All algorithms", chip(f"{len(ALL_MODELS)} loaded", "ok"),
            str(ALL_MODELS_DIR)
        ])
    elif ALL_MODELS:
        _missing = ", ".join(f["model"] for f in MODEL_LOAD_FAILURES) or "unknown"
        rows.append([
            "All algorithms",
            chip(f"{len(ALL_MODELS)} of {_expected} loaded", "warn"),
            f"Not loaded: {_missing}. See the Algorithm comparison section."
        ])
    else:
        rows.append(["All algorithms", chip("Not trained", "warn"), str(ALL_MODELS_DIR)])
    rows.append([
        "Scaler",
        chip("Loaded", "ok") if scaler is not None else chip("Not found", "bad"),
        str(SCALER_PATH)
    ])

    if analysis and analysis.get("status") == "ok":
        rows.append([
            "Dataset",
            chip("Loaded", "ok"),
            f"{len(analysis['X']):,} records in {DATASET_PATH}"
        ])
    elif analysis and analysis.get("status") == "error":
        rows.append(["Dataset", chip("Problem", "warn"), analysis["message"]])
    else:
        rows.append(["Dataset", chip("Not found", "off"), str(DATASET_PATH)])

    if verified:
        rows.append([
            "Held-out evaluation",
            chip("Verified", "ok"),
            "Original split reproduced and matched to the saved scaler"
        ])
    elif evaluation is not None:
        rows.append([
            "Held-out evaluation",
            chip("Not verified", "warn"),
            evaluation["message"]
        ])
    else:
        rows.append([
            "Held-out evaluation",
            chip("Unavailable", "off"),
            "Requires the dataset"
        ])

    rows.append([
        "SHAP explanations",
        chip("Installed", "ok") if shap is not None else chip("Not installed", "off"),
        "pip install shap" if shap is None else "Available on the Prediction page"
    ])
    rows.append([
        "Gemini assistant",
        chip("Configured", "ok") if (get_secret("GEMINI_API_KEY") and genai is not None)
        else chip("Not set up", "off"),
        "GEMINI_API_KEY in .streamlit/secrets.toml"
    ])

    html_table(["Component", "Status", "Detail"], rows)

    section_head("Services")
    n1, n2, n3 = st.columns(3)
    with n1:
        render("""
        <div class="kpi"><div class="kpi-label">Prediction</div>
        <div class="kpi-note" style="font-size:13.5px;margin-top:10px;">
        Enter the five clinical values. All algorithms predict; the best one
        gives the final result, with a SHAP explanation.</div></div>
        """)
    with n2:
        render("""
        <div class="kpi"><div class="kpi-label">Analytics</div>
        <div class="kpi-note" style="font-size:13.5px;margin-top:10px;">
        Compare every algorithm, review the confusion matrix, ROC curve and
        dataset statistics.</div></div>
        """)
    with n3:
        render("""
        <div class="kpi"><div class="kpi-label">AI Assistant</div>
        <div class="kpi-note" style="font-size:13.5px;margin-top:10px;">
        Ask general heart-health questions. The assistant gives educational
        information only.</div></div>
        """)

    disclaimer()


# =========================================================
# PREDICTION PAGE
# =========================================================

def probability_figure(prob_by_class):
    fig = go.Figure()
    colors = {0: TEAL, 1: RED}

    for label, probability in sorted(prob_by_class.items()):
        fig.add_trace(go.Bar(
            x=[probability * 100],
            y=["Model output"],
            orientation="h",
            name=f"Class {label}",
            marker_color=colors.get(label, BLUE),
            text=[f"{probability * 100:.1f}%"],
            textposition="inside",
            insidetextanchor="middle",
            textfont=dict(color="#FFFFFF", size=15),
            cliponaxis=False,
            hovertemplate=f"Class {label}: %{{x:.2f}}%<extra></extra>"
        ))

    style_figure(fig, 190, "Class probabilities (best model output)")
    fig.update_layout(
        barmode="stack",
        legend=dict(
            orientation="h", yanchor="bottom", y=1.0,
            xanchor="right", x=1.0,
            font=dict(color="#1E293B", size=12)
        )
    )
    fig.update_xaxes(range=[0, 100], ticksuffix="%", title_text="Probability")
    fig.update_yaxes(visible=False)
    return fig


def all_models_figure(all_preds):
    """Class 1 probability from every algorithm for the entered values."""
    rows = [p for p in all_preds if p["probability"] is not None]
    rows = sorted(rows, key=lambda p: p["probability"])
    fig = go.Figure(go.Bar(
        x=[p["probability"] * 100 for p in rows],
        y=[p["model"] for p in rows],
        orientation="h",
        marker_color=[TEAL if p["model"] == BEST_NAME else BLUE for p in rows],
        text=[f"{p['probability'] * 100:.1f}%" for p in rows],
        textposition="outside",
        cliponaxis=False,
        textfont=dict(color="#1E293B", size=12),
        hovertemplate="%{y}: %{x:.2f}%<extra></extra>"
    ))
    style_figure(fig, 400, "Class 1 probability by algorithm (best model in green)")
    fig.update_xaxes(range=[0, 115], ticksuffix="%", title_text="Class 1 probability")
    return fig


def zscore_figure(inputs, stats):
    z_values = [
        (inputs[name] - stats["mean"][i]) / stats["scale"][i]
        for i, name in enumerate(FEATURES)
    ]
    fig = go.Figure(go.Bar(
        x=z_values,
        y=FEATURE_LABELS,
        orientation="h",
        marker_color=BLUE,
        text=[f"{z:+.2f}" for z in z_values],
        textposition="outside",
        cliponaxis=False,
        textfont=dict(color="#1E293B", size=12),
        hovertemplate="%{y}: %{x:+.2f} standard deviations<extra></extra>"
    ))
    style_figure(fig, 300, "Entered values vs training data")
    pad = max(1.0, max(abs(z) for z in z_values) * 1.3)
    fig.add_vline(x=0, line_width=1.5, line_color="#64748B")
    fig.update_xaxes(
        range=[-pad, pad],
        title_text="Standard deviations from the training mean"
    )
    fig.update_yaxes(autorange="reversed")
    return fig


def shap_figure(shap_info):
    order = np.argsort(np.abs(shap_info["values"]))
    values = [shap_info["values"][i] for i in order]
    labels = [FEATURE_LABELS[i] for i in order]

    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation="h",
        marker_color=[RED if v > 0 else TEAL for v in values],
        text=[f"{v:+.4f}" for v in values],
        textposition="outside",
        cliponaxis=False,
        textfont=dict(color="#1E293B", size=12),
        hovertemplate="%{y}<br>Contribution: %{x:+.4f}<extra></extra>"
    ))
    style_figure(fig, 330, "Feature contribution to the class 1 probability")
    pad = max(abs(v) for v in values) * 1.35 or 0.05
    fig.add_vline(x=0, line_width=1.5, line_color="#64748B")
    fig.update_xaxes(
        range=[-pad, pad],
        title_text="SHAP value (change in class 1 probability)"
    )
    return fig


def render_result(result):

    prediction = result["prediction"]
    prob_by_class = result.get("prob_by_class")
    risk_probability = result["probability"]
    inputs = result["inputs"]
    all_preds = result.get("all_models") or []

    if prediction == 1:
        accent = RED
        title = "Final result: Class 1 predicted"
        sub = (
            "The best-performing algorithm assigns the entered values to the "
            "positive class (heart_disease = 1). This is a screening output "
            "from a machine-learning model, not a diagnosis."
        )
    else:
        accent = TEAL
        title = "Final result: Class 0 predicted"
        sub = (
            "The best-performing algorithm assigns the entered values to the "
            "negative class (heart_disease = 0). This is a screening output "
            "from a machine-learning model and does not rule out heart disease."
        )

    best = best_row()
    best_text = (
        f"Best of {len(COMPARISON['results'])} algorithms "
        f"({best['accuracy'] * 100:.2f}% accuracy)"
        if best else "Best saved model"
    )

    render(f"""
    <div class="result-card" style="--accent:{accent};">
        <div class="result-eyebrow">Model output &nbsp;·&nbsp; {esc(result["time"])}</div>
        <div class="result-title">{esc(title)}</div>
        <div class="result-sub">{esc(sub)}</div>
        <div class="badge-row">
            <span class="badge">Final model: {esc(result["model_name"])}</span>
            <span class="badge">{esc(best_text)}</span>
            <span class="badge">Screening output, not a diagnosis</span>
            <span class="badge">Probability calibration not verified</span>
        </div>
    </div>
    """)

    if (
        prob_by_class is not None
        and (risk_probability >= 0.5) != (prediction == 1)
    ):
        callout(
            "For this model type the predicted class (from predict) and the "
            "class 1 probability (from predict_proba) do not point the same "
            "way at a 50% cut-off. Both values are the model's real outputs.",
            "warning",
            "Note"
        )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kpi("Predicted class", str(prediction), "From the best algorithm")
    with k2:
        if prob_by_class is not None:
            kpi("Class 1 probability", fmt_pct(risk_probability), "From model.predict_proba")
        else:
            kpi("Class 1 probability", "Unavailable", "This model has no predict_proba", "na")
    with k3:
        if prob_by_class is not None and 0 in prob_by_class:
            kpi("Class 0 probability", fmt_pct(prob_by_class[0]), "From model.predict_proba")
        else:
            kpi("Class 0 probability", "Unavailable", "This model has no predict_proba", "na")
    with k4:
        kpi(
            "Final model", result["model_name"],
            "Selected by cross-validation" if cv_available()
            else "Highest accuracy among all algorithms",
            "text"
        )

    # -------------------------------------------------
    # ALL ALGORITHMS ON THIS INPUT
    # -------------------------------------------------

    if all_preds:
        section_head(
            "All algorithms on this input",
            f"Every algorithm predicts; the final result comes from the best "
            f"one ({BEST_NAME})."
        )
        votes = sum(p["prediction"] for p in all_preds)
        callout(
            f"{votes} of {len(all_preds)} algorithms predict class 1 and "
            f"{len(all_preds) - votes} predict class 0. Final result "
            f"({BEST_NAME}): class {prediction}.",
            "info",
            "Algorithm agreement"
        )

        left_a, right_a = st.columns([3, 2])
        with left_a:
            show_chart(all_models_figure(all_preds))
        with right_a:
            html_table(
                ["Algorithm", "Class", "Class 1 prob.", "Role"],
                [
                    [
                        p["model"],
                        str(p["prediction"]),
                        fmt_pct(p["probability"]) if p["probability"] is not None else "n/a",
                        chip("Final result", "ok") if p["model"] == BEST_NAME
                        else chip("Compared", "off"),
                    ]
                    for p in all_preds
                ],
                numeric_columns=(1, 2)
            )

    section_head("Result visualisation")
    stats = scaler_statistics()
    left, right = st.columns(2)

    with left:
        if prob_by_class is not None:
            show_chart(probability_figure(prob_by_class))
            st.caption(
                "Probabilities are the raw outputs of predict_proba. They have "
                "not been verified as calibrated real-world risk."
            )
        else:
            callout(
                "This model type does not provide class probabilities.",
                "info",
                "Probability not available"
            )

    with right:
        if stats is not None:
            show_chart(zscore_figure(inputs, stats))
            st.caption(
                "Each bar shows how far the entered value is from the mean of "
                "the training data, in standard deviations. Means and "
                "deviations come from the saved scaler."
            )
        else:
            callout(
                "The saved scaler does not store training statistics, so the "
                "comparison with the training data cannot be shown.",
                "info",
                "Data not available"
            )

    # -------------------------------------------------
    # EXPLAINABLE AI (SHAP)
    # -------------------------------------------------

    section_head(
        "Explainable AI (SHAP)",
        "How each input moved the best model's output relative to the "
        "average training profile."
    )

    shap_info = result.get("shap")

    if shap is None:
        callout(
            "SHAP is not installed in this environment. Install it with "
            "'pip install shap' and restart Streamlit to enable explanations.",
            "info",
            "SHAP unavailable"
        )
    elif shap_info is None:
        callout("SHAP was not calculated for this prediction.", "info")
    elif "error" in shap_info:
        callout(
            "Your prediction is still available. Details: "
            + shap_info["error"],
            "warning",
            "SHAP explanation could not be calculated"
        )
    else:
        show_chart(shap_figure(shap_info))

        rows = []
        for i in range(len(FEATURES)):
            value = shap_info["values"][i]
            if value > 0:
                direction = "Toward class 1"
            elif value < 0:
                direction = "Away from class 1"
            else:
                direction = "No effect"
            rows.append([
                FEATURE_LABELS[i],
                f"{inputs[FEATURES[i]]:g} {FEATURE_UNITS[i]}",
                f"{shap_info['reference'][i]:.2f} {FEATURE_UNITS[i]}",
                f"{value:+.4f}",
                direction
            ])
        html_table(
            ["Feature", "Entered value", "Reference (training mean)",
             "SHAP value", "Direction"],
            rows,
            numeric_columns=(3,)
        )

        st.caption(
            f"Reference output at the training-mean profile: "
            f"{shap_info['base'] * 100:.2f}% (class 1 probability). "
            f"Model output for the entered values: "
            f"{shap_info['output'] * 100:.2f}%. Contributions sum to the "
            f"difference between the two. SHAP describes how the model "
            f"behaves, not what causes heart disease."
        )

    # -------------------------------------------------
    # INPUT SUMMARY
    # -------------------------------------------------

    section_head("Input summary", "The exact values sent to the models.")

    summary_rows = []
    for i, name in enumerate(FEATURES):
        entered = inputs[name]
        if stats is not None:
            z = (entered - stats["mean"][i]) / stats["scale"][i]
            summary_rows.append([
                FEATURE_LABELS[i],
                f"{entered:g} {FEATURE_UNITS[i]}",
                f"{stats['mean'][i]:.2f}",
                f"{stats['scale'][i]:.2f}",
                f"{z:+.2f}"
            ])
        else:
            summary_rows.append([
                FEATURE_LABELS[i], f"{entered:g} {FEATURE_UNITS[i]}",
                "n/a", "n/a", "n/a"
            ])

    html_table(
        ["Parameter", "Entered value", "Training mean", "Training std. dev.", "Standardised (z)"],
        summary_rows,
        numeric_columns=(2, 3, 4)
    )

    # -------------------------------------------------
    # PDF PATIENT REPORT
    # -------------------------------------------------

    section_head(
        "Patient report (PDF)",
        "Enter the patient's name and download a professional report of "
        "this prediction."
    )

    if build_patient_report is None:
        callout(
            "Install the required packages with 'pip install reportlab "
            "matplotlib', make sure report_pdf.py is in the same folder as "
            "app.py, then restart Streamlit. Details: "
            + str(REPORT_IMPORT_ERROR),
            "warning",
            "PDF report unavailable"
        )
    else:
        report_name = st.text_input(
            "Patient name (printed on the report)",
            value=result.get("patient_name", ""),
            placeholder="Enter the patient's full name",
            key=f"report_name_{result['time']}"
        ).strip()

        if not report_name:
            callout(
                "Enter the patient's name above to create the PDF report.",
                "info"
            )
        else:
            cache_key = (result["time"], report_name)
            cached = st.session_state.get("heartai_pdf_cache")
            if cached and cached[0] == cache_key:
                pdf_bytes = cached[1]
            else:
                try:
                    with st.spinner("Preparing the PDF report..."):
                        pdf_bytes = build_patient_report(
                            patient_name=report_name,
                            result=result,
                            features=FEATURES,
                            feature_labels=FEATURE_LABELS,
                            feature_units=FEATURE_UNITS,
                            stats=stats,
                            comparison=COMPARISON,
                            best_name=BEST_NAME,
                            all_preds=all_preds,
                        )
                    st.session_state["heartai_pdf_cache"] = (cache_key, pdf_bytes)
                except Exception as pdf_error:
                    pdf_bytes = None
                    callout(str(pdf_error), "error", "The PDF could not be created")

            if pdf_bytes:
                safe_name = "".join(
                    ch if ch.isalnum() else "_" for ch in report_name
                ).strip("_") or "patient"
                st.download_button(
                    "Download patient report (PDF)",
                    pdf_bytes,
                    file_name=f"HeartAI_Report_{safe_name}.pdf",
                    mime="application/pdf",
                    key="download_pdf_report"
                )

    export = pd.DataFrame([{
        "time": result["time"],
        "patient_name": result.get("patient_name", ""),
        **{f: inputs[f] for f in FEATURES},
        "final_model": result["model_name"],
        "predicted_class": prediction,
        "class_1_probability": (
            round(risk_probability, 6) if prob_by_class is not None else ""
        ),
        **{
            f"{p['model']}_class": p["prediction"] for p in all_preds
        },
    }])
    st.download_button(
        "Download this result (CSV)",
        export.to_csv(index=False),
        file_name="heartai_result.csv",
        mime="text/csv"
    )

    disclaimer()


def page_prediction():

    page_header(
        "Cardiac Risk Prediction",
        "Enter the five parameters used by the trained models. All algorithms "
        "predict; the best-performing one gives the final result. The result "
        "is an academic screening output, not a diagnosis."
    )

    if model_error:
        callout(
            model_error + " Check that best_model.pkl and scaler.pkl exist "
            "inside the models folder.",
            "error",
            "The model could not be loaded"
        )

    # -----------------------------------------------------
    # INPUT FORM
    # -----------------------------------------------------

    with st.form("heart_prediction_form"):

        st.subheader("Patient parameters")

        patient_name = st.text_input(
            "Patient name",
            placeholder="Enter the patient's full name (printed on the PDF report)"
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.slider(
                "Age (years)",
                min_value=1,
                max_value=120,
                value=45
            )

            blood_pressure = st.slider(
                "Blood pressure (mmHg)",
                min_value=50,
                max_value=250,
                value=120
            )

        with col2:
            cholesterol = st.slider(
                "Cholesterol (mg/dL)",
                min_value=50,
                max_value=500,
                value=200
            )

            bmi = st.slider(
                "BMI (kg/m²)",
                min_value=10.0,
                max_value=60.0,
                value=25.0,
                step=0.5
            )

        with col3:
            glucose_level = st.slider(
                "Fasting glucose (mg/dL)",
                min_value=20,
                max_value=400,
                value=100
            )

            n_algos = len(ALL_MODELS) if ALL_MODELS else 1
            render(f"""
            <div class="kpi" style="min-height:0;margin-top:8px;">
                <div class="kpi-label">Model input</div>
                <div class="kpi-note" style="font-size:13px;margin-top:8px;">
                    {len(FEATURES)} features, standardised with the saved
                    scaler, then evaluated by {n_algos} algorithm(s).
                </div>
            </div>
            """)

        submitted = st.form_submit_button("Run cardiac risk analysis")

    # -----------------------------------------------------
    # RUN PREDICTION
    # -----------------------------------------------------

    if submitted:

        if model is None or scaler is None:
            callout(
                "Prediction is unavailable because the model or scaler "
                "could not be loaded.",
                "error"
            )

        else:
            try:
                values = [
                    age,
                    blood_pressure,
                    cholesterol,
                    bmi,
                    glucose_level
                ]

                model_input = pd.DataFrame(
                    [values], columns=get_input_columns()
                )

                # Same scaler as used during training.
                input_scaled = scaler.transform(model_input)

                # Final result = best algorithm (saved as best_model.pkl).
                prediction = int(model.predict(input_scaled)[0])

                prob_by_class = None
                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba(input_scaled)[0]
                    model_classes = list(model.classes_)

                    prob_by_class = {
                        int(label): float(p)
                        for label, p in zip(model_classes, probabilities)
                    }

                    if 1 in model_classes:
                        positive_index = model_classes.index(1)
                        risk_probability = float(
                            probabilities[positive_index]
                        )
                    else:
                        risk_probability = float(prediction)
                else:
                    risk_probability = float(prediction)

                risk_probability = max(0.0, min(1.0, risk_probability))

                # Every other algorithm on the same input.
                all_preds = predict_all(input_scaled)

                shap_info = None
                if shap is not None:
                    try:
                        with st.spinner("Calculating SHAP feature contributions..."):
                            shap_info = compute_shap(values, risk_probability)
                    except Exception as shap_error:
                        shap_info = {"error": str(shap_error)}

                timestamp = datetime.now().strftime("%d %b %Y, %H:%M:%S")

                st.session_state["heartai_last_prediction"] = {
                    "prediction": prediction,
                    "probability": risk_probability,
                    "prob_by_class": prob_by_class,
                    "inputs": dict(zip(FEATURES, values)),
                    "model_name": MODEL_NAME,
                    "patient_name": patient_name.strip(),
                    "all_models": all_preds,
                    "shap": shap_info,
                    "time": timestamp,
                }

                history = st.session_state.setdefault("heartai_history", [])
                history.append({
                    "Time": timestamp,
                    "Patient": patient_name.strip() or "Not provided",
                    **{
                        f"{FEATURE_LABELS[i]} ({FEATURE_UNITS[i]})": values[i]
                        for i in range(len(FEATURES))
                    },
                    "Final model": MODEL_NAME,
                    "Predicted class": prediction,
                    "Class 1 probability": (
                        f"{risk_probability * 100:.1f}%"
                        if prob_by_class is not None else "n/a"
                    ),
                })

            except Exception as exc:
                callout(str(exc), "error", "Prediction failed")
                st.stop()

    # -----------------------------------------------------
    # DISPLAY RESULT
    # -----------------------------------------------------

    result = st.session_state.get("heartai_last_prediction")

    if result is not None:
        render_result(result)
    else:
        callout(
            "Set the parameters above and run the analysis. The final result, "
            "all-algorithm comparison and SHAP explanation appear here.",
            "info"
        )


# =========================================================
# ANALYTICS PAGE
# =========================================================

def confusion_figure(cm):
    z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    peak = max(max(row) for row in z) or 1

    fig = go.Figure(go.Heatmap(
        z=z,
        x=["Predicted 0", "Predicted 1"],
        y=["Actual 0", "Actual 1"],
        colorscale=[[0, "#F1F5F9"], [1, BLUE]],
        showscale=False,
        hoverinfo="skip"
    ))
    for r, row_label in enumerate(["Actual 0", "Actual 1"]):
        for c, col_label in enumerate(["Predicted 0", "Predicted 1"]):
            value = z[r][c]
            fig.add_annotation(
                x=col_label, y=row_label, text=f"<b>{value}</b>",
                showarrow=False,
                font=dict(
                    size=20,
                    color="#FFFFFF" if value > peak / 2 else INK
                )
            )
    style_figure(fig, 340, "Confusion matrix (held-out test set)")
    fig.update_yaxes(autorange="reversed")
    return fig


def roc_figure(roc, auc):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=roc["fpr"], y=roc["tpr"], mode="lines",
        name=f"Model (AUC = {auc:.4f})" if auc is not None else "Model",
        line=dict(color=BLUE, width=3)
    ))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines", name="Chance level",
        line=dict(color="#64748B", width=1.5, dash="dash")
    ))
    style_figure(fig, 340, "ROC curve (held-out test set)")
    fig.update_layout(
        legend=dict(
            orientation="h", yanchor="bottom", y=0.02,
            xanchor="right", x=0.98,
            font=dict(color="#1E293B", size=12),
            bgcolor="rgba(255,255,255,0.85)"
        )
    )
    fig.update_xaxes(title_text="False positive rate", range=[0, 1])
    fig.update_yaxes(title_text="True positive rate", range=[0, 1.02])
    return fig


def class_stats_row(label, tp, tn, fp, fn):
    return [
        f"Class {label}",
        f"{tp + fn:,}",
        str(tp), str(tn), str(fp), str(fn),
        fmt_num(safe_div(tp, tp + fp)),
        fmt_num(safe_div(tp, tp + fn)),
        fmt_num(safe_div(tn, tn + fp)),
        fmt_num(safe_div(tn, tn + fn)),
        fmt_num(safe_div(2 * tp, 2 * tp + fp + fn)),
    ]


def render_performance_tab(analysis):

    if analysis["status"] == "missing":
        callout(DATA_MISSING_MESSAGE, "warning")
        return
    if analysis["status"] != "ok":
        callout(analysis["message"], "warning", "Analysis unavailable")
        return

    evaluation = analysis["eval"]

    if evaluation["status"] != "verified":
        callout(evaluation["message"], "warning", "Performance metrics not shown")
        return

    callout(
        f"The best model ({MODEL_NAME}) was evaluated on the held-out test "
        f"split (test_size = {TEST_SIZE}, random_state = {RANDOM_STATE}, "
        f"n = {evaluation['n_test']:,}; training n = {evaluation['n_train']:,}). "
        f"The split was verified: its training statistics match the "
        f"statistics stored in the saved scaler.",
        "success",
        "Verified evaluation"
    )

    m = evaluation["metrics"]
    cards = [
        ("Accuracy", fmt_num(m["accuracy"])),
        ("Precision", fmt_num(m["precision"])),
        ("Recall (sensitivity)", fmt_num(m["recall"])),
        ("Specificity", fmt_num(m["specificity"])),
        ("F1-score", fmt_num(m["f1"])),
        ("ROC-AUC", fmt_num(m["auc"])),
        ("Matthews corr. coef.", fmt_num(m["mcc"])),
        ("Negative predictive value", fmt_num(m["npv"])),
    ]

    for start in (0, 4):
        columns = st.columns(4)
        for col, (label, value) in zip(columns, cards[start:start + 4]):
            with col:
                if value == "n/a":
                    kpi(label, "Unavailable", "Cannot be computed for this model", "na")
                else:
                    kpi(label, value, "Held-out test set")

    section_head("Confusion matrix and ROC curve")
    left, right = st.columns(2)
    with left:
        show_chart(confusion_figure(evaluation["confusion"]))
    with right:
        if evaluation["roc"] is not None:
            show_chart(roc_figure(evaluation["roc"], m["auc"]))
        else:
            callout(
                "This model does not provide class probabilities, so a ROC "
                "curve cannot be drawn.",
                "info",
                "ROC curve unavailable"
            )

    section_head(
        "Per-class statistics",
        "Each class is treated in turn as the positive class."
    )
    cm = evaluation["confusion"]
    html_table(
        ["Class", "Support", "TP", "TN", "FP", "FN",
         "Precision", "Recall", "Specificity", "NPV", "F1"],
        [
            class_stats_row(0, cm["tn"], cm["tp"], cm["fn"], cm["fp"]),
            class_stats_row(1, cm["tp"], cm["tn"], cm["fp"], cm["fn"]),
        ],
        numeric_columns=tuple(range(1, 11))
    )
    st.caption(
        "Metrics describe this model on this dataset's held-out test split. "
        "They are not a guarantee of clinical performance on other populations."
    )


def render_dataset_tab(analysis):

    if analysis["status"] == "missing":
        callout(DATA_MISSING_MESSAGE, "warning")
        return
    if analysis["status"] != "ok":
        callout(analysis["message"], "warning", "Analysis unavailable")
        return

    X = analysis["X"]
    y = analysis["y"]
    label_map = (
        dict(zip(X.columns, FEATURE_LABELS))
        if len(X.columns) == len(FEATURE_LABELS) else {c: c for c in X.columns}
    )

    positives = int((y == 1).sum())
    negatives = int((y == 0).sum())

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi("Records", f"{len(X):,}", "Rows in dataset/heart.csv")
    with c2:
        kpi("Model features", str(X.shape[1]), "Columns used by the model")
    with c3:
        kpi("Class 1 (heart disease)", f"{positives:,}", f"{positives / len(y) * 100:.1f}% of records")
    with c4:
        kpi("Class 0", f"{negatives:,}", f"{negatives / len(y) * 100:.1f}% of records")

    section_head(
        "Class distribution and feature distribution",
        "Computed from the full dataset file."
    )
    left, right = st.columns(2)

    with left:
        fig = go.Figure(go.Bar(
            x=["Class 0", "Class 1"],
            y=[negatives, positives],
            marker_color=[TEAL, RED],
            text=[f"{negatives:,}", f"{positives:,}"],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(color="#1E293B", size=13)
        ))
        style_figure(fig, 340, "Class distribution")
        fig.update_yaxes(title_text="Records")
        show_chart(fig)

    with right:
        selected = st.selectbox(
            "Feature",
            list(X.columns),
            format_func=lambda c: label_map.get(c, c)
        )
        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=X.loc[y == 0, selected], name="Class 0",
            marker_color=TEAL, opacity=0.7
        ))
        fig.add_trace(go.Histogram(
            x=X.loc[y == 1, selected], name="Class 1",
            marker_color=RED, opacity=0.7
        ))
        style_figure(fig, 290, f"{label_map.get(selected, selected)} by class")
        fig.update_layout(
            barmode="overlay",
            legend=dict(
                orientation="h", yanchor="bottom", y=1.0,
                xanchor="right", x=1.0,
                font=dict(color="#1E293B", size=12)
            )
        )
        fig.update_xaxes(title_text=label_map.get(selected, selected))
        fig.update_yaxes(title_text="Records")
        show_chart(fig)

    section_head("Correlation matrix", "Pearson correlation between the model features and the target.")
    corr_frame = X.copy()
    corr_frame[TARGET_COLUMN] = y
    corr = corr_frame.corr()
    names = [label_map.get(c, c) for c in X.columns] + ["Heart disease"]

    fig = go.Figure(go.Heatmap(
        z=corr.values, x=names, y=names,
        zmin=-1, zmax=1, colorscale="RdBu_r", reversescale=False,
        colorbar=dict(tickfont=dict(color="#334155")),
        hoverinfo="skip"
    ))
    for r in range(len(names)):
        for c in range(len(names)):
            value = corr.values[r][c]
            fig.add_annotation(
                x=names[c], y=names[r], text=f"{value:.2f}",
                showarrow=False,
                font=dict(size=12, color="#FFFFFF" if abs(value) > 0.6 else INK)
            )
    style_figure(fig, 440, None)
    fig.update_yaxes(autorange="reversed")
    show_chart(fig)

    section_head("Summary statistics")
    summary = X.describe().T
    rows = [
        [
            label_map.get(name, name),
            f"{int(row['count']):,}",
            f"{row['mean']:.2f}", f"{row['std']:.2f}",
            f"{row['min']:.2f}", f"{row['25%']:.2f}",
            f"{row['50%']:.2f}", f"{row['75%']:.2f}", f"{row['max']:.2f}",
        ]
        for name, row in summary.iterrows()
    ]
    html_table(
        ["Feature", "Count", "Mean", "Std. dev.", "Min", "25%", "Median", "75%", "Max"],
        rows,
        numeric_columns=tuple(range(1, 9))
    )


def render_model_card_tab():

    if model is None or scaler is None:
        callout("The model or scaler could not be loaded.", "error")
        return

    stats = scaler_statistics()
    n_in = getattr(model, "n_features_in_", None)
    classes = getattr(model, "classes_", None)

    def modified(path):
        try:
            return datetime.fromtimestamp(path.stat().st_mtime).strftime("%d %b %Y, %H:%M")
        except OSError:
            return "n/a"

    rows = [
        ["Selected algorithm", MODEL_NAME or "n/a"],
        ["Model class", type(model).__name__],
        ["Python module", type(model).__module__],
        ["Classes", ", ".join(str(c) for c in classes) if classes is not None else "n/a"],
        ["Input features", str(int(n_in)) if n_in is not None else str(len(FEATURES))],
        ["Feature order", ", ".join(get_input_columns())],
        ["Scaler type", type(scaler).__name__],
        [
            "Samples seen by scaler",
            f"{stats['samples']:,}" if stats and stats["samples"] is not None else "n/a"
        ],
        ["Model file updated", modified(MODEL_PATH)],
        ["Scaler file updated", modified(SCALER_PATH)],
    ]
    section_head("Model card", "Read from the saved model and scaler objects.")
    html_table(["Property", "Value"], rows)

    if stats is not None:
        section_head("Training-data statistics", "Stored inside the saved scaler (computed on the training split).")
        html_table(
            ["Feature", "Mean", "Std. dev."],
            [
                [FEATURE_LABELS[i], f"{stats['mean'][i]:.4f}", f"{stats['scale'][i]:.4f}"]
                for i in range(len(FEATURES))
            ],
            numeric_columns=(1, 2)
        )

    importance = None
    importance_note = ""
    if hasattr(model, "feature_importances_"):
        importance = np.asarray(model.feature_importances_, dtype=float)
        importance_note = "Model attribute: feature_importances_"
    elif hasattr(model, "coef_"):
        importance = np.abs(np.asarray(model.coef_, dtype=float)).ravel()
        importance_note = "Model attribute: absolute value of coef_ (on standardised inputs)"

    if importance is not None and len(importance) == len(FEATURES):
        section_head("Model-internal feature importance", importance_note)
        order = np.argsort(importance)
        fig = go.Figure(go.Bar(
            x=[float(importance[i]) for i in order],
            y=[FEATURE_LABELS[i] for i in order],
            orientation="h",
            marker_color=BLUE,
            text=[f"{importance[i]:.3f}" for i in order],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(color="#1E293B", size=12)
        ))
        style_figure(fig, 300, None)
        fig.update_xaxes(title_text="Importance", range=[0, float(importance.max()) * 1.2])
        show_chart(fig)
        st.caption(
            "Importance describes how the model uses each feature internally. "
            "It does not indicate medical causation."
        )

    try:
        params = model.get_params()
    except Exception:
        params = None

    if params:
        with st.expander("Model hyper-parameters"):
            html_table(
                ["Parameter", "Value"],
                [[k, str(v)] for k, v in sorted(params.items())]
            )


def render_history_tab():

    history = st.session_state.get("heartai_history", [])

    if not history:
        callout(
            "No predictions have been made in this session yet. Records "
            "appear here after you run an analysis on the Prediction page.",
            "info",
            "No session records"
        )
        return

    frame = pd.DataFrame(history)
    html_table(
        list(frame.columns),
        frame.astype(str).values.tolist()
    )
    st.caption(
        "These are the predictions actually made in this browser session. "
        "They are not stored permanently."
    )
    st.download_button(
        "Download session history (CSV)",
        frame.to_csv(index=False),
        file_name="heartai_session_history.csv",
        mime="text/csv"
    )


def page_analytics():

    page_header(
        "Model Analytics",
        "Algorithm comparison, verified performance of the best model, "
        "dataset statistics and model card. Every value is computed from your "
        "saved models, scaler or dataset; anything that cannot be verified is "
        "marked unavailable."
    )

    tab_cmp, tab_perf, tab_data, tab_model, tab_history = st.tabs([
        "Algorithm comparison", "Best model performance",
        "Dataset", "Model card", "Session history"
    ])

    analysis = get_analysis()

    with tab_cmp:
        render_comparison(show_metric_chart=True)

    with tab_perf:
        if analysis["status"] == "no_model":
            callout(analysis["message"], "error")
        else:
            render_performance_tab(analysis)

    with tab_data:
        if analysis["status"] == "no_model":
            callout(analysis["message"], "error")
        else:
            render_dataset_tab(analysis)

    with tab_model:
        render_model_card_tab()

    with tab_history:
        render_history_tab()

    disclaimer()


# =========================================================
# AI ASSISTANT PAGE
# =========================================================

def page_assistant():

    page_header(
        "HeartAI Health Assistant",
        "Ask general questions about heart health, nutrition, exercise, "
        "and cardiovascular risk factors. The assistant provides general "
        "educational information and cannot diagnose or treat medical "
        "conditions."
    )

    gemini_api_key = get_secret("GEMINI_API_KEY")
    gemini_model = get_secret("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL

    if not gemini_api_key:

        callout(
            "Add GEMINI_API_KEY to .streamlit/secrets.toml to enable the "
            "assistant.",
            "warning",
            "Gemini API key is not configured"
        )

        render('<div class="codeblock">GEMINI_API_KEY = "YOUR_API_KEY_HERE"</div>')

    elif genai is None:

        callout(
            "Install it using: pip install google-genai",
            "error",
            "The Google GenAI package is not installed"
        )

    if "heartai_chat_history" not in st.session_state:
        st.session_state["heartai_chat_history"] = []

    history_col1, history_col2 = st.columns([5, 2])

    with history_col2:
        if st.button("Clear Chat"):
            st.session_state["heartai_chat_history"] = []
            st.rerun()

    for message in st.session_state["heartai_chat_history"]:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    emergency_keywords = [
        "heart attack",
        "दिल का दौरा",
        "हार्ट अटैक",
        "सीने में दर्द",
        "सीने में तेज दर्द",
        "सांस नहीं",
        "साँस नहीं",
        "cardiac arrest",
        "severe chest pain",
        "chest pain right now",
        "chest pain now",
        "can't breathe",
        "cannot breathe",
        "difficulty breathing",
        "severe shortness of breath",
        "fainting and chest pain"
    ]

    def get_gemini_response(question):

        question_lower = question.lower().strip()

        if not question_lower:
            return "Please enter a question."

        if any(keyword in question_lower for keyword in emergency_keywords):
            return (
                "⚠️ **This may be a medical emergency.** "
                "If you are experiencing severe or new chest pain, "
                "severe breathing difficulty, fainting, or symptoms "
                "that may indicate a cardiac emergency, seek emergency "
                "medical care immediately (112 in India). HeartAI cannot "
                "diagnose or treat emergencies."
            )

        last = st.session_state.get("heartai_last_prediction")
        context = ""
        if last is not None:
            entered = ", ".join(
                f"{FEATURE_LABELS[i]} {last['inputs'][FEATURES[i]]:g} {FEATURE_UNITS[i]}"
                for i in range(len(FEATURES))
            )
            probability_text = (
                f"{last['probability'] * 100:.1f}%"
                if last.get("prob_by_class") is not None else "not available"
            )
            context = (
                "\nThe user ran the project's model in this session. "
                f"Entered values: {entered}. "
                f"Final model: {last.get('model_name')}. "
                f"Predicted class: {last['prediction']}. "
                f"Class 1 probability: {probability_text} (not verified as "
                "calibrated). Use this only if the user asks about their "
                "result, and never present it as a diagnosis.\n"
            )

        prompt = f"""
You are HeartAI, an educational assistant inside a student
heart-disease prediction project.

Answer clearly and naturally. Focus on:
- Heart and cardiovascular health
- Nutrition and exercise
- Lifestyle and risk factors
- General health education
- Understanding this project's screening output

Safety rules:
- Do not diagnose diseases.
- Do not replace a doctor.
- Do not prescribe medication or change medication doses.
- For serious symptoms, recommend professional medical evaluation.
- For emergency symptoms, advise immediate emergency care.
- Use simple language.
- {i18n.reply_rule()}
- Answer the user's question directly.
- If the question is unrelated to health, politely explain
  that HeartAI focuses on health education.
{context}
User question:
{question}
"""

        try:
            client = get_gemini_client(gemini_api_key)

            response = client.models.generate_content(
                model=gemini_model,
                contents=prompt
            )

            response_text = getattr(response, "text", None)

            if response_text:
                return response_text.strip()

            return (
                "I couldn't generate a response. "
                "Please try asking in a different way."
            )

        except Exception as exc:

            return (
                "Gemini is temporarily unavailable. "
                "Check your API key, internet connection, "
                "and selected model. "
                f"Technical details: {exc}"
            )

    question = st.chat_input("Ask HeartAI about heart health...")

    if question:

        st.session_state["heartai_chat_history"].append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            if not gemini_api_key or genai is None:

                answer = (
                    "The AI assistant is not configured yet. "
                    "Please add your Gemini API key and install "
                    "the Google GenAI package."
                )

            else:

                with st.spinner("HeartAI is thinking..."):
                    answer = get_gemini_response(question)

            st.markdown(answer)

        st.session_state["heartai_chat_history"].append({
            "role": "assistant",
            "content": answer
        })


# =========================================================
# PROJECT TEAM PAGE
# =========================================================

def page_team():

    page_header(
        "Project Team",
        "HeartAI is an academic project combining machine learning, data "
        "visualisation, and generative AI for health awareness. "
        "CSJM University, Kanpur."
    )

    section_head("Developed by", "Team members who designed, built, and tested the platform.")

    team_col1, team_col2 = st.columns(2)

    team_members = [
        ("Prem Sharma", "320", "Development & Design"),
        ("Krishna Kumar Verma", "290", "Development & Testing")
    ]

    for col, (name, roll, role) in zip(
        [team_col1, team_col2],
        team_members
    ):

        with col:

            initials = "".join(
                word[0] for word in name.split()[:2]
            ).upper()

            render(f"""
            <div class="team-card">
                <div class="avatar">{esc(initials)}</div>
                <div class="team-name">{esc(name)}</div>
                <div class="team-roll">Roll No. {esc(roll)}</div>
                <div class="team-role">{esc(role)}</div>
            </div>
            """)

    section_head("Project guide")

    render("""
    <div class="team-card" style="text-align:left;">
        <div class="team-name">Pragya Tripathi Ma'am</div>
        <div class="team-role">Faculty Guide, CSJM University, Kanpur</div>
    </div>
    """)

    disclaimer(
        "HeartAI is an academic project developed for learning and "
        "demonstration. It is not a certified medical device and should "
        "not replace professional medical advice."
    )


# =========================================================
# HOW IT WAS TESTED PAGE
# =========================================================

def page_testing():

    page_header(
        "How It Was Tested",
        "How the nine algorithms were compared and checked: k-fold "
        "cross-validation, data-leakage checks, precision-recall curves and "
        "model-loading status. Every value on this page is read from "
        "models/model_comparison.json, which train_model.py writes."
    )

    if not COMPARISON:
        callout(
            "Run 'python train_model.py' to train all algorithms and create "
            "models/model_comparison.json.",
            "warning",
            "No test results yet"
        )
        disclaimer()
        return

    results = COMPARISON["results"]
    ranked = ranked_results()
    checks = COMPARISON.get("data_checks")
    folds = COMPARISON.get("cv_folds")
    use_cv = cv_available()
    n_train = COMPARISON.get("n_train")
    n_test = COMPARISON.get("n_test")
    total = (n_train + n_test) if (n_train is not None and n_test is not None) else None

    # ---------------- 1. protocol ----------------
    section_head("1. Testing protocol", "The same steps were applied to every algorithm.")
    html_table(
        ["Step", "Detail"],
        [
            ["Records used", fmt_count(total)],
            [
                "Train / test split",
                f"{fmt_count(n_train)} / {fmt_count(n_test)} "
                f"(test size {COMPARISON.get('test_size', 'n/a')}, "
                f"random_state {COMPARISON.get('random_state', 'n/a')})"
            ],
            ["Scaling", "StandardScaler fitted on the training split only"],
            [
                "Cross-validation",
                f"Stratified {folds}-fold on the training split; the scaler is "
                "re-fitted inside every fold"
                if use_cv else
                "Not available. Re-run train_model.py (new version)."
            ],
            [
                "Ranking rule",
                "Mean cross-validated accuracy; test accuracy, F1 and ROC-AUC "
                "only break ties"
                if use_cv else
                "Test accuracy; F1 and ROC-AUC break ties"
            ],
            [
                "Test split",
                "Used once to report final metrics. It does not choose between "
                "algorithms whose cross-validation scores differ."
            ],
            ["Trained at", str(COMPARISON.get("trained_at", "n/a"))],
        ]
    )

    # ---------------- 2. k-fold ----------------
    section_head(
        "2. K-fold cross-validation",
        "Shows whether an algorithm is good in general or only on one lucky split."
    )
    if use_cv:
        callout(
            "The training data is divided into k parts (folds). Each "
            "algorithm is trained on k-1 folds and validated on the remaining "
            "fold, and this is repeated k times. The mean is the typical "
            "accuracy; the standard deviation shows how much it changes from "
            "fold to fold. A small standard deviation means the result does "
            "not depend on one particular split.",
            "info",
            "How k-fold cross-validation works"
        )
        show_chart(cv_figure())

        n_folds = len(results[0]["cv_scores"])
        html_table(
            ["Algorithm"] + [f"Fold {i + 1}" for i in range(n_folds)]
            + ["Mean", "Std. dev. (points)"],
            [
                [r["model"]]
                + [fmt_pct(s, 2) for s in r["cv_scores"]]
                + [fmt_pct(r["cv_mean"], 2), f"{r['cv_std'] * 100:.2f}"]
                for r in ranked
            ],
            numeric_columns=tuple(range(1, n_folds + 3))
        )

        if len(ranked) > 1:
            top, second = ranked[0], ranked[1]
            gap = (top["cv_mean"] - second["cv_mean"]) * 100
            spread = max(top["cv_std"], second["cv_std"]) * 100
            if gap < spread:
                callout(
                    f"The top two algorithms ({top['model']} and "
                    f"{second['model']}) differ by {gap:.2f} percentage points, "
                    f"which is smaller than the fold-to-fold spread "
                    f"({spread:.2f} points). Treat them as practically tied; "
                    "the ranking between them could change on another split.",
                    "warning",
                    "Close result"
                )
            else:
                callout(
                    f"The top algorithm ({top['model']}) leads the runner-up "
                    f"({second['model']}) by {gap:.2f} percentage points, which "
                    f"is larger than the fold-to-fold spread ({spread:.2f} "
                    "points), so the lead is unlikely to be luck of the split.",
                    "success",
                    "Clear lead"
                )
    else:
        callout(
            "This comparison file has no cross-validation scores. Re-run "
            "'python train_model.py' (new version) to compute them.",
            "warning",
            "Cross-validation not available"
        )

    # ---------------- 3. data checks ----------------
    section_head(
        "3. Data quality and leakage checks",
        "Checks whether test accuracy could be inflated by repeated records."
    )
    if checks:
        pct = checks["test_rows_identical_to_train_pct"] * 100
        identical = checks["test_rows_identical_to_train"]
        counts = checks.get("class_counts", {})

        def class_text(group):
            data = counts.get(group, {})
            tot = sum(data.values()) or 1
            return ", ".join(
                f"class {k}: {v:,} ({v / tot * 100:.1f}%)"
                for k, v in sorted(data.items())
            ) or "n/a"

        html_table(
            ["Check", "Result"],
            [
                ["Records in dataset", fmt_count(checks["n_records"])],
                ["Duplicate input rows (all five inputs equal)",
                 fmt_count(checks["duplicate_input_rows"])],
                ["Groups with identical inputs but different outcome",
                 fmt_count(checks["label_conflict_groups"])],
                ["Test rows identical to a training row",
                 f"{fmt_count(identical)} ({pct:.2f}%)"],
                ["Class balance (training split)", class_text("train")],
                ["Class balance (test split)", class_text("test")],
            ]
        )

        if identical == 0:
            callout(
                "No test row has exactly the same five input values as a "
                "training row, so the test accuracy is not inflated by "
                "repeated records.",
                "success",
                "No leakage found"
            )
        else:
            callout(
                f"{fmt_count(identical)} test rows ({pct:.2f}%) have exactly "
                "the same five inputs as a training row. A model can score "
                "such rows by remembering them, so the test accuracy may be "
                "slightly optimistic. The table below repeats the accuracy "
                "using only test rows whose inputs were never seen in training.",
                "warning",
                "Possible leakage"
            )
            unseen_rows = [
                [
                    r["model"], fmt_pct(r["accuracy"], 2),
                    fmt_pct(r.get("accuracy_unseen_inputs"), 2),
                    (f"{(r['accuracy_unseen_inputs'] - r['accuracy']) * 100:+.2f}"
                     if r.get("accuracy_unseen_inputs") is not None else "n/a")
                ]
                for r in ranked
            ]
            html_table(
                ["Algorithm", "Test accuracy (all rows)",
                 f"Accuracy on unseen inputs (n = {fmt_count(checks.get('test_rows_unseen'))})",
                 "Change (points)"],
                unseen_rows, numeric_columns=(1, 2, 3)
            )

        if checks["label_conflict_groups"] > 0:
            callout(
                f"{fmt_count(checks['label_conflict_groups'])} groups of "
                "records have identical inputs but different outcomes. No "
                "model can classify both correctly, which points to label "
                "noise or to features that do not capture everything that "
                "matters.",
                "info",
                "Conflicting labels"
            )
    else:
        callout(
            "This comparison file has no data checks. Re-run "
            "'python train_model.py' (new version) to compute them.",
            "warning",
            "Data checks not available"
        )

    # ---------------- 4. precision-recall ----------------
    section_head(
        "4. Precision-recall curves",
        "How well each algorithm finds sick patients without raising false alarms."
    )
    pr_fig = pr_figure()
    if pr_fig is not None:
        show_chart(pr_fig)
        st.caption(
            "Precision is the share of predicted-positive cases that are truly "
            "positive; recall is the share of truly positive cases that are "
            "found. AP (average precision) summarises each curve, and higher "
            "is better. The dashed line is a classifier that guesses at the "
            "dataset's positive rate."
        )
    else:
        callout(
            "This comparison file has no precision-recall data. Re-run "
            "'python train_model.py' (new version) to compute it.",
            "warning",
            "Precision-recall curves not available"
        )

    # ---------------- 5. model loading ----------------
    section_head(
        "5. Model loading status",
        "Whether every trained algorithm could be loaded on this server."
    )
    failed = {f["model"]: f["reason"] for f in MODEL_LOAD_FAILURES}
    html_table(
        ["Algorithm", "Status", "Detail"],
        [
            [
                r["model"],
                chip("Loaded", "ok") if r["model"] in ALL_MODELS
                else chip("Not loaded", "bad"),
                r["file"] if r["model"] in ALL_MODELS
                else failed.get(r["model"], "Unknown reason")
            ]
            for r in results
        ]
    )
    render_load_failures()

    # ---------------- 6. limits ----------------
    section_head("6. Limits of this testing")
    callout(
        "All results come from one dataset and one random split seed. Every "
        "algorithm uses default hyper-parameters, no external or clinical "
        "validation was done, and probabilities are not calibrated. The "
        "numbers describe how the models behave on this dataset, not how they "
        "would perform on real patients.",
        "info",
        "Please read before relying on the numbers"
    )

    disclaimer()


# =========================================================
# ROUTER + FOOTER
# =========================================================

portal_header(page)

if page == "Dashboard":
    page_dashboard()
elif page == "Prediction":
    page_prediction()
elif page == "Analytics":
    page_analytics()
elif page == "How It Was Tested":
    page_testing()
elif page == "AI Assistant":
    page_assistant()
elif page == "Project Team":
    page_team()

render("""
<div class="footer">
    <div class="foot-title">HEARTAI · CARDIAC RISK ASSESSMENT PORTAL</div>
    <strong>Python</strong> · Streamlit · Scikit-learn · SHAP · Plotly · Gemini
    <div style="margin-top:8px;font-size:11.5px;">
        Academic project, CSJM University, Kanpur · AI output is informational and not a medical diagnosis.
    </div>
</div>
""")