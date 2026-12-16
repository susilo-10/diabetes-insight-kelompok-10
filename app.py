from __future__ import annotations

import io
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import classification_report, confusion_matrix

from ml_engine import (
    CLASS_COLORS,
    CLASS_NAMES,
    DATA_DICTIONARY,
    DATA_FILENAME,
    FEATURES,
    LABELS,
    TARGET,
    build_pca_profile,
    load_dataset,
    run_benchmark,
)

# -----------------------------------------------------------------------------
# APP CONFIGURATION
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Diabetes Insight | Kelompok 10",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

PALETTE = {
    "navy": "#171B3A",
    "ink": "#222744",
    "muted": "#7E849F",
    "line": "#E7EAF3",
    "paper": "#F4F6FC",
    "purple": "#6C5CE7",
    "cyan": "#29C5D2",
    "mint": "#20BFA5",
    "coral": "#F16B83",
    "amber": "#F4AE45",
}

MEMBERS = [
    ("Dwinov Jingles Arroyo Girsang", "241011402977", "DJ"),
    ("Muhammad Susilo", "241011400410", "MS"),
    ("Wigananda Pramudhita", "241011400416", "WP"),
]

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');
:root {
  --ink:#222744; --muted:#7E849F; --line:#E7EAF3; --paper:#F4F6FC;
  --navy:#171B3A; --purple:#6C5CE7; --cyan:#29C5D2;
  --mint:#20BFA5; --coral:#F16B83; --amber:#F4AE45;
}
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp {
  background:
    radial-gradient(circle at 92% 2%, rgba(108,92,231,.10), transparent 23%),
    radial-gradient(circle at 2% 46%, rgba(41,197,210,.07), transparent 21%),
    var(--paper);
  color:var(--ink);
}
.block-container { max-width:1510px; padding-top:1.35rem; padding-bottom:3rem; }
[data-testid="stHeader"] { background:rgba(244,246,252,.78); }
[data-testid="stSidebar"] {
  background:linear-gradient(165deg,#171B3A 0%,#242955 58%,#263C64 100%);
  border-right:1px solid rgba(255,255,255,.08);
}
[data-testid="stSidebar"] * { color:#F6F7FF; }
[data-testid="stSidebar"] hr { border-color:rgba(255,255,255,.14); }
[data-testid="stSidebar"] [data-testid="stRadio"] > label {
  color:#AEB7D9!important; font-size:.68rem; letter-spacing:1.7px;
  font-weight:800; text-transform:uppercase;
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] { gap:6px; }
[data-testid="stSidebar"] [data-testid="stRadio"] label {
  padding:10px 12px; border-radius:12px; border:1px solid transparent;
  transition:all .18s ease;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
  background:rgba(255,255,255,.085); border-color:rgba(255,255,255,.08);
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
  background:linear-gradient(100deg,rgba(108,92,231,.38),rgba(41,197,210,.15));
  border:1px solid rgba(156,163,255,.32);
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color:#AEB7D9; }
.sidebar-brand { display:flex; align-items:center; gap:12px; padding:8px 2px 17px; }
