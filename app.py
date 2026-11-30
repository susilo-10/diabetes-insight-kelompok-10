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
.sidebar-logo {
  width:49px; height:49px; border-radius:16px; display:flex;
  align-items:center; justify-content:center; font-size:25px;
  background:linear-gradient(135deg,#806AFF,#29C5D2);
  box-shadow:0 10px 28px rgba(80,91,255,.32);
}
.sidebar-name { font-family:'Space Grotesk',sans-serif; font-size:1.08rem; font-weight:700; line-height:1.1; }
.sidebar-tag { margin-top:5px; color:#AEB7D9; font-size:.61rem; font-weight:800; letter-spacing:1.45px; }
.sidebar-chip {
  padding:12px; border-radius:13px; background:rgba(255,255,255,.075);
  border:1px solid rgba(255,255,255,.095); font-size:.76rem;
  color:#E4E8FF; line-height:1.65;
}
.sidebar-status {
  display:inline-flex; align-items:center; gap:7px; margin-top:11px;
  padding:6px 10px; border-radius:20px; background:rgba(32,191,165,.13);
  color:#8AF0D4; border:1px solid rgba(96,224,192,.18);
  font-size:.67rem; font-weight:800; letter-spacing:.45px;
}
.topline { display:flex; align-items:center; justify-content:space-between; gap:10px; margin:0 0 15px; }
.eyebrow { font-size:.68rem; color:#858AA4; font-weight:800; letter-spacing:1.7px; text-transform:uppercase; }
.live-pill {
  padding:6px 11px; border-radius:20px; background:#E5FAF4; color:#0C997B;
  font-weight:800; font-size:.67rem; letter-spacing:.45px; border:1px solid #C7F0E3;
}
.hero {
  position:relative; overflow:hidden; border-radius:27px; padding:35px 38px;
  color:white; background:linear-gradient(112deg,#20234F 0%,#5147C7 54%,#12A9B9 120%);
  box-shadow:0 20px 50px rgba(57,58,139,.20); margin-bottom:22px;
}
.hero:before {
  content:''; position:absolute; width:390px; height:390px; right:-125px; top:-230px;
  border-radius:50%; border:1px solid rgba(255,255,255,.25);
  box-shadow:0 0 0 28px rgba(255,255,255,.045),0 0 0 62px rgba(255,255,255,.035),0 0 0 98px rgba(255,255,255,.025);
}
.hero:after {
  content:'✳'; position:absolute; right:8%; bottom:-47px; font-size:185px;
  color:rgba(255,255,255,.07); transform:rotate(-15deg);
}
.hero-kicker { color:#BDEFF5; font-weight:800; letter-spacing:2px; font-size:.67rem; text-transform:uppercase; }
.hero h1 {
  color:#fff!important; font-family:'Space Grotesk',sans-serif;
  font-size:clamp(2.05rem,4vw,3.25rem); line-height:1.07;
  margin:12px 0 13px; letter-spacing:-1.4px;
}
.hero p { color:#E8E9FF!important; max-width:780px; margin:0; font-size:.96rem; line-height:1.75; }
.hero-tags { display:flex; flex-wrap:wrap; gap:8px; margin-top:20px; }
.hero-tags span {
  padding:7px 11px; border:1px solid rgba(255,255,255,.22);
  background:rgba(255,255,255,.12); border-radius:30px;
  font-size:.66rem; font-weight:800; color:#F5F6FF; letter-spacing:.25px;
}
.page-title {
  font-family:'Space Grotesk',sans-serif; font-weight:700; font-size:1.9rem;
  color:#202541; margin:0; letter-spacing:-.65px;
}
.page-desc { color:#8187A0; font-size:.89rem; margin:5px 0 21px; line-height:1.6; }
.section-kicker {
  color:#7569E8; font-size:.66rem; font-weight:800; letter-spacing:1.7px;
  text-transform:uppercase; margin:8px 0 9px;
}
.metric-card {
  position:relative; overflow:hidden; background:#fff; border:1px solid #E8EAF3;
  border-radius:18px; padding:16px 17px 15px; min-height:119px;
  box-shadow:0 7px 22px rgba(37,43,91,.05);
}
.metric-card:after {
  content:''; position:absolute; width:82px; height:82px; border-radius:50%;
  right:-25px; top:-35px; background:var(--tint); opacity:.68;
}
.metric-top { display:flex; align-items:center; justify-content:space-between; position:relative; z-index:1; }
.metric-label { color:#8186A0; font-size:.73rem; font-weight:700; }
.metric-icon {
  width:32px; height:32px; border-radius:10px; display:flex;
  align-items:center; justify-content:center; color:var(--accent);
  background:var(--tint); font-size:1rem;
}
.metric-value {
  margin-top:9px; color:#25294B; font-family:'Space Grotesk',sans-serif;
  font-size:1.72rem; font-weight:700; position:relative; z-index:1;
  letter-spacing:-.6px;
}
.metric-foot { color:#9297AC; font-size:.67rem; margin-top:1px; position:relative; z-index:1; }
.surface-title { color:#292D51; font-family:'Space Grotesk',sans-serif; font-weight:700; font-size:1rem; margin-bottom:2px; }
.surface-sub { color:#9297AC; font-size:.74rem; margin-bottom:11px; line-height:1.5; }
.feature-tile {
  background:linear-gradient(150deg,#fff 0%,#F9F9FF 100%);
  border:1px solid #E8EAF3; border-radius:17px; padding:17px;
  min-height:132px; box-shadow:0 7px 20px rgba(37,43,91,.04);
}
.feature-icon { font-size:1.42rem; margin-bottom:10px; }
.feature-title { color:#30345B; font-weight:800; font-size:.88rem; margin-bottom:5px; }
.feature-copy { color:#8389A2; font-size:.75rem; line-height:1.6; }
.member-card {
  background:#fff; border:1px solid #E8EAF3; border-top:3px solid var(--accent);
  border-radius:15px; padding:15px; min-height:100px;
  box-shadow:0 6px 18px rgba(37,43,91,.04);
}
.member-avatar {
  width:35px; height:35px; border-radius:11px; display:flex; align-items:center;
  justify-content:center; font-size:.72rem; font-weight:900; color:white;
  background:var(--accent); margin-bottom:10px;
}
.member-name { font-size:.78rem; color:#34375D; font-weight:800; line-height:1.4; }
.member-nim { color:#9297AC; font-size:.69rem; margin-top:6px; }
.result-banner {
  padding:19px 21px; border-radius:18px; color:#fff;
  background:linear-gradient(105deg,#25245B,#675BFF 70%,#29BFCF);
  box-shadow:0 10px 25px rgba(103,91,255,.14);
}
.result-banner strong { font-family:'Space Grotesk',sans-serif; font-size:1.16rem; }
.result-banner span { display:block; color:#E8E8FF; font-size:.79rem; margin-top:5px; line-height:1.55; }
.insight-card {
  border:1px solid #E8EAF3; border-left:4px solid var(--accent); border-radius:14px;
  background:#fff; padding:13px 15px; min-height:94px;
}
.insight-title { font-size:.77rem; font-weight:800; color:#33385B; margin-bottom:5px; }
.insight-copy { color:#8389A2; font-size:.73rem; line-height:1.55; }
.pill {
  display:inline-block; border-radius:20px; padding:5px 9px; font-size:.64rem;
  font-weight:800; letter-spacing:.35px; background:#EFEDFF; color:#6559D5;
}
.footer {
  text-align:center; margin-top:38px; padding:19px 0 4px;
  border-top:1px solid #E5E7F1; color:#A0A4B8; font-size:.69rem; letter-spacing:.35px; line-height:1.8;
}
div[data-testid="stMetric"] {
  background:#fff; border:1px solid #E8EAF3; border-radius:15px;
  padding:13px 15px; box-shadow:0 6px 18px rgba(37,43,91,.04);
}
div[data-testid="stMetricLabel"] { color:#8186A0; font-weight:700; }
div[data-testid="stMetricValue"] { color:#25294B; font-family:'Space Grotesk',sans-serif; font-weight:700; }
div.stButton>button, div.stDownloadButton>button, div[data-testid="stFormSubmitButton"] button {
  border-radius:11px; min-height:2.65rem; font-weight:800; transition:all .18s ease;
}
div.stButton>button[kind="primary"], div[data-testid="stFormSubmitButton"] button[kind="primary"] {
  background:linear-gradient(100deg,#6C5CE7,#29BFCF); color:white; border:0;
  box-shadow:0 7px 17px rgba(103,91,255,.17);
}
div.stButton>button[kind="primary"]:hover, div[data-testid="stFormSubmitButton"] button[kind="primary"]:hover {
  filter:brightness(1.05); box-shadow:0 10px 22px rgba(103,91,255,.25);
}
.stTabs [data-baseweb="tab"] { font-weight:800; color:#858AA3; }
.stTabs [aria-selected="true"] { color:#675BFF!important; }
div[data-testid="stDataFrame"] { border-radius:13px; overflow:hidden; border:1px solid #E8EAF3; background:#fff; }
div[data-testid="stPlotlyChart"] { border-radius:16px; overflow:hidden; border:1px solid #E8EAF3; background:#fff; box-shadow:0 7px 22px rgba(37,43,91,.04); padding:6px 6px 2px; }
div[data-testid="stExpander"] { background:white; border:1px solid #E8EAF3; border-radius:13px; }
div[data-testid="stAlert"] { border-radius:12px; }
hr { border-color:#E7E9F2; }
@media (max-width: 760px) {
  .hero { padding:25px 22px; border-radius:21px; }
  .hero h1 { font-size:2rem; }
  .block-container { padding-left:1rem; padding-right:1rem; }
  .metric-value { font-size:1.5rem; }
}
</style>
""",
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# CACHED DATA + MODEL HELPERS
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner="Membaca dataset BRFSS 2021...")
def get_dataset() -> pd.DataFrame:
    return load_dataset()


@st.cache_data(show_spinner=False)
def get_pca_profile(sample_size: int) -> dict:
    return build_pca_profile(get_dataset(), sample_size=sample_size)


@st.cache_resource(show_spinner=False)
def get_benchmark(sample_size: int, knn_neighbors: int = 11) -> dict:
    return run_benchmark(
        get_dataset(),
        sample_size=sample_size,
        test_size=0.20,
        random_state=42,
        cv_folds=5,
        knn_neighbors=knn_neighbors,
    )


# -----------------------------------------------------------------------------
# UI HELPERS
# -----------------------------------------------------------------------------
def section_label(text: str) -> None:
    st.markdown(f'<div class="section-kicker">{text}</div>', unsafe_allow_html=True)


def page_heading(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="page-title">{title}</div><div class="page-desc">{subtitle}</div>',
        unsafe_allow_html=True,
    )


def surface_title(title: str, subtitle: str = "") -> None:
    st.markdown(
        f'<div class="surface-title">{title}</div><div class="surface-sub">{subtitle}</div>',
        unsafe_allow_html=True,
    )


def metric_tile(label: str, value: str, icon: str, accent: str, tint: str, foot: str = "") -> None:
    st.markdown(
        f'''<div class="metric-card" style="--accent:{accent};--tint:{tint};">
        <div class="metric-top"><div class="metric-label">{label}</div>
        <div class="metric-icon">{icon}</div></div>
        <div class="metric-value">{value}</div><div class="metric-foot">{foot}</div></div>''',
        unsafe_allow_html=True,
    )


def style_chart(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=16, r=16, t=48, b=18),
        font=dict(family="DM Sans, sans-serif", color="#626783", size=11),
        paper_bgcolor="rgba(255,255,255,0)",
        plot_bgcolor="rgba(255,255,255,0)",
        title=dict(font=dict(family="Space Grotesk, sans-serif", size=14, color="#30345B")),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor="#EEF0F7", zeroline=False)
    return fig


def show_chart(fig: go.Figure, height: int = 360) -> None:
    st.plotly_chart(style_chart(fig, height), use_container_width=True, config={"displayModeBar": False})


def target_summary(df: pd.DataFrame) -> pd.DataFrame:
    counts = df[TARGET].value_counts().reindex([0, 1, 2], fill_value=0)
    return pd.DataFrame({
        "Kategori": [CLASS_NAMES[i] for i in [0, 1, 2]],
        "Jumlah": [int(counts.loc[i]) for i in [0, 1, 2]],
        "Persentase": [float(counts.loc[i] / len(df) * 100) if len(df) else 0 for i in [0, 1, 2]],
    })


def build_eda_issues(df: pd.DataFrame) -> pd.DataFrame:
    """Create a data-driven interpretation of the 10 EDA issues from Pekan 4."""
    rows = []
    missing_total = int(df.isna().sum().sum())
    duplicate_count = int(df.duplicated().sum())
    outlier_details = []
    for col in ["BMI", "MentHlth", "PhysHlth"]:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        mask = (df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)
        outlier_details.append(f"{col}: {int(mask.sum()):,} ({mask.mean() * 100:.2f}%)")

    inspect_cols = ["GenHlth", "PhysHlth", "DiffWalk", "Education", "Income", "HighBP", "Age"]
    corr_abs = df[inspect_cols].corr(numeric_only=True).abs()
    upper = corr_abs.where(np.triu(np.ones(corr_abs.shape), k=1).astype(bool))
    pairs = upper.stack().sort_values(ascending=False)
    if not pairs.empty:
        top_pair = pairs.index[0]
        top_corr = float(pairs.iloc[0])
        corr_text = f"{top_pair[0]}–{top_pair[1]} = {top_corr:.3f}"
    else:
        corr_text = "Tidak tersedia"

    pearson = float(df["BMI"].corr(df[TARGET], method="pearson"))
    spearman = float(df["BMI"].corr(df[TARGET], method="spearman"))
    skew_vals = df[["BMI", "MentHlth", "PhysHlth"]].skew()
    target_pct = (df[TARGET].value_counts(normalize=True).reindex([0, 1, 2], fill_value=0) * 100)

    rows.extend([
        {
            "Isu": "M1 · Data leakage",
            "Temuan pada proyek": "Scaling dan PCA berpotensi membocorkan informasi bila di-fit sebelum train-test split.",
            "Keputusan analisis": "Split lebih dulu; scaler dan PCA berada di dalam Pipeline sehingga hanya di-fit pada data latih tiap fold.",
            "Status": "Dikendalikan",
        },
        {
            "Isu": "M2 · Missing value",
            "Temuan pada proyek": f"Total missing value: {missing_total:,}.",
            "Keputusan analisis": "Tidak dilakukan imputasi karena file yang dianalisis tidak memiliki nilai kosong. Periksa ulang bila sumber data berubah.",
            "Status": "Aman pada file ini" if missing_total == 0 else "Perlu ditinjau",
        },
        {
            "Isu": "M3 · Outlier screening",
            "Temuan pada proyek": "Kandidat IQR — " + "; ".join(outlier_details) + ".",
            "Keputusan analisis": "IQR dipakai untuk menandai nilai ekstrem, bukan menghapusnya secara otomatis.",
            "Status": "Ditinjau",
        },
        {
            "Isu": "M4 · True signal vs pencilan",
            "Temuan pada proyek": "Nilai BMI atau hari gangguan kesehatan yang tinggi dapat merepresentasikan jawaban survei yang valid.",
            "Keputusan analisis": "Pertahankan observasi; trimming memerlukan pemeriksaan konteks dan validasi domain.",
            "Status": "Dipertahankan",
        },
        {
            "Isu": "M5 · Multikolinearitas",
            "Temuan pada proyek": f"Korelasi absolut tertinggi pada subset inspeksi: {corr_text}.",
            "Keputusan analisis": "Pantau pasangan fitur yang redundan. Korelasi tinggi tidak otomatis berarti satu fitur harus dihapus.",
            "Status": "Dipantau",
        },
        {
            "Isu": "M6 · Pearson vs Spearman",
            "Temuan pada proyek": f"Korelasi BMI–target: Pearson {pearson:.3f}; Spearman {spearman:.3f}.",
            "Keputusan analisis": "Baca keduanya sebagai indikasi asosiasi; lengkapi dengan visualisasi dan jangan menyimpulkan kausalitas.",
            "Status": "Dibandingkan",
        },
        {
            "Isu": "M7 · Multimodalitas tersembunyi",
            "Temuan pada proyek": "Fitur kesehatan dapat memiliki sebaran yang tumpang tindih di antara tiga kelas target.",
            "Keputusan analisis": "Gunakan histogram/boxplot menurut kelas; jangan menganggap kelas terpisah sempurna.",
            "Status": "Dieksplorasi",
        },
        {
            "Isu": "M8 · Skewness & scaling",
            "Temuan pada proyek": f"Skewness — BMI {skew_vals['BMI']:.2f}; MentHlth {skew_vals['MentHlth']:.2f}; PhysHlth {skew_vals['PhysHlth']:.2f}.",
            "Keputusan analisis": "Scaling dipakai untuk LR/KNN. StandardScaler tidak menghilangkan skewness; fitur biner tidak ditransformasi hanya karena distribusinya timpang.",
            "Status": "Ditangani di Pipeline",
        },
        {
            "Isu": "M9 · Class imbalance",
            "Temuan pada proyek": f"Kelas 0 {target_pct.loc[0]:.2f}%; kelas 1 {target_pct.loc[1]:.2f}%; kelas 2 {target_pct.loc[2]:.2f}%.",
            "Keputusan analisis": "Laporkan Macro F1 dan Balanced Accuracy selain Accuracy. Kelas prediabetes perlu perhatian khusus.",
            "Status": "Isu utama",
        },
        {
            "Isu": "M10 · Identifier unik",
            "Temuan pada proyek": f"Tidak ada kolom ID responden; {duplicate_count:,} baris identik tercatat.",
            "Keputusan analisis": "Baris identik tidak otomatis dihapus karena belum tentu responden yang sama. Dataset dipertahankan.",
            "Status": "Dipertahankan",
        },
    ])
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# LOAD DATA
# -----------------------------------------------------------------------------
try:
    df = get_dataset()
except (FileNotFoundError, ValueError, pd.errors.ParserError) as error:
    st.error("Dataset belum dapat dimuat.")
    st.warning(str(error))
    st.code(
        "diabetes_insight_streamlit/\n"
        "├── app.py\n"
        "├── ml_engine.py\n"
        "├── requirements.txt\n"
        "└── data/\n"
        f"    └── {DATA_FILENAME}",
        language="text",
    )
    st.stop()

row_count = len(df)
feature_count = len(FEATURES)
missing_total = int(df.isna().sum().sum())
duplicate_total = int(df.duplicated().sum())
target_df = target_summary(df)
class_counts = df[TARGET].value_counts().reindex([0, 1, 2], fill_value=0)
class_percent = class_counts / max(row_count, 1) * 100


# -----------------------------------------------------------------------------
# SIDEBAR NAVIGATION
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
          <div class="sidebar-logo">🧬</div>
          <div>
            <div class="sidebar-name">Diabetes Insight</div>
            <div class="sidebar-tag">HEALTH ANALYTICS · GROUP 10</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()
    st.markdown(
        "<div style='color:#AEB7D9;font-size:.66rem;font-weight:800;letter-spacing:1.55px;margin:2px 0 8px;'>WORKSPACE MENU</div>",
        unsafe_allow_html=True,
    )
    page = st.radio(
        "Navigasi",
        [
            "🏠  Overview",
            "📊  Data Insights",
            "🧪  PCA Lab",
            "🤖  Model Arena",
            "🔎  Prediction Lab",
            "📘  Project Profile",
        ],
        label_visibility="collapsed",
        key="main_navigation",
    )
    st.divider()
    st.markdown(
        f"""
        <div class="sidebar-chip">
          <b style="color:#fff;">DATA SOURCE</b><br>
          Diabetes Health Indicators<br>
          <span style="color:#AEB7D9;">BRFSS 2021 · {row_count:,} rows · 22 columns</span>
          <div class="sidebar-status">● DATA CONNECTED</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")
    st.caption("Machine Learning Terapan · Kelompok 10")
    st.caption("Academic project · Not a medical diagnosis")

st.markdown(
    f"""
    <div class="topline">
      <div class="eyebrow">DIABETES HEALTH INDICATORS / BRFSS 2021</div>
      <div class="live-pill">● DATA LOADED &nbsp; {row_count:,} ROWS</div>
    </div>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# PAGE 1 — OVERVIEW
# -----------------------------------------------------------------------------
if page == "🏠  Overview":
    st.markdown(
        """
        <div class="hero">
          <div class="hero-kicker">WELCOME TO YOUR HEALTH DATA WORKSPACE</div>
          <h1>Explore the signals.<br>Understand the patterns.</h1>
          <p>
            Selamat datang di <b>Diabetes Insight</b> — dashboard interaktif untuk
            memahami indikator kesehatan pada dataset BRFSS 2021, menelusuri
            temuan Exploratory Data Analysis, mempelajari reduksi dimensi PCA,
            dan membandingkan pendekatan Machine Learning.
          </p>
          <div class="hero-tags">
            <span>✦ DATA EXPLORATION</span>
            <span>✦ PCA & FEATURE REDUCTION</span>
            <span>✦ MODEL COMPARISON</span>
            <span>✦ INTERACTIVE PREDICTION</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    section_label("DATA AT A GLANCE")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_tile("Total responden", f"{row_count:,}", "👥", PALETTE["purple"], "#EFEDFF", "Seluruh baris pada file CSV")
    with c2:
        metric_tile("Tidak diabetes", f"{int(class_counts.loc[0]):,}", "✦", PALETTE["mint"], "#E4FAF3", f"{class_percent.loc[0]:.2f}% dari data")
    with c3:
        metric_tile("Prediabetes", f"{int(class_counts.loc[1]):,}", "◈", PALETTE["amber"], "#FFF5E4", f"{class_percent.loc[1]:.2f}% · kelas minoritas")
    with c4:
        metric_tile("Diabetes", f"{int(class_counts.loc[2]):,}", "♥", PALETTE["coral"], "#FFEAF0", f"{class_percent.loc[2]:.2f}% dari data")

    st.write("")
    left, right = st.columns([1.18, 1])
    with left:
        surface_title("Population snapshot", "Jumlah responden pada setiap kategori Diabetes_012")
        fig = px.bar(
            target_df,
            x="Kategori",
            y="Jumlah",
            color="Kategori",
            color_discrete_map=CLASS_COLORS,
            text="Jumlah",
        )
        fig.update_traces(texttemplate="%{text:,.0f}", textposition="outside", cliponaxis=False, marker_line_width=0)
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Jumlah responden")
        show_chart(fig, 345)
    with right:
        surface_title("Target composition", "Proporsi tiga kelas pada kolom Diabetes_012")
        fig = go.Figure(data=[go.Pie(
            labels=target_df["Kategori"],
            values=target_df["Jumlah"],
            hole=0.68,
            sort=False,
            marker=dict(
                colors=[CLASS_COLORS[x] for x in target_df["Kategori"]],
                line=dict(color="#FFFFFF", width=4),
            ),
            textinfo="percent",
            textposition="outside",
        )])
        fig.add_annotation(
            text=f"{row_count:,}<br><span style='font-size:10px'>RESPONDEN</span>",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=20, color="#292D55", family="Space Grotesk"),
        )
        fig.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.10, x=0.5, xanchor="center"))
        show_chart(fig, 345)

    section_label("WHAT THE DATA TELLS US")
    insight_cols = st.columns(3)
    insights = [
        (
            "#F4AE45",
            "Class imbalance is real",
            f"Kelas prediabetes hanya {class_percent.loc[1]:.2f}% dari observasi. Accuracy saja tidak cukup untuk menilai model.",
        ),
        (
            "#29C5D2",
            "Data quality snapshot",
            f"Tidak ada missing value; {duplicate_total:,} baris identik tercatat dan dipertahankan sesuai keputusan notebook proyek.",
        ),
        (
            "#6C5CE7",
            "Model selection matters",
            "Eksperimen membandingkan Macro F1 dan Balanced Accuracy, bukan hanya mengejar angka accuracy tertinggi.",
        ),
    ]
    for col, (accent, title, copy) in zip(insight_cols, insights):
        with col:
            st.markdown(
                f'<div class="insight-card" style="--accent:{accent};"><div class="insight-title">{title}</div><div class="insight-copy">{copy}</div></div>',
                unsafe_allow_html=True,
            )

    section_label("EXPLORE YOUR WORKSPACE")
    f1, f2, f3 = st.columns(3)
    with f1:
        st.markdown('<div class="feature-tile"><div class="feature-icon">📊</div><div class="feature-title">Data Insights</div><div class="feature-copy">Audit kualitas data, telaah 10 isu kritis EDA, distribusi fitur, korelasi, dan data dictionary.</div></div>', unsafe_allow_html=True)
    with f2:
        st.markdown('<div class="feature-tile"><div class="feature-icon">🧪</div><div class="feature-title">PCA Lab</div><div class="feature-copy">Amati explained variance, jumlah komponen 90% dan 95%, serta proyeksi dua dimensi.</div></div>', unsafe_allow_html=True)
    with f3:
        st.markdown('<div class="feature-tile"><div class="feature-icon">🤖</div><div class="feature-title">Model Arena</div><div class="feature-copy">Bandingkan lima pendekatan dengan stratified 5-fold CV dan evaluasi holdout.</div></div>', unsafe_allow_html=True)

    section_label("THE TEAM BEHIND THE PROJECT")
    member_cols = st.columns(3)
    member_accents = [PALETTE["purple"], PALETTE["cyan"], PALETTE["coral"]]
    for col, (name, nim, initials), accent in zip(member_cols, MEMBERS, member_accents):
        with col:
            st.markdown(
                f'<div class="member-card" style="--accent:{accent};"><div class="member-avatar">{initials}</div><div class="member-name">{name}</div><div class="member-nim">NIM · {nim}</div></div>',
                unsafe_allow_html=True,
            )
    st.caption("Catatan: aplikasi ini dibuat untuk tujuan pembelajaran. Hasil klasifikasi bukan diagnosis medis atau alat skrining klinis tervalidasi.")


# -----------------------------------------------------------------------------
# PAGE 2 — DATA INSIGHTS
# -----------------------------------------------------------------------------
elif page == "📊  Data Insights":
    page_heading(
        "Data Insights",
        "Kenali kualitas dataset, distribusi indikator, korelasi, serta 10 masalah kritis EDA yang dibahas pada Pekan 4.",
    )
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        metric_tile("Total rows", f"{row_count:,}", "▦", PALETTE["purple"], "#EFEDFF", "Jumlah observasi")
    with m2:
        metric_tile("Input features", f"{feature_count}", "⌘", PALETTE["cyan"], "#E4FAFC", "Atribut prediktor")
    with m3:
        metric_tile("Missing values", f"{missing_total:,}", "◌", PALETTE["mint"], "#E4FAF3", "Nilai kosong")
    with m4:
        metric_tile("Identical rows", f"{duplicate_total:,}", "⧉", PALETTE["amber"], "#FFF5E4", "Dicatat, tidak dihapus")

    tab_quality, tab_issues, tab_explore, tab_dictionary = st.tabs([
        "◈  Quality & target",
        "⚠  10 critical EDA issues",
        "⌕  Feature explorer",
        "▤  Data dictionary",
    ])

    with tab_quality:
        st.write("")
        left, right = st.columns([1.1, 1])
        with left:
            surface_title("Class distribution", "Distribusi jumlah baris pada target Diabetes_012")
            fig = px.bar(
                target_df, x="Kategori", y="Jumlah", color="Kategori",
                color_discrete_map=CLASS_COLORS, text="Jumlah",
            )
            fig.update_traces(texttemplate="%{text:,.0f}", textposition="outside", cliponaxis=False)
            fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Jumlah observasi")
            show_chart(fig, 340)
        with right:
            surface_title("Dataset quality", "Pemeriksaan awal tanpa mengubah data sumber")
            quality = pd.DataFrame({
                "Jenis": ["Missing values", "Identical rows"],
                "Jumlah": [missing_total, duplicate_total],
            })
            fig = px.bar(
                quality, x="Jumlah", y="Jenis", orientation="h", text="Jumlah",
                color="Jenis", color_discrete_sequence=[PALETTE["cyan"], PALETTE["amber"]],
            )
            fig.update_traces(textposition="outside", cliponaxis=False)
            fig.update_layout(showlegend=False, xaxis_title="Jumlah", yaxis_title="")
            show_chart(fig, 340)

        st.info(
            f"**Keputusan cleaning proyek:** {missing_total:,} missing value ditemukan. "
            f"Sebanyak {duplicate_total:,} baris identik dicatat tetapi tidak dihapus otomatis, "
            "karena dataset tidak menyediakan ID responden untuk memastikan bahwa baris tersebut berasal dari orang yang sama."
        )
        section_label("TARGET DEFINITION")
        t1, t2, t3 = st.columns(3)
        t1.success("**0 · Tidak Diabetes**\n\nKategori target bernilai 0.")
        t2.warning("**1 · Prediabetes**\n\nKategori target bernilai 1.")
        t3.error("**2 · Diabetes**\n\nKategori target bernilai 2.")
        st.markdown("#### Ringkasan target")
        summary_display = target_df.copy()
        summary_display["Persentase"] = summary_display["Persentase"].map(lambda x: f"{x:.2f}%")
        st.dataframe(summary_display, use_container_width=True, hide_index=True)

    with tab_issues:
        st.write("")
        surface_title("EDA risk register", "Checklist 10 isu kritis dari materi Pekan 4 yang disesuaikan dengan dataset Diabetes_012")
        issues = build_eda_issues(df)
        for _, item in issues.iterrows():
            with st.expander(f"{item['Isu']}  ·  {item['Status']}", expanded=item["Isu"].startswith("M9")):
                st.markdown(f"**Temuan**\n\n{item['Temuan pada proyek']}")
                st.markdown(f"**Keputusan analisis**\n\n{item['Keputusan analisis']}")
        st.caption("Screening outlier tidak berarti nilai tersebut salah. Interpretasi mengikuti keputusan proyek: cek konteks sebelum membuang observasi.")

    with tab_explore:
        st.write("")
        selected_feature = st.selectbox(
            "Pilih indikator untuk dieksplorasi",
            FEATURES,
            format_func=lambda value: LABELS.get(value, value),
        )
        st.markdown(f"**{LABELS[selected_feature]}** · `{selected_feature}`")
        if selected_feature in ["BMI", "MentHlth", "PhysHlth"]:
            sample_plot = df[[selected_feature, TARGET]].sample(
                n=min(50_000, len(df)), random_state=42
            ).copy()
            sample_plot["Kategori"] = sample_plot[TARGET].map(CLASS_NAMES)
            fig = px.histogram(
                sample_plot,
                x=selected_feature,
                color="Kategori",
                color_discrete_map=CLASS_COLORS,
                histnorm="probability density",
                barmode="overlay",
                opacity=0.58,
                nbins=38,
            )
            fig.update_layout(
                xaxis_title=LABELS[selected_feature],
                yaxis_title="Kepadatan relatif",
                legend_title="Kategori target",
            )
            show_chart(fig, 430)
        else:
            composition = pd.crosstab(
                df[selected_feature], df[TARGET], normalize="index"
            ).reindex(columns=[0, 1, 2], fill_value=0).mul(100)
            composition.columns = [CLASS_NAMES[i] for i in [0, 1, 2]]
            composition.index.name = "Kode nilai"
            chart_df = composition.reset_index().melt(
                id_vars="Kode nilai", var_name="Kategori", value_name="Persentase"
            )
            fig = px.bar(
                chart_df,
                x="Kode nilai",
                y="Persentase",
                color="Kategori",
                color_discrete_map=CLASS_COLORS,
                barmode="stack",
            )
            fig.update_layout(
                xaxis_title="Kode nilai",
                yaxis_title="Komposisi target pada setiap kode (%)",
                legend_title="Kategori target",
            )
            show_chart(fig, 430)
        st.caption("Grafik menunjukkan distribusi atau komposisi label dalam data survei. Hubungan yang terlihat tidak membuktikan sebab-akibat.")

        with st.expander("Lihat tabel ringkasan indikator"):
            if selected_feature in ["BMI", "MentHlth", "PhysHlth"]:
                st.dataframe(
                    df.groupby(TARGET)[selected_feature].describe().round(2).rename(index=CLASS_NAMES),
                    use_container_width=True,
                )
            else:
                count_table = pd.crosstab(df[selected_feature], df[TARGET]).rename(columns=CLASS_NAMES)
                st.dataframe(count_table, use_container_width=True)

        st.markdown("#### Korelasi fitur terpilih")
        corr_features = ["BMI", "HighBP", "HighChol", "Age", "GenHlth", "PhysHlth", "DiffWalk", "Income", TARGET]
        corr_matrix = df[corr_features].corr(numeric_only=True)
        fig = px.imshow(
            corr_matrix,
            text_auto=".2f",
            color_continuous_scale=[[0, "#F16B83"], [0.5, "#F7F7FC"], [1, "#6C5CE7"]],
            zmin=-1,
            zmax=1,
            aspect="auto",
            labels={"color": "Korelasi"},
        )
        fig.update_layout(height=540, margin=dict(l=10, r=10, t=24, b=12))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        target_corr = corr_matrix[TARGET].drop(TARGET).sort_values(key=lambda s: s.abs(), ascending=False)
        st.markdown("**Korelasi absolut terkuat dengan target pada subset ini**")
        st.dataframe(
            target_corr.head(8).rename("Pearson correlation").to_frame().round(4),
            use_container_width=True,
        )

    with tab_dictionary:
        st.write("")
        surface_title("Dataset field guide", "22 kolom: satu target klasifikasi dan 21 fitur input")
        dictionary_df = pd.DataFrame(
            DATA_DICTIONARY,
            columns=["Nama fitur", "Tipe data", "Peran", "Keterangan"],
        )
        st.dataframe(dictionary_df, use_container_width=True, hide_index=True, height=650)
        st.download_button(
            "⬇️  Download data dictionary CSV",
            data=dictionary_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="data_dictionary_diabetes.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.caption("Kode Age, Education, dan Income ditampilkan sebagai kode ordinal dataset; jangan menafsirkannya sebagai besaran numerik kontinu.")

    st.divider()
    with st.expander("Pratinjau data mentah dan ekspor"):
        selected_classes = st.multiselect(
            "Filter kategori target",
            options=[0, 1, 2],
            default=[0, 1, 2],
            format_func=lambda value: f"{value} · {CLASS_NAMES[value]}",
        )
        row_limit = st.selectbox("Jumlah baris pratinjau", [25, 50, 100, 250, 500], index=2)
        filtered_df = df[df[TARGET].isin(selected_classes)] if selected_classes else df.iloc[0:0]
        st.caption(f"Menampilkan {min(row_limit, len(filtered_df)):,} dari {len(filtered_df):,} baris yang sesuai filter.")
        st.dataframe(filtered_df.head(row_limit), use_container_width=True, height=360, hide_index=True)
        st.download_button(
            "⬇️  Download dataset CSV",
            data=filtered_df.to_csv(index=False).encode("utf-8"),
            file_name="diabetes_012_health_indicators_BRFSS2021_filtered.csv",
            mime="text/csv",
            use_container_width=True,
        )


# -----------------------------------------------------------------------------
# PAGE 3 — PCA LAB
# -----------------------------------------------------------------------------
elif page == "🧪  PCA Lab":
    page_heading(
        "PCA Lab",
        "Pelajari bagaimana StandardScaler dan Principal Component Analysis merangkum 21 fitur tanpa mempelajari transformasi dari data uji.",
    )
    pca_sample = st.selectbox(
        "Ukuran kohort eksperimen PCA",
        [8_000, 12_000, 15_000],
        index=2,
        format_func=lambda value: f"{value:,} baris (stratified sample)",
    )
    with st.spinner("Menghitung profil PCA dari data latih..."):
        try:
            pca_info = get_pca_profile(int(pca_sample))
        except Exception as error:
            st.error(f"Profil PCA gagal dihitung: {error}")
            st.stop()

    p1, p2, p3, p4 = st.columns(4)
    with p1:
        metric_tile("Fitur awal", "21", "⌘", PALETTE["purple"], "#EFEDFF", "Sebelum reduksi dimensi")
    with p2:
        metric_tile("PCA 90%", f"{pca_info['n90']} PCs", "◎", PALETTE["cyan"], "#E4FAFC", f"Variansi {pca_info['v90'] * 100:.2f}%")
    with p3:
        metric_tile("PCA 95%", f"{pca_info['n95']} PCs", "◈", PALETTE["mint"], "#E4FAF3", f"Variansi {pca_info['v95'] * 100:.2f}%")
    with p4:
        metric_tile("Data latih", f"{pca_info['train_size']:,}", "▦", PALETTE["amber"], "#FFF5E4", f"Dari sampel {pca_info['sample_size']:,}")

    st.write("")
    left, right = st.columns([1.2, 1])
    with left:
        surface_title("Explained variance · Scree plot", "Kontribusi setiap komponen dan akumulasi variansi")
        pcs = np.arange(1, len(pca_info["explained"]) + 1)
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=pcs,
            y=pca_info["explained"],
            name="Variansi per komponen",
            marker_color=PALETTE["cyan"],
            opacity=0.72,
        ))
        fig.add_trace(go.Scatter(
            x=pcs,
            y=pca_info["cumulative"],
            mode="lines+markers",
            name="Kumulatif",
            line=dict(color=PALETTE["purple"], width=3),
            marker=dict(size=6),
            yaxis="y2",
        ))
        fig.add_hline(y=0.90, line_dash="dash", line_color=PALETTE["amber"], annotation_text="90% target", yref="y2")
        fig.add_hline(y=0.95, line_dash="dot", line_color=PALETTE["coral"], annotation_text="95% target", yref="y2")
        fig.update_layout(
            height=410,
            margin=dict(l=12, r=12, t=46, b=12),
            xaxis_title="Principal component",
            yaxis=dict(title="Variansi per komponen", tickformat=".0%", gridcolor="#EEF0F7"),
            yaxis2=dict(title="Variansi kumulatif", overlaying="y", side="right", range=[0, 1.03], tickformat=".0%", showgrid=False),
            legend=dict(orientation="h", y=1.12, x=1, xanchor="right"),
            paper_bgcolor="rgba(255,255,255,0)",
            plot_bgcolor="rgba(255,255,255,0)",
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with right:
        surface_title("Dimensionality trade-off", "Jumlah fitur dibanding jumlah komponen setelah PCA")
        comparison = pd.DataFrame({
            "Tahap": ["Fitur awal", "PCA 90%", "PCA 95%"],
            "Komponen": [len(FEATURES), pca_info["n90"], pca_info["n95"]],
            "Variansi": [100, pca_info["v90"] * 100, pca_info["v95"] * 100],
        })
        fig = px.bar(
            comparison,
            x="Tahap",
            y="Komponen",
            color="Tahap",
            color_discrete_sequence=[PALETTE["navy"], PALETTE["purple"], PALETTE["cyan"]],
            text="Komponen",
        )
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Jumlah komponen")
        show_chart(fig, 300)
        st.dataframe(comparison.assign(Variansi=comparison["Variansi"].map(lambda x: f"{x:.2f}%")), use_container_width=True, hide_index=True)

    section_label("PCA 2D PROJECTION")
    surface_title("Two-dimensional view", "Proyeksi contoh data latih pada PC1 dan PC2; warna menunjukkan label target")
    projection = pca_info["projection"]
    fig = px.scatter(
        projection,
        x="PC1",
        y="PC2",
        color="Kategori",
        color_discrete_map=CLASS_COLORS,
        opacity=0.55,
        render_mode="webgl",
        hover_data={"PC1": ":.2f", "PC2": ":.2f"},
    )
    fig.update_traces(marker=dict(size=5))
    fig.update_layout(
        height=470,
        xaxis_title="Principal Component 1",
        yaxis_title="Principal Component 2",
        legend_title="Kategori target",
    )
    show_chart(fig, 470)
    st.caption(
        f"PC1 + PC2 menjelaskan {pca_info['pca2_variance'] * 100:.2f}% variansi fitur pada proyeksi ini. "
        "Tumpang tindih titik merupakan hal yang mungkin terjadi; PCA memaksimalkan variasi fitur, bukan memisahkan kelas secara langsung."
    )
    st.info(
        "**Catatan metodologi:** StandardScaler dan PCA di-fit pada data latih. Dalam eksperimen klasifikasi, "
        "keduanya berada di dalam Pipeline agar setiap fold cross-validation mempelajari transformasi hanya dari bagian training fold."
    )


# -----------------------------------------------------------------------------
# PAGE 4 — MODEL ARENA
# -----------------------------------------------------------------------------
elif page == "🤖  Model Arena":
    page_heading(
        "Model Arena",
        "Bandingkan lima pendekatan supervised learning menggunakan stratified 5-fold cross-validation dan satu evaluasi holdout.",
    )
    st.markdown(
        """
        <div class="insight-card" style="--accent:#F4AE45;">
          <div class="insight-title">Pilih model berdasarkan keseimbangan, bukan sekadar accuracy</div>
          <div class="insight-copy">Kelas prediabetes sangat kecil. Model diperingkat berdasarkan rata-rata Macro F1 pada 5-fold CV, sementara Balanced Accuracy dan metrik holdout tetap ditampilkan sebagai pembanding.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")
    with st.form("benchmark_form"):
        b1, b2, b3 = st.columns([1.1, 1, 1])
        with b1:
            sample_size = st.selectbox(
                "Ukuran sampel stratifikasi",
                [8_000, 12_000, 15_000],
                index=2,
                format_func=lambda value: f"{value:,} baris" + (" · replikasi notebook" if value == 15_000 else " · opsi lebih ringan"),
            )
        with b2:
            neighbors = st.selectbox("Jumlah tetangga KNN", [5, 7, 9, 11, 13], index=3)
        with b3:
            st.markdown("**Train-test split**")
            st.markdown('<span class="pill">80% train · 20% test</span>', unsafe_allow_html=True)
        train_clicked = st.form_submit_button(
            "🚀  Train & evaluate all models",
            type="primary",
            use_container_width=True,
        )

    st.caption("Konfigurasi proyek: random_state = 42 · stratified split 80:20 · 5-fold CV · KNN distance-weighted · PCA threshold 90%.")
    if train_clicked:
        try:
            with st.spinner("Menjalankan 5-fold CV dan evaluasi holdout. Proses KNN dapat memerlukan waktu lebih lama..."):
                result = get_benchmark(int(sample_size), int(neighbors))
            st.session_state["benchmark_result"] = result
            st.session_state["benchmark_sample_size"] = int(sample_size)
            st.session_state["benchmark_neighbors"] = int(neighbors)
            st.success("Training dan evaluasi seluruh model berhasil diselesaikan.")
        except Exception as error:
            st.error(f"Eksperimen gagal dijalankan: {error}")

    if "benchmark_result" not in st.session_state:
        st.info("Belum ada hasil eksperimen pada sesi ini. Pilih ukuran sampel, lalu tekan **Train & evaluate all models**.")
    else:
        result = st.session_state["benchmark_result"]
        cv_results = result["cv_results"]
        holdout_results = result["holdout_results"]
        best_name = result["best_name"]
        best_cv = cv_results.iloc[0]
        config = result["config"]

        section_label("EXPERIMENT SUMMARY")
        s1, s2, s3, s4 = st.columns(4)
        with s1:
            metric_tile("Best CV model", best_name, "🏆", PALETTE["purple"], "#EFEDFF", "Peringkat dari Macro F1 CV")
        with s2:
            metric_tile("Best Macro F1", f"{best_cv['Macro F1 CV']:.4f}", "✦", PALETTE["mint"], "#E4FAF3", "Rata-rata 5 fold")
        with s3:
            metric_tile("Balanced accuracy", f"{best_cv['Balanced Accuracy CV']:.4f}", "◎", PALETTE["cyan"], "#E4FAFC", "Rata-rata 5 fold")
        with s4:
            metric_tile("PCA dimensions", f"{result['pca_components']}", "◈", PALETTE["amber"], "#FFF5E4", f"{result['pca_variance'] * 100:.2f}% variansi")

        st.caption(
            f"Eksperimen aktif: {config['sample_size']:,} baris · {config['train_size']:,} train · "
            f"{config['test_size']:,} test · {config['cv_folds']}-fold CV · {config['features']} fitur."
        )

        section_label("CROSS-VALIDATION LEADERBOARD")
        styled_cv = cv_results.style.format({
            "Accuracy CV": "{:.4f}",
            "Balanced Accuracy CV": "{:.4f}",
            "Macro F1 CV": "{:.4f}",
            "Std Macro F1": "{:.4f}",
            "Waktu CV (detik)": "{:.1f}",
        })
        st.dataframe(styled_cv, use_container_width=True, hide_index=True)

        metric_to_plot = st.selectbox(
            "Pilih metrik leaderboard",
            ["Macro F1 CV", "Balanced Accuracy CV", "Accuracy CV", "Std Macro F1"],
            index=0,
        )
        fig = px.bar(
            cv_results.sort_values(metric_to_plot, ascending=True),
            x=metric_to_plot,
            y="Model",
            orientation="h",
            color="Model",
            color_discrete_sequence=[PALETTE["purple"], PALETTE["cyan"], PALETTE["coral"], PALETTE["amber"], PALETTE["mint"]],
            text=metric_to_plot,
        )
        fig.update_traces(texttemplate="%{text:.4f}", textposition="outside", cliponaxis=False)
        fig.update_layout(showlegend=False, xaxis_title=metric_to_plot, yaxis_title="", xaxis_range=[0, max(0.05, float(cv_results[metric_to_plot].max()) * 1.22)])
        show_chart(fig, 370)

        section_label("HOLDOUT EVALUATION")
        st.dataframe(
            holdout_results.style.format({
                "Accuracy test": "{:.4f}",
                "Balanced accuracy test": "{:.4f}",
                "Macro F1 test": "{:.4f}",
                "Weighted F1 test": "{:.4f}",
            }),
            use_container_width=True,
            hide_index=True,
        )
        diag_model = st.selectbox(
            "Pilih model untuk diagnostics",
            list(result["fitted_models"].keys()),
            index=list(result["fitted_models"].keys()).index(best_name),
        )
        y_true = result["y_test"]
        y_pred = result["predictions"][diag_model]
        labels = [0, 1, 2]
        class_order = [CLASS_NAMES[i] for i in labels]
        matrix = confusion_matrix(y_true, y_pred, labels=labels)
        d1, d2 = st.columns([1.05, 1])
        with d1:
            surface_title("Confusion matrix", f"Aktual vs prediksi · {diag_model}")
            fig = px.imshow(
                matrix,
                text_auto=True,
                x=class_order,
                y=class_order,
                color_continuous_scale=[[0, "#F0EEFF"], [1, "#6C5CE7"]],
                labels={"x": "Prediksi", "y": "Aktual", "color": "Jumlah"},
                aspect="auto",
            )
            fig.update_layout(height=420, margin=dict(l=10, r=10, t=28, b=10))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        with d2:
            surface_title("Classification report", "Precision, recall, dan F1 per kelas")
            report = classification_report(
                y_true,
                y_pred,
                labels=labels,
                target_names=class_order,
                zero_division=0,
                output_dict=True,
            )
            report_df = pd.DataFrame(report).T
            st.dataframe(
                report_df.style.format({c: "{:.3f}" for c in report_df.select_dtypes(include="number").columns}),
                use_container_width=True,
                height=420,
            )

        st.download_button(
            "⬇️  Download CV leaderboard CSV",
            data=cv_results.to_csv(index=False).encode("utf-8-sig"),
            file_name="hasil_5fold_cross_validation.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.download_button(
            "⬇️  Download holdout evaluation CSV",
            data=holdout_results.to_csv(index=False).encode("utf-8-sig"),
            file_name="hasil_evaluasi_holdout.csv",
            mime="text/csv",
            use_container_width=True,
        )
        buffer = io.BytesIO()
        joblib.dump(result["fitted_models"][best_name], buffer)
        st.download_button(
            "📦  Download best model (.joblib)",
            data=buffer.getvalue(),
            file_name="diabetes_insight_best_model.joblib",
            mime="application/octet-stream",
            use_container_width=True,
        )

        st.warning(
            "Interpretasi penting: majority baseline dapat memperoleh accuracy tinggi karena kelas 0 dominan, "
            "tetapi gagal mengenali kelas minoritas. Perhatikan Macro F1, Balanced Accuracy, confusion matrix, "
            "dan recall prediabetes sebelum menarik kesimpulan."
        )


# -----------------------------------------------------------------------------
# PAGE 5 — PREDICTION LAB
# -----------------------------------------------------------------------------
elif page == "🔎  Prediction Lab":
    page_heading(
        "Prediction Lab",
        "Masukkan 21 indikator untuk melihat bagaimana model terlatih memetakan satu baris data ke kategori target pada dataset.",
    )
    if "benchmark_result" not in st.session_state:
        st.warning("Model belum tersedia pada sesi ini. Buka **Model Arena**, jalankan training, lalu kembali ke halaman ini.")
        st.stop()

    result = st.session_state["benchmark_result"]
    model_names = list(result["fitted_models"].keys())
    default_best = result["best_name"]
    model_name = st.selectbox(
        "Pilih model inferensi",
        model_names,
        index=model_names.index(default_best),
    )
    st.write("")
    surface_title("Health indicators input", "Nilai awal hanya contoh. Gunakan kode dataset sesuai definisi tiap atribut.")

    def binary_input(label: str, key: str, sex: bool = False) -> int:
        options = [0, 1]
        if sex:
            formatter = lambda value: "0 · Perempuan" if value == 0 else "1 · Laki-laki"
        else:
            formatter = lambda value: "0 · Tidak" if value == 0 else "1 · Ya"
        return st.selectbox(label, options, format_func=formatter, key=key)

    with st.form("prediction_form"):
        values: dict[str, float | int] = {}
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            section_label("01 · CARDIOMETABOLIC")
            for feature in ["HighBP", "HighChol", "CholCheck"]:
                values[feature] = binary_input(LABELS[feature], f"predict_{feature}")
            values["BMI"] = st.number_input(
                LABELS["BMI"], min_value=12.0, max_value=99.0,
                value=28.0, step=0.5, key="predict_BMI",
            )
            for feature in ["Smoker", "Stroke", "HeartDiseaseorAttack"]:
                values[feature] = binary_input(LABELS[feature], f"predict_{feature}")

        with col_b:
            section_label("02 · LIFESTYLE & ACCESS")
            for feature in ["PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "DiffWalk"]:
                values[feature] = binary_input(LABELS[feature], f"predict_{feature}")

        with col_c:
            section_label("03 · WELLBEING & PROFILE")
            values["GenHlth"] = st.select_slider(
                LABELS["GenHlth"], options=[1, 2, 3, 4, 5], value=3,
                format_func=lambda value: f"{value} · kode dataset",
                key="predict_GenHlth",
            )
            values["MentHlth"] = st.slider(
                LABELS["MentHlth"], min_value=0, max_value=30, value=0,
                key="predict_MentHlth",
            )
            values["PhysHlth"] = st.slider(
                LABELS["PhysHlth"], min_value=0, max_value=30, value=0,
                key="predict_PhysHlth",
            )
            values["Sex"] = binary_input(LABELS["Sex"], "predict_Sex", sex=True)
            values["Age"] = st.select_slider(
                LABELS["Age"], options=list(range(1, 14)), value=7,
                format_func=lambda value: f"Kode {value}",
                key="predict_Age",
            )
            values["Education"] = st.select_slider(
                LABELS["Education"], options=list(range(1, 7)), value=4,
                format_func=lambda value: f"Kode {value}",
                key="predict_Education",
            )
            values["Income"] = st.select_slider(
                LABELS["Income"], options=list(range(1, 12)), value=7,
                format_func=lambda value: f"Kode {value}",
                key="predict_Income",
            )

        submitted = st.form_submit_button(
            "🔮  Generate category prediction",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        input_row = pd.DataFrame([[values[feature] for feature in FEATURES]], columns=FEATURES)
        model = result["fitted_models"][model_name]
        prediction = int(model.predict(input_row)[0])
        probabilities = model.predict_proba(input_row)[0] if hasattr(model, "predict_proba") else None
        st.session_state["last_prediction"] = {
            "model_name": model_name,
            "prediction": prediction,
            "probabilities": probabilities,
            "input_row": input_row,
        }

    if "last_prediction" in st.session_state:
        last = st.session_state["last_prediction"]
        predicted_label = CLASS_NAMES[last["prediction"]]
        predicted_color = CLASS_COLORS[predicted_label]
        st.write("")
        section_label("PREDICTION RESULT")
        st.markdown(
            f'<div class="result-banner" style="background:linear-gradient(105deg,#25245B,{predicted_color});"><strong>Estimated category · {predicted_label}</strong><span>Hasil klasifikasi dari {last["model_name"]} berdasarkan 21 nilai input yang diberikan. Ini adalah output model pada dataset, bukan diagnosis kesehatan.</span></div>',
            unsafe_allow_html=True,
        )
        if last["probabilities"] is not None:
            prob_df = pd.DataFrame({
                "Kategori": [CLASS_NAMES[int(value)] for value in result["fitted_models"][last["model_name"]].classes_],
                "Probabilitas": last["probabilities"],
            })
            pred_left, pred_right = st.columns([1, 1.2])
            with pred_left:
                fig = go.Figure(data=[go.Pie(
                    labels=prob_df["Kategori"],
                    values=prob_df["Probabilitas"],
                    hole=0.66,
                    sort=False,
                    marker=dict(
                        colors=[CLASS_COLORS[x] for x in prob_df["Kategori"]],
                        line=dict(color="#FFFFFF", width=4),
                    ),
                    textinfo="percent",
                )])
                fig.add_annotation(
                    text="MODEL<br>OUTPUT",
                    x=0.5, y=0.5, showarrow=False,
                    font=dict(size=13, color="#30345B", family="Space Grotesk"),
                )
                fig.update_layout(
                    title="Probability distribution",
                    height=350,
                    margin=dict(l=5, r=5, t=48, b=5),
                    showlegend=True,
                    legend=dict(orientation="h", y=-0.08),
                )
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            with pred_right:
                fig = px.bar(
                    prob_df,
                    x="Kategori",
                    y="Probabilitas",
                    color="Kategori",
                    color_discrete_map=CLASS_COLORS,
                    text="Probabilitas",
                    range_y=[0, 1.08],
                )
                fig.update_traces(texttemplate="%{text:.1%}", textposition="outside", cliponaxis=False)
                fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Probabilitas model")
                show_chart(fig, 350)
        with st.expander("Lihat kembali 21 nilai input"):
            st.dataframe(last["input_row"].T.rename(columns={0: "Nilai input"}), use_container_width=True)
        st.info(
            "Probabilitas di atas merupakan keluaran model, bukan probabilitas klinis yang telah divalidasi atau dikalibrasi. "
            "Model ini dibuat untuk pembelajaran dan tidak boleh digunakan untuk diagnosis, skrining, atau keputusan perawatan."
        )
    else:
        st.info("Lengkapi indikator di atas, kemudian tekan **Generate category prediction** untuk melihat output model.")


# -----------------------------------------------------------------------------
# PAGE 6 — PROJECT PROFILE
# -----------------------------------------------------------------------------
elif page == "📘  Project Profile":
    page_heading(
        "Project Profile",
        "Konteks, alur kerja, keputusan metodologi, dan batasan proyek Machine Learning Kelompok 10.",
    )
    section_label("PROJECT IDENTITY")
    st.markdown(
        """
        <div class="hero" style="padding:28px 32px;">
          <div class="hero-kicker">MACHINE LEARNING TERAPAN · PEKAN 1–5</div>
          <h1 style="font-size:2.2rem;">Diabetes Health Indicators</h1>
          <p>Analisis indikator kesehatan, Exploratory Data Analysis, reduksi dimensi PCA, dan perbandingan algoritma klasifikasi multikelas pada label <b>Diabetes_012</b>.</p>
          <div class="hero-tags"><span>GROUP 10</span><span>BRFSS 2021</span><span>CRISP-DM</span><span>MULTICLASS CLASSIFICATION</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    section_label("PROJECT PIPELINE")
    steps = [
        ("01", "Business understanding", "Memahami tujuan klasifikasi label Diabetes_012 dan batasan interpretasinya."),
        ("02", "Data understanding", "Memeriksa 236.378 baris, 22 kolom, distribusi target, missing value, dan baris identik."),
        ("03", "EDA & preparation", "Menelaah distribusi, korelasi, skewness, kandidat outlier, class imbalance, dan potensi leakage."),
        ("04", "Dimensionality reduction", "StandardScaler + PCA; 21 fitur diringkas menjadi komponen yang memenuhi target variansi."),
        ("05", "Modeling & evaluation", "Logistic Regression, KNN, Decision Tree, Logistic Regression + PCA, dan majority baseline."),
        ("06", "Deployment demo", "Inferensi satu baris melalui dashboard sebagai demonstrasi teknis, bukan aplikasi klinis."),
    ]
    for code, title, copy in steps:
        st.markdown(
            f'<div class="insight-card" style="--accent:#6C5CE7;margin-bottom:9px;"><div class="insight-title"><span class="pill">STEP {code}</span> &nbsp; {title}</div><div class="insight-copy">{copy}</div></div>',
            unsafe_allow_html=True,
        )

    section_label("MODELS IN THIS PROJECT")
    model_cards = [
        ("Logistic Regression", "Model linear parametrik; menggunakan StandardScaler dan class_weight balanced."),
        ("K-Nearest Neighbors", "Model berbasis jarak; scaling penting dan prediksi dapat lebih mahal."),
        ("Decision Tree", "Model berbasis aturan if–then; dibatasi kedalaman dan minimum leaf untuk mengendalikan kompleksitas."),
        ("Logistic Regression + PCA 90%", "Pipeline scaling, PCA threshold 90%, lalu Logistic Regression."),
        ("Majority baseline", "Pembanding sederhana yang selalu memilih kelas mayoritas untuk menunjukkan keterbatasan accuracy."),
    ]
    model_cols = st.columns(2)
    for idx, (title, copy) in enumerate(model_cards):
        with model_cols[idx % 2]:
            st.markdown(
                f'<div class="feature-tile" style="margin-bottom:10px;min-height:112px;"><div class="feature-title">{title}</div><div class="feature-copy">{copy}</div></div>',
                unsafe_allow_html=True,
            )

    section_label("TEAM 10")
    member_cols = st.columns(3)
    member_accents = [PALETTE["purple"], PALETTE["cyan"], PALETTE["coral"]]
    for col, (name, nim, initials), accent in zip(member_cols, MEMBERS, member_accents):
        with col:
            st.markdown(
                f'<div class="member-card" style="--accent:{accent};"><div class="member-avatar">{initials}</div><div class="member-name">{name}</div><div class="member-nim">NIM · {nim}</div></div>',
                unsafe_allow_html=True,
            )

    st.divider()
    st.markdown("#### Batasan dan catatan akademik")
    st.markdown(
        """
        - Dataset merupakan data survei dan target digunakan sebagaimana tercatat pada kolom `Diabetes_012`.
        - Modeling menggunakan sampel stratifikasi agar eksperimen 5-fold CV tetap praktis dijalankan.
        - Kelas prediabetes merupakan kelas minoritas dan performanya perlu diperiksa secara khusus.
        - PCA mempertahankan variasi fitur, tetapi tidak menjamin seluruh informasi terkait target tetap terjaga.
        - Belum ada validasi eksternal, kalibrasi klinis, audit bias, atau persetujuan ahli domain.
        - Dashboard ini adalah media pembelajaran dan bukan diagnosis, alat skrining medis, atau rekomendasi perawatan.
        """
    )
    st.caption("Catatan materi: bagian tugas Pekan 4 yang menggunakan dataset Telco Customer Churn tidak dimasukkan karena bukan dataset Diabetes_012. Bagian PCA Diabetes dari notebook Pekan 4 tetap diintegrasikan.")


# -----------------------------------------------------------------------------
# FOOTER
# -----------------------------------------------------------------------------
st.markdown(
    "<div class='footer'>DIABETES INSIGHT · MACHINE LEARNING PROJECT · KELOMPOK 10<br>"
    "Dataset: Diabetes_012 Health Indicators — BRFSS 2021<br>"
    "Educational use only · Model output is not a medical diagnosis</div>",
    unsafe_allow_html=True,
)
