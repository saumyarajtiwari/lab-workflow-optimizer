"""
dashboard/app.py
----------------
Streamlit clinical dashboard for the Lab Workflow Optimizer.

Layout:
  - Full-width dark navy input panel at the top (no sidebar)
  - Results section: processing time prediction + instrument recommendation
  - Utilisation chart: all 8 instruments with status badges

Connects to FastAPI backend at http://localhost:8002
"""

import streamlit as st
import requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ── Page config — must be first Streamlit call ─────────────────────────────────
st.set_page_config(
    page_title="Lab Workflow Optimizer",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── API base URL ───────────────────────────────────────────────────────────────
API_URL = "http://localhost:8002"

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
    color: #0a1628;
}

/* Hide Streamlit chrome */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}
.block-container {padding-top: 0rem; padding-bottom: 2rem;}

/* Input panel */
.input-panel {
    background-color: #0a1628;
    padding: 1.4rem 2rem 1.2rem 2rem;
    margin-bottom: 1.8rem;
    width: 100%;
}
.input-panel-title {
    font-family: 'IBM Plex Sans', sans-serif;
    font-size: 0.72rem;
    font-weight: 600;
    color: #7a9cc6;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-bottom: 0.8rem;
}
.input-panel h1 {
    font-family: 'IBM Plex Sans', sans-serif;
    font-size: 1.45rem;
    font-weight: 600;
    color: #ffffff;
    margin: 0 0 0.2rem 0;
}
.input-panel p {
    font-size: 0.82rem;
    color: #a8bfd4;
    margin: 0 0 1.2rem 0;
}

/* Section headers */
.section-header {
    font-size: 0.68rem;
    font-weight: 600;
    color: #7a9cc6;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin: 1.6rem 0 0.8rem 0;
    border-bottom: 1px solid #e8edf4;
    padding-bottom: 0.4rem;
}

/* Metric cards */
.metric-card {
    background: #f4f7fb;
    border-left: 3px solid #0a1628;
    padding: 1rem 1.2rem;
    margin-bottom: 0.8rem;
}
.metric-label {
    font-size: 0.68rem;
    font-weight: 600;
    color: #5a7a9a;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-bottom: 0.3rem;
}
.metric-value {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.6rem;
    font-weight: 500;
    color: #0a1628;
    line-height: 1.1;
}
.metric-sub {
    font-size: 0.75rem;
    color: #7a9cc6;
    margin-top: 0.2rem;
}

/* Status badges */
.badge-overloaded {
    display: inline-block;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.65rem;
    font-weight: 500;
    color: #8b1a1a;
    background: #fdf0f0;
    border: 1px solid #e8a0a0;
    padding: 0.15rem 0.5rem;
    letter-spacing: 0.08em;
}
.badge-optimal {
    display: inline-block;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.65rem;
    font-weight: 500;
    color: #1a4d2e;
    background: #f0f7f2;
    border: 1px solid #8ec4a0;
    padding: 0.15rem 0.5rem;
    letter-spacing: 0.08em;
}
.badge-underutilised {
    display: inline-block;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.65rem;
    font-weight: 500;
    color: #1a3a5c;
    background: #f0f4f8;
    border: 1px solid #90afd4;
    padding: 0.15rem 0.5rem;
    letter-spacing: 0.08em;
}
.badge-risk {
    display: inline-block;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.65rem;
    font-weight: 500;
    color: #7a4400;
    background: #fdf6ee;
    border: 1px solid #f0c080;
    padding: 0.15rem 0.5rem;
    letter-spacing: 0.08em;
}
.badge-clear {
    display: inline-block;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.65rem;
    font-weight: 500;
    color: #1a4d2e;
    background: #f0f7f2;
    border: 1px solid #8ec4a0;
    padding: 0.15rem 0.5rem;
    letter-spacing: 0.08em;
}

/* Recommendation card */
.rec-card {
    background: #f4f7fb;
    border-left: 3px solid #2a6496;
    padding: 1rem 1.2rem;
    margin-bottom: 0.6rem;
}
.rec-primary {
    border-left-color: #0a1628;
}
.rec-instrument {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.1rem;
    font-weight: 500;
    color: #0a1628;
}
.rec-detail {
    font-size: 0.75rem;
    color: #5a7a9a;
    margin-top: 0.2rem;
}
.rec-confidence {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.8rem;
    color: #2a6496;
    margin-top: 0.3rem;
}

/* Streamlit widget label overrides */
div[data-testid="stSelectbox"] label,
div[data-testid="stNumberInput"] label {
    font-size: 0.72rem !important;
    font-weight: 600 !important;
    color: #a8bfd4 !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
}
</style>
""", unsafe_allow_html=True)

# ── Fetch valid inputs from API ────────────────────────────────────────────────
@st.cache_data(ttl=300)
def fetch_valid_inputs():
    try:
        r = requests.get(f"{API_URL}/valid-inputs", timeout=5)
        return r.json()
    except Exception:
        return {
            "instrument_ids": [f"INST_0{i}" for i in range(1, 9)],
            "test_types":     ["WGS", "WES", "RNA-Seq", "Targeted-Panel", "CNV-Analysis", "Methylation"],
            "shifts":         ["morning", "afternoon", "night"],
        }

valid = fetch_valid_inputs()

# ── Input panel ────────────────────────────────────────────────────────────────
st.markdown("""
<div class="input-panel">
  <div class="input-panel-title">Lab Workflow Optimizer</div>
  <h1>Instrument Scheduling and TAT Intelligence</h1>
  <p>Enter batch parameters below to predict processing time and receive instrument recommendations.</p>
</div>
""", unsafe_allow_html=True)

col1, col2, col3, col4, col5, col6, col7 = st.columns([1.2, 1.2, 1, 1, 1, 1, 0.9])

with col1:
    instrument_id = st.selectbox("Instrument", valid["instrument_ids"], index=2)
with col2:
    test_type = st.selectbox("Test Type", valid["test_types"], index=0)
with col3:
    sample_count = st.number_input("Sample Count", min_value=1, max_value=192, value=80)
with col4:
    operator_shift = st.selectbox("Shift", valid["shifts"], index=0)
with col5:
    operator_experienced = st.selectbox("Operator", ["Experienced", "Junior"], index=0)
    exp_flag = 1 if operator_experienced == "Experienced" else 0
with col6:
    queue_depth = st.number_input("Queue Depth", min_value=0, max_value=25, value=5)
with col7:
    st.markdown("<div style='margin-top:1.55rem'></div>", unsafe_allow_html=True)
    run_clicked = st.button("Run Prediction", use_container_width=True)

# Compute utilisation for the selected instrument
INST_CAPACITY = {
    "INST_01": 96,  "INST_02": 96,
    "INST_03": 192, "INST_04": 192,
    "INST_05": 64,  "INST_06": 64,
    "INST_07": 48,  "INST_08": 48,
}
capacity       = INST_CAPACITY.get(instrument_id, 96)
utilisation_pct = min((sample_count + queue_depth) / capacity * 100, 100.0)

# ── Results ────────────────────────────────────────────────────────────────────
if run_clicked:
    left, right = st.columns(2)

    # ── Left: Processing time prediction ──────────────────────────────────────
    with left:
        st.markdown('<div class="section-header">Processing Time Prediction</div>',
                    unsafe_allow_html=True)
        try:
            payload = {
                "instrument_id":        instrument_id,
                "test_type":            test_type,
                "sample_count":         int(sample_count),
                "operator_shift":       operator_shift,
                "operator_experienced": exp_flag,
                "queue_depth":          int(queue_depth),
                "utilisation_pct":      round(utilisation_pct, 1),
            }
            r = requests.post(f"{API_URL}/predict-processing-time",
                              json=payload, timeout=10)
            res = r.json()

            tat_badge = (
                '<span class="badge-risk">TAT AT RISK</span>'
                if res["tat_at_risk"]
                else '<span class="badge-clear">TAT CLEAR</span>'
            )

            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Predicted Processing Time</div>
                <div class="metric-value">{res['predicted_duration_hrs']} hrs</div>
                <div class="metric-sub">Instrument: {res['instrument_id']} &nbsp;|&nbsp; {res['instrument_type']}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Queue Wait</div>
                <div class="metric-value">{res['queue_wait_hrs']} hrs</div>
                <div class="metric-sub">Based on {queue_depth} samples already in queue</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Total Time to Completion</div>
                <div class="metric-value">{res['total_time_hrs']} hrs</div>
                <div class="metric-sub">TAT target: {res['tat_target_hrs']} hrs &nbsp;&nbsp; {tat_badge}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Current Utilisation</div>
                <div class="metric-value">{round(utilisation_pct, 1)} %</div>
                <div class="metric-sub">Instrument capacity: {capacity} samples per run</div>
            </div>
            """, unsafe_allow_html=True)

        except Exception as e:
            st.error(f"Processing time prediction failed: {e}")

    # ── Right: Instrument recommendation ──────────────────────────────────────
    with right:
        st.markdown('<div class="section-header">Instrument Recommendation</div>',
                    unsafe_allow_html=True)
        try:
            payload_rec = {
                "test_type":            test_type,
                "sample_count":         int(sample_count),
                "operator_shift":       operator_shift,
                "operator_experienced": exp_flag,
                "queue_depth":          int(queue_depth),
                "utilisation_pct":      round(utilisation_pct, 1),
            }
            r2 = requests.post(f"{API_URL}/recommend-instrument",
                               json=payload_rec, timeout=10)
            rec = r2.json()

            primary = rec["recommendation"]
            alts    = rec["alternatives"]

            st.markdown(f"""
            <div class="metric-card" style="margin-bottom:0.4rem">
                <div class="metric-label">Recommended Instrument</div>
            </div>
            <div class="rec-card rec-primary">
                <div class="rec-instrument">{primary['instrument_id']}</div>
                <div class="rec-detail">{primary['instrument_type']} &nbsp;|&nbsp; Capacity: {primary['instrument_capacity']} samples</div>
                <div class="rec-confidence">Model confidence: {primary['confidence_pct']} %</div>
            </div>
            <div class="metric-label" style="margin-top:1rem; margin-bottom:0.4rem; font-size:0.65rem; color:#5a7a9a; letter-spacing:0.1em">ALTERNATIVES</div>
            """, unsafe_allow_html=True)

            for alt in alts:
                st.markdown(f"""
                <div class="rec-card">
                    <div class="rec-instrument">{alt['instrument_id']}</div>
                    <div class="rec-detail">{alt['instrument_type']} &nbsp;|&nbsp; Capacity: {alt['instrument_capacity']} samples</div>
                    <div class="rec-confidence">Model confidence: {alt['confidence_pct']} %</div>
                </div>
                """, unsafe_allow_html=True)

        except Exception as e:
            st.error(f"Instrument recommendation failed: {e}")

# ── Utilisation chart ──────────────────────────────────────────────────────────
st.markdown('<div class="section-header">Instrument Utilisation Overview</div>',
            unsafe_allow_html=True)

try:
    r3   = requests.get(f"{API_URL}/utilisation-status", timeout=5)
    util = r3.json()

    instruments  = util["instruments"]
    inst_labels  = [f"{i['instrument_id']}\n{i['instrument_type']}" for i in instruments]
    util_values  = [i["avg_utilisation_pct"] for i in instruments]
    statuses     = [i["status"] for i in instruments]

    # Color per status — muted clinical palette
    color_map = {
        "OVERLOADED":    "#c0392b",
        "OPTIMAL":       "#2e7d52",
        "UNDERUTILISED": "#2a6496",
    }
    bar_colors = [color_map[s] for s in statuses]

    fig, ax = plt.subplots(figsize=(14, 3.8))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    y_pos = np.arange(len(instruments))
    bars  = ax.barh(y_pos, util_values, color=bar_colors, height=0.55, zorder=2)

    # 80% threshold line
    ax.axvline(x=80, color="#c0392b", linewidth=0.9, linestyle="--",
               alpha=0.6, zorder=3, label="Overloaded threshold (80%)")

    # Value labels on bars
    for bar, val in zip(bars, util_values):
        ax.text(bar.get_width() + 0.8, bar.get_y() + bar.get_height() / 2,
                f"{val}%", va="center", ha="left",
                fontsize=8, color="#0a1628",
                fontfamily="monospace")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(inst_labels, fontsize=8, color="#0a1628")
    ax.set_xlim(0, 115)
    ax.set_xlabel("Average Utilisation (%)", fontsize=8, color="#5a7a9a")
    ax.tick_params(axis="x", labelsize=8, colors="#5a7a9a")
    ax.tick_params(axis="y", length=0)

    # Grid — horizontal only, subtle
    ax.xaxis.grid(True, color="#e8edf4", linewidth=0.6, zorder=1)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Legend
    legend_patches = [
        mpatches.Patch(color="#2e7d52", label="OPTIMAL"),
        mpatches.Patch(color="#c0392b", label="OVERLOADED"),
        mpatches.Patch(color="#2a6496", label="UNDERUTILISED"),
    ]
    ax.legend(handles=legend_patches, loc="lower right", fontsize=7.5,
              frameon=False, labelcolor="#5a7a9a")

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # Status badges below chart
    badge_cols = st.columns(len(instruments))
    for i, inst in enumerate(instruments):
        status = inst["status"].lower()
        badge_class = f"badge-{status}"
        with badge_cols[i]:
            st.markdown(
                f'<div style="text-align:center">'
                f'<div style="font-family:\'IBM Plex Mono\',monospace; font-size:0.62rem; color:#0a1628">{inst["instrument_id"]}</div>'
                f'<span class="{badge_class}">{inst["status"]}</span>'
                f'</div>',
                unsafe_allow_html=True
            )

except Exception as e:
    st.error(f"Could not load utilisation data: {e}")
