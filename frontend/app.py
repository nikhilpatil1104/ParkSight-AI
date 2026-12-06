"""
app.py  –  AI Parking Lot Occupancy & Violation Detection
Run:  streamlit run frontend/app.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import streamlit as st
import numpy as np
import cv2
from PIL import Image
from datetime import datetime

from batch_processor import process_single, run_batch
from demo_data       import generate_demo_image, make_timelapse
from exporter        import spaces_to_csv, violations_to_csv, batch_summary_to_csv

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ParkSight AI",
    page_icon="🅿️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ---- Base / palette ---- */
:root {
    --bg:       #0f1117;
    --surface:  #1a1d27;
    --border:   #2a2d3a;
    --accent:   #3b82f6;
    --accent2:  #10b981;
    --warn:     #f59e0b;
    --danger:   #ef4444;
    --text:     #e2e8f0;
    --muted:    #94a3b8;
    --radius:   10px;
}

/* ---- Typography ---- */
html, body, [class*="css"] {
    font-family: 'Inter', 'Segoe UI', system-ui, sans-serif;
    color: var(--text);
}
h1, h2, h3 { letter-spacing: -0.02em; }

/* ---- Sidebar ---- */
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] .stMarkdown h3 {
    color: var(--accent);
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 0.5rem;
}

/* ---- Metric cards ---- */
div[data-testid="metric-container"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1rem 1.25rem;
}
div[data-testid="metric-container"] label {
    color: var(--muted) !important;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}
div[data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-size: 2rem;
    font-weight: 700;
}

/* ---- Alert banners ---- */
.alert-full {
    background: rgba(239,68,68,0.15);
    border: 1px solid var(--danger);
    border-radius: var(--radius);
    padding: 0.75rem 1rem;
    color: var(--danger);
    font-weight: 600;
    margin-bottom: 1rem;
}
.alert-warn {
    background: rgba(245,158,11,0.15);
    border: 1px solid var(--warn);
    border-radius: var(--radius);
    padding: 0.75rem 1rem;
    color: var(--warn);
    font-weight: 600;
    margin-bottom: 1rem;
}

/* ---- Section headers ---- */
.section-header {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--muted);
    border-bottom: 1px solid var(--border);
    padding-bottom: 0.4rem;
    margin: 1.25rem 0 0.75rem;
}

/* ---- Violation table rows ---- */
.vrow {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    padding: 0.5rem 0.75rem;
    border-radius: 6px;
    background: rgba(239,68,68,0.08);
    border: 1px solid rgba(239,68,68,0.25);
    margin-bottom: 0.4rem;
    font-size: 0.85rem;
}
.vrow .badge {
    background: var(--danger);
    color: #fff;
    border-radius: 4px;
    padding: 1px 7px;
    font-size: 0.7rem;
    font-weight: 700;
    white-space: nowrap;
}
.vrow .badge-persist {
    background: #7c2d12;
    color: #fca5a5;
}

/* ---- Progress bar colour ---- */
div[data-testid="stProgress"] > div > div {
    background: var(--accent) !important;
}

/* ---- Image border ---- */
img { border-radius: var(--radius); }

/* ---- Tabs ---- */
button[data-baseweb="tab"] {
    background: transparent !important;
    color: var(--muted) !important;
    border-bottom: 2px solid transparent !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: var(--accent) !important;
    border-bottom: 2px solid var(--accent) !important;
}
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────
def bgr_to_rgb(arr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)


def uploaded_to_bgr(file) -> np.ndarray:
    pil = Image.open(file).convert("RGB")
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def occupancy_colour(pct: float) -> str:
    if pct >= 90:
        return "#ef4444"
    if pct >= 70:
        return "#f59e0b"
    return "#10b981"


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🅿️ ParkSight AI")
    st.markdown("---")

    st.markdown("### Mode")
    mode = st.radio("", ["Single Image", "Batch / Time-lapse", "Live Demo"],
                    label_visibility="collapsed")

    st.markdown("### Detection")
    conf_threshold = st.slider("Confidence threshold", 0.1, 1.0, 0.5, 0.05)

    model_path = st.text_input(
        "YOLO weights path (optional)",
        placeholder="path/to/best.pt",
        help="Leave blank to use the built-in heuristic detector",
    )
    model_path = model_path.strip() or None

    st.markdown("---")
    st.markdown(
        "<span style='color:#94a3b8;font-size:0.75rem'>"
        "🟢 Vacant &nbsp; 🔴 Occupied &nbsp; 🟠 Violation<br>"
        "🟡 Reserved &nbsp; 🔵 Handicap &nbsp; 🔴 Fire Lane"
        "</span>",
        unsafe_allow_html=True,
    )


# ── Main title ────────────────────────────────────────────────────────────────
st.markdown(
    "<h1 style='margin-bottom:0'>ParkSight <span style='color:#3b82f6'>AI</span></h1>"
    "<p style='color:#94a3b8;margin-top:0.25rem'>Parking Lot Occupancy & Violation Detection</p>",
    unsafe_allow_html=True,
)
st.markdown("---")


# ══════════════════════════════════════════════════════════════════════════════
# MODE 1 – Single Image
# ══════════════════════════════════════════════════════════════════════════════
if mode == "Single Image":
    st.markdown('<div class="section-header">Upload or use demo image</div>',
                unsafe_allow_html=True)

    col_up, col_demo = st.columns([3, 1])
    with col_up:
        uploaded = st.file_uploader("Upload parking lot image",
                                    type=["jpg", "jpeg", "png"],
                                    label_visibility="collapsed")
    with col_demo:
        use_demo = st.button("▶ Run demo", use_container_width=True)

    image_bgr = None
    if uploaded:
        image_bgr = uploaded_to_bgr(uploaded)
    elif use_demo:
        image_bgr = generate_demo_image(seed=42)

    if image_bgr is not None:
        with st.spinner("Analysing…"):
            annotated, spaces, summary = process_single(
                image_bgr,
                model_path=model_path,
                conf_threshold=conf_threshold,
            )

        # ── Alerts ────────────────────────────────────────────────────────────
        if summary["lot_full"]:
            st.markdown('<div class="alert-full">🚨 LOT FULL — Occupancy ≥ 90%</div>',
                        unsafe_allow_html=True)
        elif summary["occupancy_pct"] >= 70:
            st.markdown('<div class="alert-warn">⚠️ Lot filling up — over 70% occupied</div>',
                        unsafe_allow_html=True)

        # ── KPI row ───────────────────────────────────────────────────────────
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Total Spaces", summary["total"])
        c2.metric("Occupied",     summary["occupied"])
        c3.metric("Vacant",       summary["vacant"])
        c4.metric("Violations",   len(summary["violations"]))
        c5.metric("Occupancy",    f"{summary['occupancy_pct']}%")

        # ── Occupancy bar ─────────────────────────────────────────────────────
        st.progress(int(summary["occupancy_pct"]))

        # ── Annotated image ───────────────────────────────────────────────────
        st.markdown('<div class="section-header">Annotated lot map</div>',
                    unsafe_allow_html=True)
        st.image(bgr_to_rgb(annotated), use_container_width=True)

        # ── Violations ────────────────────────────────────────────────────────
        st.markdown('<div class="section-header">Violation log</div>',
                    unsafe_allow_html=True)
        if summary["violations"]:
            for v in summary["violations"]:
                badge_cls = "badge badge-persist" if v["persistent"] else "badge"
                label = "PERSISTENT" if v["persistent"] else "VIOLATION"
                st.markdown(
                    f'<div class="vrow">'
                    f'<span class="{badge_cls}">{label}</span>'
                    f'<b>{v["space_id"]}</b> &mdash; {v["zone"].replace("_"," ").title()}'
                    f'<span style="margin-left:auto;color:#94a3b8">{v["timestamp"]}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
        else:
            st.info("No violations detected.")

        # ── Space-level table ─────────────────────────────────────────────────
        st.markdown('<div class="section-header">Space detail</div>',
                    unsafe_allow_html=True)
        import pandas as pd
        rows = [{
            "ID":         sp["id"],
            "Row":        sp["row"],
            "Zone":       sp["zone"].replace("_", " ").title(),
            "Status":     sp["status"].title(),
            "Confidence": f"{sp.get('confidence', 0):.0%}",
        } for sp in spaces]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        # ── Downloads ─────────────────────────────────────────────────────────
        st.markdown('<div class="section-header">Export</div>',
                    unsafe_allow_html=True)
        dl1, dl2 = st.columns(2)
        dl1.download_button(
            "⬇ Space report (CSV)",
            data=spaces_to_csv(spaces, frame_label=summary["timestamp"]),
            file_name="space_report.csv", mime="text/csv",
        )
        dl2.download_button(
            "⬇ Violation log (CSV)",
            data=violations_to_csv(summary["violations"]),
            file_name="violations.csv", mime="text/csv",
        )


# ══════════════════════════════════════════════════════════════════════════════
# MODE 2 – Batch / Time-lapse
# ══════════════════════════════════════════════════════════════════════════════
elif mode == "Batch / Time-lapse":
    st.markdown('<div class="section-header">Upload multiple frames or run demo batch</div>',
                unsafe_allow_html=True)

    col_up, col_demo = st.columns([3, 1])
    with col_up:
        uploaded_files = st.file_uploader(
            "Upload frames (order = time)",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )
    with col_demo:
        n_demo = st.number_input("Demo frames", min_value=2, max_value=10, value=5)
        run_demo_batch = st.button("▶ Run demo batch", use_container_width=True)

    images, labels = [], []
    if uploaded_files:
        for f in uploaded_files:
            images.append(uploaded_to_bgr(f))
            labels.append(f.name)
    elif run_demo_batch:
        images = make_timelapse(n_frames=int(n_demo))
        labels = [f"T+{i*5}min" for i in range(len(images))]

    if images:
        with st.spinner(f"Processing {len(images)} frames…"):
            result = run_batch(
                images, frame_labels=labels,
                model_path=model_path,
                conf_threshold=conf_threshold,
            )

        agg = result["aggregate"]

        # ── Aggregate KPIs ────────────────────────────────────────────────────
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Frames",           len(images))
        c2.metric("Avg Occupancy",    f"{agg['avg_occupancy_pct']}%")
        c3.metric("Peak Occupancy",   f"{agg['peak_occupancy_pct']}%")
        c4.metric("Total Violations", agg["total_violations"])
        c5.metric("Lot-Full Frames",  agg["lot_full_frames"])

        # ── Occupancy trend chart ─────────────────────────────────────────────
        import pandas as pd
        pcts = [f["summary"]["occupancy_pct"] for f in result["frames"]]
        chart_df = pd.DataFrame({"Occupancy (%)": pcts}, index=labels)
        st.markdown('<div class="section-header">Occupancy trend</div>',
                    unsafe_allow_html=True)
        st.line_chart(chart_df)

        # ── Frame browser ─────────────────────────────────────────────────────
        st.markdown('<div class="section-header">Frame browser</div>',
                    unsafe_allow_html=True)
        frame_idx = st.slider("Frame", 0, len(result["frames"]) - 1, 0)
        frame = result["frames"][frame_idx]
        fs = frame["summary"]

        fc1, fc2, fc3, fc4 = st.columns(4)
        fc1.metric("Occupied",   fs["occupied"])
        fc2.metric("Vacant",     fs["vacant"])
        fc3.metric("Violations", len(fs["violations"]))
        fc4.metric("Occupancy",  f"{fs['occupancy_pct']}%")

        st.image(bgr_to_rgb(frame["annotated"]), caption=frame["label"],
                 use_container_width=True)

        if fs["violations"]:
            st.markdown('<div class="section-header">Violations this frame</div>',
                        unsafe_allow_html=True)
            for v in fs["violations"]:
                badge_cls = "badge badge-persist" if v["persistent"] else "badge"
                label_txt = "PERSISTENT" if v["persistent"] else "VIOLATION"
                st.markdown(
                    f'<div class="vrow">'
                    f'<span class="{badge_cls}">{label_txt}</span>'
                    f'<b>{v["space_id"]}</b> &mdash; {v["zone"].replace("_"," ").title()}'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        # ── Batch CSV export ──────────────────────────────────────────────────
        st.markdown('<div class="section-header">Export</div>',
                    unsafe_allow_html=True)
        all_violations = [
            v for f in result["frames"] for v in f["summary"]["violations"]
        ]
        d1, d2 = st.columns(2)
        d1.download_button(
            "⬇ Batch summary (CSV)",
            data=batch_summary_to_csv(result["frames"]),
            file_name="batch_summary.csv", mime="text/csv",
        )
        d2.download_button(
            "⬇ All violations (CSV)",
            data=violations_to_csv(all_violations),
            file_name="all_violations.csv", mime="text/csv",
        )


# ══════════════════════════════════════════════════════════════════════════════
# MODE 3 – Live Demo
# ══════════════════════════════════════════════════════════════════════════════
elif mode == "Live Demo":
    st.markdown(
        "Simulates a live camera feed with randomly changing occupancy.",
        unsafe_allow_html=True,
    )

    if "demo_seed" not in st.session_state:
        st.session_state.demo_seed = 42

    col_btn, col_info = st.columns([1, 3])
    with col_btn:
        if st.button("🔄 Next frame"):
            st.session_state.demo_seed += 1

    seed = st.session_state.demo_seed
    image_bgr = generate_demo_image(seed=seed)

    with st.spinner("Analysing…"):
        annotated, spaces, summary = process_single(
            image_bgr,
            model_path=model_path,
            conf_threshold=conf_threshold,
        )

    if summary["lot_full"]:
        st.markdown('<div class="alert-full">🚨 LOT FULL</div>',
                    unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Occupied",   summary["occupied"])
    c2.metric("Vacant",     summary["vacant"])
    c3.metric("Violations", len(summary["violations"]))
    c4.metric("Occupancy",  f"{summary['occupancy_pct']}%")

    st.progress(int(summary["occupancy_pct"]))
    st.image(bgr_to_rgb(annotated), use_container_width=True)

    if summary["violations"]:
        st.markdown('<div class="section-header">Active violations</div>',
                    unsafe_allow_html=True)
        for v in summary["violations"]:
            st.markdown(
                f'<div class="vrow"><span class="badge">VIOLATION</span>'
                f'<b>{v["space_id"]}</b> — {v["zone"].replace("_"," ").title()}</div>',
                unsafe_allow_html=True,
            )
