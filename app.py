"""Legacy Streamlit demo UI wired to the unified ranksense package."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

_SRC_DIR = str(Path(__file__).resolve().parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from ranksense.config import RankingConfig
from ranksense.data import parse_candidates_lines
from ranksense.pipeline import rank_candidates

st.set_page_config(
    page_title="RankSense AI",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .stApp { background-color: #0e1117; }
    .ranksense-header {
        background: linear-gradient(135deg, #1a1f2e 0%, #16213e 50%, #0f3460 100%);
        border: 1px solid #e94560;
        border-radius: 12px;
        padding: 28px 36px;
        margin-bottom: 24px;
    }
    .ranksense-title {
        font-size: 2.6rem;
        font-weight: 800;
        background: linear-gradient(90deg, #e94560, #f5a623, #e94560);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .ranksense-sub { color: #8892a4; font-size: 1rem; margin-top: 6px; }
    .badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 600;
        margin: 4px 4px 4px 0;
    }
    .badge-blue  { background: #1e3a5f; color: #60a5fa; border: 1px solid #2563eb; }
    .badge-green { background: #1a3a2a; color: #4ade80; border: 1px solid #16a34a; }
    .badge-red   { background: #3a1a1a; color: #f87171; border: 1px solid #dc2626; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="ranksense-header">
  <p class="ranksense-title">🎯 RankSense AI</p>
  <p class="ranksense-sub">
    Intelligent Candidate Ranking
    &nbsp;&nbsp;
    <span class="badge badge-blue">🔍 BM25 Retrieval</span>
    <span class="badge badge-green">🧠 RankNet Re-ranking</span>
    <span class="badge badge-red">⚡ Zero Keyword Matching</span>
  </p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## ⚙️ Blend Settings")
    bm25_weight = st.slider(
        "BM25 weight (semantic fit)",
        min_value=0.3,
        max_value=0.9,
        value=0.6,
        step=0.05,
        help="Remaining weight goes to RankNet behavioral score",
    )
    top_n = st.selectbox("Show top N candidates", [10, 20, 50, 100], index=1)

col_jd, col_up = st.columns([1, 1], gap="large")

with col_jd:
    st.markdown("### 📋 Job Description")
    try:
        default_jd = Path("data/job_description.txt").read_text(encoding="utf-8")
    except FileNotFoundError:
        default_jd = "Paste your Job Description here..."
    jd_text = st.text_area("Paste or edit JD", value=default_jd, height=320, label_visibility="collapsed")

with col_up:
    st.markdown("### 👥 Candidates File")
    uploaded = st.file_uploader(
        "Upload candidates JSONL",
        type=["jsonl", "json"],
        help="Upload a .jsonl file where each line is a candidate JSON object",
        label_visibility="collapsed",
    )

st.markdown("---")
if st.button("🚀 Rank Candidates", type="primary"):
    if not uploaded:
        st.error("Please upload a candidates `.jsonl` file first.")
        st.stop()
    if not jd_text.strip():
        st.error("Please provide a Job Description.")
        st.stop()

    raw_lines = uploaded.getvalue().decode("utf-8").splitlines()
    loaded = parse_candidates_lines(raw_lines)
    if loaded.skipped_lines:
        st.warning(f"Skipped {loaded.skipped_lines} malformed lines.")

    cfg = RankingConfig(bm25_weight=bm25_weight, top_n=top_n)
    result = rank_candidates(
        candidates=loaded.candidates,
        jd_text=jd_text,
        model_path="models/model.pt",
        config=cfg,
        rescale=False,
    )

    if result.used_fallback_composite:
        st.warning("RankNet model could not be loaded; used behavioral composite fallback.")

    rows = []
    for item in result.ranked:
        c = item.candidate
        profile = c.get("profile") or {}
        signals = c.get("redrob_signals") or {}
        sem_pct = int(round(item.bm25_score * 100))
        rows.append({
            "Rank": item.rank,
            "Candidate ID": item.candidate_id,
            "Title": str(profile.get("current_title") or "—")[:45],
            "Exp": f"{float(profile.get('years_of_experience') or 0):.1f} yrs",
            "Semantic Fit": f"Top {max(1, 100 - sem_pct)}%",
            "GitHub": int(signals.get("github_activity_score", -1)) if signals.get("github_activity_score", -1) >= 0 else "—",
            "Response Rate": f"{float(signals.get('recruiter_response_rate') or 0):.0%}",
            "Open to Work": "✅" if signals.get("open_to_work_flag") else "—",
            "Notice": f"{int(signals.get('notice_period_days') or 90)}d",
            "Score": item.score,
        })

    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button(
        label="⬇️ Download Results CSV",
        data=df.to_csv(index=False),
        file_name="ranksense_results.csv",
        mime="text/csv",
    )
