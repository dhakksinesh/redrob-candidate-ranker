from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path
from typing import Any

import streamlit as st

from scoring import CandidateResult, score_candidate, check_is_honeypot, consulting_only, is_academic_only, is_langchain_only, is_non_coding_manager

st.set_page_config(
    page_title="Redrob Candidate Ranker",
    page_icon="🎯",
    layout="wide",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=JetBrains+Mono&display=swap');

    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }

    .main-title {
        background: linear-gradient(135deg, #a55eea, #4b7bec);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.8rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }

    .subtitle {
        font-size: 1.1rem;
        color: #888;
        margin-bottom: 2rem;
    }

    .card {
        background: rgba(255, 255, 255, 0.03);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 1.2rem;
        margin-bottom: 1rem;
    }

    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #a55eea;
    }

    .metric-label {
        font-size: 0.9rem;
        color: #999;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-right: 0.4rem;
        margin-bottom: 0.4rem;
    }
    .badge-must {
        background-color: rgba(165, 94, 234, 0.2);
        color: #a55eea;
        border: 1px solid rgba(165, 94, 234, 0.4);
    }
    .badge-nice {
        background-color: rgba(75, 123, 236, 0.2);
        color: #4b7bec;
        border: 1px solid rgba(75, 123, 236, 0.4);
    }
    .badge-loc {
        background-color: rgba(32, 191, 107, 0.2);
        color: #20bf6b;
        border: 1px solid rgba(32, 191, 107, 0.4);
    }

    .timeline-item {
        border-left: 2px solid rgba(165, 94, 234, 0.4);
        margin-left: 10px;
        padding-left: 20px;
        position: relative;
        padding-bottom: 1.5rem;
    }

    .timeline-circle {
        width: 12px;
        height: 12px;
        background: #a55eea;
        border-radius: 50%;
        position: absolute;
        left: -7px;
        top: 5px;
    }

    .timeline-title {
        font-weight: 600;
        font-size: 1.05rem;
        color: #fff;
    }

    .timeline-company {
        font-size: 0.9rem;
        color: #a55eea;
        margin-bottom: 0.3rem;
    }

    .timeline-desc {
        font-size: 0.88rem;
        color: #ccc;
    }

    .cheat-section {
        background-color: rgba(0, 0, 0, 0.2);
        border-radius: 8px;
        padding: 0.8rem;
        margin-top: 0.8rem;
        border-left: 4px solid #a55eea;
    }

    .warning-text {
        color: #fc5c65;
        font-weight: 500;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_cached_candidates(path: str) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    if p.suffix == ".json":
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    with open(p, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_json_records(uploaded_file: Any | None, fallback_path: Path) -> list[dict[str, Any]]:
    if uploaded_file is None:
        return load_cached_candidates(str(fallback_path))

    raw = uploaded_file.read().decode("utf-8")
    name = uploaded_file.name.lower()
    if name.endswith(".json"):
        data = json.loads(raw)
        if isinstance(data, list):
            return data
        return [data]
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def rank_records(records: list[dict[str, Any]], limit: int) -> list[CandidateResult]:
    results = [score_candidate(record) for record in records]
    results.sort(key=lambda result: (-result.score, result.candidate_id))
    return results[:limit]


def csv_bytes(results: list[CandidateResult]) -> bytes:
    handle = io.StringIO()
    writer = csv.writer(handle)
    writer.writerow(["candidate_id", "rank", "score", "reasoning"])
    for rank, result in enumerate(results, start=1):
        writer.writerow([result.candidate_id, rank, f"{result.score:.6f}", result.reasoning])
    return handle.getvalue().encode("utf-8")


st.markdown("<div class='main-title'>Redrob Candidate Ranker</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>A recruiter-centric candidate ranker that evaluates full career histories, filters out honeypots, and generates structured reasoning for the Senior AI Engineer role.</div>", unsafe_allow_html=True)

col_sidebar, col_main = st.columns([1, 3])

with col_sidebar:
    st.markdown("### 📥 Input Panel")
    dataset_mode = st.radio("Candidate Database Source", ["Sandbox (50 profiles)", "Upload Sample", "Full Database (100K profiles)"])

    uploaded = None
    fallback_path = Path("dataset/sample_candidates.json")

    if dataset_mode == "Upload Sample":
        uploaded = st.file_uploader("Upload JSON/JSONL sample", type=["json", "jsonl"])
    elif dataset_mode == "Full Database (100K profiles)":
        fallback_path = Path("dataset/candidates.jsonl")
        st.info("⚠️ Streaming 100K profiles may take 3-5 seconds to load and score.")

    limit = st.slider("Shortlist Limit", min_value=5, max_value=100, value=25, step=5)

    st.markdown("---")
    st.markdown("### 🎯 Target Role Details")
    st.markdown("**Role:** `Senior AI Engineer` (Founding Team)")
    st.markdown("**Experience:** `5 - 9 Years` (Preferred)")
    st.markdown("**Location:** Noida/Pune Office Hubs")

    st.markdown("**Must Haves:**")
    st.markdown(
        """
        <span class='badge badge-must'>embeddings</span>
        <span class='badge badge-must'>vector databases</span>
        <span class='badge badge-must'>hybrid search</span>
        <span class='badge badge-must'>evaluation metrics</span>
        <span class='badge badge-must'>python</span>
        """,
        unsafe_allow_html=True
    )

    st.markdown("**Nice to Haves:**")
    st.markdown(
        """
        <span class='badge badge-nice'>llm finetuning</span>
        <span class='badge badge-nice'>learning to rank</span>
        <span class='badge badge-nice'>distributed systems</span>
        """,
        unsafe_allow_html=True
    )

try:
    records = read_json_records(uploaded, fallback_path)
except Exception as exc:
    st.error(f"Could not read candidates: {exc}")
    st.stop()

results = rank_records(records, limit)

with col_main:
    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    with m_col1:
        st.markdown(
            f"<div class='card'><div class='metric-label'>Scored Profiles</div><div class='metric-value'>{len(records)}</div></div>",
            unsafe_allow_html=True
        )
    with m_col2:
        top_cand_id = results[0].candidate_id if results else "N/A"
        st.markdown(
            f"<div class='card'><div class='metric-label'>Top Rank Candidate</div><div class='metric-value'>{top_cand_id}</div></div>",
            unsafe_allow_html=True
        )
    with m_col3:
        best_score = f"{results[0].score:.3f}" if results else "0.000"
        st.markdown(
            f"<div class='card'><div class='metric-label'>Highest Fit Score</div><div class='metric-value'>{best_score}</div></div>",
            unsafe_allow_html=True
        )
    with m_col4:
        active_count = sum(
            1 for c in records
            if c.get("redrob_signals", {}).get("open_to_work_flag")
        )
        st.markdown(
            f"<div class='card'><div class='metric-label'>Open to Work</div><div class='metric-value'>{active_count}</div></div>",
            unsafe_allow_html=True
        )

    st.markdown("### 🏆 Candidate Shortlist")

    rows = []
    for rank, result in enumerate(results, start=1):
        cand = next(r for r in records if r["candidate_id"] == result.candidate_id)
        profile = cand.get("profile", {})
        signals = cand.get("redrob_signals", {})

        status_tag = "✅ Valid"
        if check_is_honeypot(cand):
            status_tag = "🚨 Suspected Honeypot"
        elif consulting_only(cand):
            status_tag = "⚠️ Consulting-Only"
        elif is_academic_only(cand):
            status_tag = "🏫 Academic-Only"
        elif is_non_coding_manager(cand):
            status_tag = "💼 Non-Coding Manager"

        rows.append(
            {
                "Rank": rank,
                "Candidate ID": result.candidate_id,
                "Headline": profile.get("headline", ""),
                "Location": f"{profile.get('location', '')}, {profile.get('country', '')}",
                "Experience (Yrs)": profile.get("years_of_experience", 0),
                "Fit Score": result.score,
                "Status Flag": status_tag,
            }
        )

    st.dataframe(rows, use_container_width=True, hide_index=True)

    st.download_button(
        "📥 Export Shortlist to CSV",
        data=csv_bytes(results),
        file_name="redrob_talent_shortlist.csv",
        mime="text/csv",
    )

    st.markdown("---")

    if results:
        st.markdown("### 🔍 Candidate Profile Inspector")
        selected_id = st.selectbox("Select Candidate to Inspect", [res.candidate_id for res in results])

        selected_res = next(res for res in results if res.candidate_id == selected_id)
        selected_cand = next(r for r in records if r["candidate_id"] == selected_id)

        prof = selected_cand.get("profile", {})
        sig = selected_cand.get("redrob_signals", {})
        edu = selected_cand.get("education", [])
        career = selected_cand.get("career_history", [])
        skills = selected_cand.get("skills", [])

        det_col1, det_col2 = st.columns([1, 2])

        with det_col1:
            st.markdown(f"#### Profile Summary")
            st.markdown(f"**Name:** Anonymized Candidate (`{selected_id}`)")
            st.markdown(f"**Current Title:** {prof.get('current_title', 'Not Listed')}")
            st.markdown(f"**Current Industry:** {prof.get('current_industry', 'Not Listed')}")
            st.markdown(f"**Location:** {prof.get('location', '')}, {prof.get('country', '')}")
            st.markdown(f"**Years of Exp:** {prof.get('years_of_experience', 0)} years")
            st.markdown(f"**Stated Notice Period:** `{sig.get('notice_period_days', 0)} days`")
            st.markdown(f"**Preferred Work Mode:** `{str(sig.get('preferred_work_mode', '')).upper()}`")

            st.markdown("#### Scorer Weight Breakdown")
            st.bar_chart(selected_res.breakdown)

            st.markdown("#### Platform Activity Metrics")
            st.write(f"📈 **Profile Completeness:** {sig.get('profile_completeness_score', 0)}%")
            st.write(f"📨 **Recruiter Response Rate:** {sig.get('recruiter_response_rate', 0.0)*100:.1f}%")
            st.write(f"⏱️ **Avg Response Speed:** {sig.get('avg_response_time_hours', 0):.1f} hours")
            st.write(f"👨‍💻 **GitHub Activity Score:** {sig.get('github_activity_score', 0)}")
            st.write(f"🗳️ **Interview Completion Rate:** {sig.get('interview_completion_rate', 0.0)*100:.1f}%")

        with det_col2:
            st.markdown("#### 💼 Chronological Career History")

            for role in career:
                st.markdown(
                    f"""
                    <div class='timeline-item'>
                        <div class='timeline-circle'></div>
                        <div class='timeline-title'>{role.get('title')}</div>
                        <div class='timeline-company'>{role.get('company')} ({role.get('duration_months')} months) | {role.get('industry')}</div>
                        <div class='timeline-desc'>{role.get('description')}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            st.markdown("#### 🎓 Education & Credentials")
            for deg in edu:
                tier_badge = f"<span class='badge badge-loc'>{deg.get('tier')}</span>" if deg.get('tier') else ""
                st.markdown(
                    f"**{deg.get('degree')} in {deg.get('field_of_study')}** — {deg.get('institution')} ({deg.get('start_year')}-{deg.get('end_year')}) {tier_badge}",
                    unsafe_allow_html=True
                )

            st.markdown("#### 📝 Recruiter Cheat Sheet")

            if check_is_honeypot(selected_cand):
                st.error("🚨 **CRITICAL WARNING**: Profile contains impossible logical contradictions (e.g. skills claimed longer than career experience, or roles started before company founding). Suspected honeypot. Recommendation: **Disqualify immediately.**")

            strengths = []
            if selected_res.breakdown["career"] >= 0.65:
                strengths.append("Demonstrates solid, long-term hands-on experience in relevance, retrieval, or ranking pipelines.")
            if selected_res.breakdown["product"] >= 0.5:
                strengths.append("Substantial history of deploying software within scaling product companies rather than consulting services.")
            if selected_res.breakdown["evaluation"] >= 0.5:
                strengths.append("Highly familiar with indexing and offline-to-online retrieval evaluation metrics (NDCG, MAP).")
            if sig.get("open_to_work_flag") and sig.get("notice_period_days", 90) <= 30:
                strengths.append("High availability: marked 'Open to work' and has an immediate notice period under 30 days.")

            st.markdown("**Top Reasons to Hire:**")
            if strengths:
                for st_point in strengths:
                    st.markdown(f"- ✅ {st_point}")
            else:
                st.markdown("- Adjacent technical skills and platform indicators match role basics.")

            watchouts = []
            if consulting_only(selected_cand):
                watchouts.append("Candidate career history is entirely within service-consulting firms. May need training to adapt to product-first velocity.")
            if is_academic_only(selected_cand):
                watchouts.append("Purely academic research and laboratory history with no visible corporate software deployment.")
            if is_non_coding_manager(selected_cand):
                watchouts.append("Senior candidate whose current 18+ month role indicates pure management/architecture without writing active code.")
            if is_langchain_only(selected_cand):
                watchouts.append("Stated ML experience consists purely of calling APIs with wrapper frameworks (LangChain) under 12 months, lacking ML depth.")
            if sig.get("notice_period_days", 0) >= 90:
                watchouts.append(f"Long notice period ({sig.get('notice_period_days')} days) may slow down time-to-hire.")
            if sig.get("recruiter_response_rate", 1.0) < 0.2:
                watchouts.append("Very low platform recruiter response rate. Risk of candidate ghosting.")

            st.markdown("**Watch Outs & Risks:**")
            if watchouts:
                for w_point in watchouts:
                    st.markdown(f"- ⚠️ <span class='warning-text'>{w_point}</span>", unsafe_allow_html=True)
            else:
                st.markdown("- No major risks or flags detected in career timeline or logistics.")

            st.markdown("**Suggested Interview Questions:**")
            questions = []
            if strengths:
                questions.append("Can you explain how you managed index drift or evaluated offline search relevance in one of your shipped ranking systems?")
            if consulting_only(selected_cand):
                questions.append("How do you expect your day-to-day workflow to shift when moving from a large IT consulting environment to a fast-paced, shipping-first founding team?")
            if is_non_coding_manager(selected_cand):
                questions.append("Since you've primarily architected systems and led teams recently, how do you feel about roll-up-your-sleeves, hands-on coding (which is 80% of this role)?")
            if is_langchain_only(selected_cand):
                questions.append("Beyond calling OpenAI endpoints via frameworks like LangChain, have you built custom architectures, worked with dense vector models, or evaluated retrieval quality?")
            if not questions:
                questions.append("Tell us about a time you shipped an embeddings-based search system and how you measured its quality under real user traffic.")

            for idx, q in enumerate(questions, start=1):
                st.markdown(f"*{idx}. {q}*")
