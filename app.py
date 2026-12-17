import os
import re
from typing import Optional

import streamlit as st
from groq import Groq

from workflow import (
    PipelineStageError,
    StudyPackContext,
    build_bundle_zip,
    format_assessment_markdown,
    run_stage_1_planning,
    run_stage_2_content,
    run_stage_3_assessment,
    run_stage_4_review,
    run_stage_5_refinement,
)


def get_groq_api_key() -> str:
    """Safely retrieve Groq API key from Streamlit Secrets or environment variables."""
    try:
        if "GROQ_API_KEY" in st.secrets:
            return st.secrets["GROQ_API_KEY"]
    except Exception:
        pass
    return os.environ.get("GROQ_API_KEY", "")


# ==============================================================================
# STREAMLIT PAGE CONFIG & SESSION STATE INITIALIZATION
# ==============================================================================
st.set_page_config(page_title="Groq Multi-Stage Study-Pack Generator", page_icon="⚡", layout="wide")

st.title("⚡ Multi-Stage AI Study-Pack Generator (Groq + Streamlit)")
st.caption(
    "Decomposes personalized study-pack generation into **Planning → Content Generation → Assessment → Review → Refinement** "
    "with explicit context passing, independent QA critique, and stage-level error recovery."
)

if "pipeline_ctx" not in st.session_state:
    st.session_state.pipeline_ctx = None


# ==============================================================================
# SIDEBAR CONFIGURATION
# ==============================================================================
with st.sidebar:
    st.header("⚙️ Groq Workflow Settings")
    groq_api_key = st.text_input(
        "Groq API Key",
        value=get_groq_api_key(),
        type="password",
        help="Get your key at console.groq.com/keys or set GROQ_API_KEY in Streamlit Secrets.",
    )

    generator_model = st.selectbox(
        "Primary Generator Model (Stages 1, 2, 3, 5)",
        options=[
            "llama-3.3-70b-versatile",
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
            "llama-3.1-8b-instant",
        ],
        index=0,
    )

    critic_model = st.selectbox(
        "QA Critic / Reviewer Model (Stage 4)",
        options=[
            "openai/gpt-oss-120b",
            "llama-3.3-70b-versatile",
            "openai/gpt-oss-20b",
        ],
        index=0,
    )

    max_retries = st.slider("Max Retries per Stage", min_value=1, max_value=5, value=3)

    st.divider()
    st.markdown("**5-Stage AI Workflow**")
    st.markdown(
        "1. **Planning:** Bloom objectives & timed modules\n"
        "2. **Content:** Tailored study notes & examples\n"
        "3. **Assessment:** MCQs, short-answer & rubric\n"
        "4. **Review:** Independent pedagogical QA critic\n"
        "5. **Refinement:** Critique-driven final pack"
    )


# ==============================================================================
# LEARNER PROFILE INPUT FORM
# ==============================================================================
with st.form("learner_profile_form"):
    st.subheader("1. Configure Learner Profile")
    col1, col2 = st.columns(2)
    with col1:
        topic = st.text_input(
            "Study Topic / Subject *",
            placeholder="e.g., Dijkstra's Shortest Path Algorithm, REST API Security, Neural Backpropagation",
        )
        level = st.selectbox(
            "Learner Skill / Academic Level",
            options=[
                "Beginner (Foundational Intuition)",
                "Undergraduate / Intermediate",
                "Advanced / Technical Interview & Exam Prep",
            ],
            index=1,
        )
    with col2:
        learning_style = st.selectbox(
            "Preferred Pedagogical Style",
            options=[
                "Step-by-step decomposition with relatable analogies",
                "Code-first hands-on examples & edge cases",
                "Structured tables, comparisons & concise exam notes",
                "First-principles theoretical rigor & derivations",
            ],
            index=0,
        )
        duration = st.selectbox(
            "Target Study Session Budget",
            options=[
                "30 minutes (Quick Crash Pack)",
                "60 minutes (Standard Deep Dive)",
                "3 hours (Comprehensive Module)",
            ],
            index=1,
        )

    focus_areas = st.text_input(
        "Specific Focus Areas or Weak Spots (optional)",
        placeholder="e.g., Time complexity analysis, priority queue implementation, common exam traps",
    )

    btn_col1, btn_col2 = st.columns([3, 1])
    with btn_col1:
        start_btn = st.form_submit_button("🚀 Run Full 5-Stage AI Workflow", type="primary", use_container_width=True)
    with btn_col2:
        resume_btn = st.form_submit_button("🔄 Resume Failed Stage", use_container_width=True)


# ==============================================================================
# CHECKPOINTED PIPELINE ORCHESTRATOR
# ==============================================================================
def execute_workflow(ctx: StudyPackContext, api_key: str, gen_model: str, rev_model: str, retries: int) -> None:
    """Executes incomplete workflow stages sequentially while checkpointing state after each stage."""
    client = Groq(api_key=api_key)

    stages = [
        ("planning", "Stage 1/5: Designing Curriculum Plan...", lambda c: run_stage_1_planning(c, client, gen_model, retries)),
        ("content", "Stage 2/5: Generating Tailored Study Content...", lambda c: run_stage_2_content(c, client, gen_model, retries)),
        ("assessment", "Stage 3/5: Creating Calibrated Assessments & Rubrics...", lambda c: run_stage_3_assessment(c, client, gen_model, retries)),
        ("review", "Stage 4/5: Running Independent QA Critic Review...", lambda c: run_stage_4_review(c, client, rev_model, retries)),
        ("refinement", "Stage 5/5: Applying QA Feedback & Refining Final Study Pack...", lambda c: run_stage_5_refinement(c, client, gen_model, retries)),
    ]

    with st.status("Executing Multi-Stage Groq AI Workflow...", expanded=True) as status_box:
        for stage_key, label, runner in stages:
            if ctx.stage_status.get(stage_key) == "completed":
                st.write(f"✅ **{stage_key.capitalize()}** already completed (loaded from checkpoint).")
                continue

            st.write(f"⏳ {label}")
            try:
                ctx = runner(ctx)
                st.session_state.pipeline_ctx = ctx
                st.write(f"✅ **{stage_key.capitalize()}** completed.")
            except PipelineStageError as pse:
                ctx.stage_status[stage_key] = "failed"
                ctx.errors.append({"stage": stage_key, "error": pse.message})
                st.session_state.pipeline_ctx = ctx
                status_box.update(label=f"Workflow paused at {stage_key.capitalize()} stage", state="error")
                st.error(f"**{pse.stage.upper()} Error:** {pse.message}")
                if pse.recoverable:
                    st.info("Earlier completed stages are checkpointed. Click **Resume Failed Stage** to continue.")
                return
            except Exception as unexpected:
                ctx.stage_status[stage_key] = "failed"
                ctx.errors.append({"stage": stage_key, "error": str(unexpected)})
                st.session_state.pipeline_ctx = ctx
                status_box.update(label=f"Unexpected error in {stage_key.capitalize()}", state="error")
                st.error(f"Unexpected error in {stage_key}: {unexpected}")
                return

        status_box.update(label="All 5 Groq AI Workflow Stages Completed!", state="complete")


if start_btn:
    if not groq_api_key:
        st.error("Please enter your Groq API Key in the sidebar (or configure `GROQ_API_KEY` in Streamlit Secrets).")
        st.stop()
    if not topic.strip():
        st.warning("Please enter a Study Topic before running the workflow.")
        st.stop()

    new_ctx = StudyPackContext(
        learner_profile={
            "topic": topic.strip(),
            "level": level,
            "learning_style": learning_style,
            "duration": duration,
            "focus_areas": focus_areas.strip(),
        }
    )
    st.session_state.pipeline_ctx = new_ctx
    execute_workflow(new_ctx, groq_api_key, generator_model, critic_model, max_retries)

elif resume_btn:
    if not groq_api_key:
        st.error("Please enter your Groq API Key in the sidebar.")
        st.stop()
    if st.session_state.pipeline_ctx is None:
        st.warning("No active workflow checkpoint found. Click **Run Full 5-Stage AI Workflow** first.")
        st.stop()
    execute_workflow(st.session_state.pipeline_ctx, groq_api_key, generator_model, critic_model, max_retries)


# ==============================================================================
# RESULTS DASHBOARD & ARTIFACT DOWNLOADS
# ==============================================================================
ctx: Optional[StudyPackContext] = st.session_state.pipeline_ctx

if ctx is not None:
    st.divider()
    st.subheader("2. Workflow Stage Telemetry")

    stage_cols = st.columns(5)
    stage_labels = [
        ("planning", "1. Planning"),
        ("content", "2. Content"),
        ("assessment", "3. Assessment"),
        ("review", "4. QA Review"),
        ("refinement", "5. Refinement"),
    ]
    status_icons = {"completed": "✅ Done", "failed": "❌ Failed", "pending": "⏳ Pending"}

    for col, (key, title) in zip(stage_cols, stage_labels):
        state = ctx.stage_status.get(key, "pending")
        col.metric(label=title, value=status_icons.get(state, state))

    if ctx.final_study_pack:
        safe_slug = re.sub(r"[^a-z0-9]+", "_", ctx.learner_profile["topic"].lower()).strip("_") or "study_pack"
        dl1, dl2, dl3 = st.columns(3)
        with dl1:
            st.download_button(
                "📄 Download Final Study Pack (.md)",
                data=ctx.final_study_pack,
                file_name=f"{safe_slug}_study_pack.md",
                mime="text/markdown",
                use_container_width=True,
            )
        with dl2:
            st.download_button(
                "📦 Download Full Stage Bundle (.zip)",
                data=build_bundle_zip(ctx),
                file_name=f"{safe_slug}_full_bundle.zip",
                mime="application/zip",
                use_container_width=True,
            )
        with dl3:
            st.download_button(
                "🧾 Download Context & Trace (.json)",
                data=ctx.to_json(),
                file_name=f"{safe_slug}_context_trace.json",
                mime="application/json",
                use_container_width=True,
            )

    tab_final, tab_plan, tab_drafts, tab_review, tab_context = st.tabs(
        [
            "✨ Final Refined Study Pack",
            "🗺️ Stage 1: Curriculum Plan",
            "📝 Stages 2 & 3: Draft Content & Quiz",
            "🔍 Stage 4: QA Critic Report",
            "🧬 Context Passing & Error Logs",
        ]
    )

    with tab_final:
        if ctx.final_study_pack:
            st.markdown(ctx.final_study_pack)
        else:
            st.info("Final refined study pack will appear here once Stage 5 completes.")

    with tab_plan:
        if ctx.plan:
            st.markdown(f"### {ctx.plan.get('pack_title', 'Study Plan')}")
            st.write("**Prerequisites:**", ", ".join(ctx.plan.get("prerequisites", [])))
            st.markdown("**Learning Objectives:**")
            for obj in ctx.plan.get("learning_objectives", []):
                st.markdown(f"- {obj}")
            st.markdown("**Curriculum Modules:**")
            st.json(ctx.plan.get("modules", []))
        else:
            st.info("Stage 1 plan not generated yet.")

    with tab_drafts:
        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("### Stage 2: Raw Content Draft")
            if ctx.content_markdown:
                st.markdown(ctx.content_markdown)
            else:
                st.info("Stage 2 content not generated yet.")
        with c_right:
            st.markdown("### Stage 3: Generated Assessment")
            if ctx.assessment:
                st.markdown(format_assessment_markdown(ctx.assessment))
            else:
                st.info("Stage 3 assessment not generated yet.")

    with tab_review:
        if ctx.review_report:
            score = ctx.review_report.get("quality_score", "N/A")
            st.metric("Pedagogical QA Score", f"{score} / 100")
            r1, r2 = st.columns(2)
            with r1:
                st.markdown("**Strengths Identified**")
                for s in ctx.review_report.get("strengths", []):
                    st.markdown(f"- ✅ {s}")
                st.markdown("**Issues Flagged**")
                for issue in ctx.review_report.get("issues_found", []):
                    st.markdown(f"- ⚠️ {issue}")
            with r2:
                st.markdown("**Refinement Directives Passed to Stage 5**")
                for directive in ctx.review_report.get("refinement_directives", []):
                    st.markdown(f"- 🛠️ {directive}")
        else:
            st.info("Stage 4 QA review report not generated yet.")

    with tab_context:
        st.markdown("### Stage Execution Telemetry")
        if ctx.execution_trace:
            st.dataframe(ctx.execution_trace, use_container_width=True)
        if ctx.errors:
            st.markdown("### Handled Stage Errors")
            st.json(ctx.errors)
        st.markdown("### Full Serialized `StudyPackContext` State")
        st.code(ctx.to_json(), language="json")
