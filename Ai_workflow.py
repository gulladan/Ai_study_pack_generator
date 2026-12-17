import io
import json
import re
import time
import zipfile
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    Groq,
    RateLimitError,
)


# ==============================================================================
# 1. DATA CONTRACT: EXPLICIT CONTEXT OBJECT PASSED ACROSS ALL STAGES
# ==============================================================================
@dataclass
class StudyPackContext:
    """Shared state container passed sequentially through the 5-stage AI pipeline."""

    learner_profile: Dict[str, Any]
    plan: Optional[Dict[str, Any]] = None
    content_markdown: Optional[str] = None
    assessment: Optional[Dict[str, Any]] = None
    review_report: Optional[Dict[str, Any]] = None
    final_study_pack: Optional[str] = None
    stage_status: Dict[str, str] = field(
        default_factory=lambda: {
            "planning": "pending",
            "content": "pending",
            "assessment": "pending",
            "review": "pending",
            "refinement": "pending",
        }
    )
    execution_trace: List[Dict[str, Any]] = field(default_factory=list)
    errors: List[Dict[str, str]] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, ensure_ascii=False)


# ==============================================================================
# 2. RESILIENT GROQ CLIENT & STRUCTURED OUTPUT PARSING (ERROR HANDLING LAYER)
# ==============================================================================
class PipelineStageError(Exception):
    """Raised when a workflow stage fails after exhausting retries or hits a fatal error."""

    def __init__(self, stage: str, message: str, recoverable: bool = True):
        self.stage = stage
        self.message = message
        self.recoverable = recoverable
        super().__init__(f"[{stage.upper()}] {message}")


def call_groq_with_retry(
    client: Groq,
    model: str,
    system_prompt: str,
    user_prompt: str,
    stage_name: str,
    temperature: float = 0.4,
    max_tokens: int = 2400,
    max_retries: int = 3,
    json_mode: bool = False,
) -> Tuple[str, int]:
    """
    Executes a Groq chat completion request with exponential backoff retry handling.
    Returns (response_text, attempts_used).
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    request_kwargs: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        request_kwargs["response_format"] = {"type": "json_object"}

    last_error = ""
    for attempt in range(1, max_retries + 1):
        try:
            response = client.chat.completions.create(**request_kwargs)
            content = response.choices[0].message.content
            if not content or not content.strip():
                raise ValueError("Groq model returned an empty response.")
            return content.strip(), attempt

        except AuthenticationError as auth_err:
            raise PipelineStageError(
                stage_name,
                "Groq authentication failed (401). Verify your GROQ_API_KEY in Streamlit Secrets or the sidebar.",
                recoverable=False,
            ) from auth_err

        except RateLimitError as rate_err:
            last_error = f"Rate limit exceeded (429): {rate_err}"
            if attempt < max_retries:
                time.sleep(2 ** (attempt - 1))

        except (APITimeoutError, APIConnectionError) as net_err:
            last_error = f"Network/Timeout error: {net_err}"
            if attempt < max_retries:
                time.sleep(2 ** (attempt - 1))

        except APIStatusError as status_err:
            last_error = f"Groq API HTTP {status_err.status_code}: {status_err.message}"
            if status_err.status_code in (400, 403, 404):
                raise PipelineStageError(
                    stage_name,
                    f"Non-recoverable Groq API error ({status_err.status_code}): {status_err.message}",
                    recoverable=False,
                ) from status_err
            if attempt < max_retries:
                time.sleep(2 ** (attempt - 1))

        except Exception as err:
            last_error = str(err)
            if attempt < max_retries:
                time.sleep(2 ** (attempt - 1))

    raise PipelineStageError(
        stage_name,
        f"Stage failed after {max_retries} attempts. Last error: {last_error}",
        recoverable=True,
    )


def parse_json_with_fallback(
    raw_text: str,
    required_keys: List[str],
    fallback_factory: Callable[[str], Dict[str, Any]],
) -> Tuple[Dict[str, Any], bool]:
    """
    Extracts and validates JSON from LLM output.
    Returns (parsed_dict, used_fallback).
    """
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"(\{.*\})", cleaned, re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(1)

    try:
        data = json.loads(cleaned)
        if isinstance(data, dict) and all(k in data for k in required_keys):
            return data, False
    except json.JSONDecodeError:
        pass

    return fallback_factory(raw_text), True


# ==============================================================================
# 3. MULTI-STAGE AI WORKFLOW (PLAN -> CONTENT -> ASSESSMENT -> REVIEW -> REFINE)
# ==============================================================================
def run_stage_1_planning(
    ctx: StudyPackContext, client: Groq, model: str, max_retries: int
) -> StudyPackContext:
    """Stage 1: Decompose learner profile into a structured pedagogical plan."""
    stage = "planning"
    t0 = time.time()
    profile = ctx.learner_profile

    system_prompt = (
        "You are an expert Curriculum Architect. Output ONLY valid JSON (no markdown prose outside JSON) "
        "with exact keys: 'pack_title' (str), 'target_level' (str), 'estimated_duration' (str), "
        "'prerequisites' (list of str), 'learning_objectives' (list of str), and "
        "'modules' (list of objects with 'module_id', 'title', 'time_minutes', 'key_concepts', 'teaching_strategy')."
    )
    user_prompt = (
        f"Design a personalized study-pack blueprint in JSON for:\n"
        f"- Topic: {profile['topic']}\n"
        f"- Learner Level: {profile['level']}\n"
        f"- Preferred Learning Style: {profile['learning_style']}\n"
        f"- Study Time Budget: {profile['duration']}\n"
        f"- Specific Focus / Weak Areas: {profile['focus_areas'] or 'General mastery'}\n"
        "Ensure module times sum closely to the study budget and objectives follow Bloom's taxonomy."
    )

    raw_out, attempts = call_groq_with_retry(
        client,
        model,
        system_prompt,
        user_prompt,
        stage,
        temperature=0.3,
        max_tokens=1500,
        max_retries=max_retries,
        json_mode=True,
    )

    def fallback_plan(text: str) -> Dict[str, Any]:
        return {
            "pack_title": f"Personalized Study Pack: {profile['topic']}",
            "target_level": profile["level"],
            "estimated_duration": profile["duration"],
            "prerequisites": ["Foundational familiarity with core terminology"],
            "learning_objectives": [
                f"Understand core principles of {profile['topic']}",
                f"Apply {profile['topic']} techniques to practical problems",
                f"Evaluate common pitfalls and edge cases in {profile['topic']}",
            ],
            "modules": [
                {
                    "module_id": "M1",
                    "title": f"Core Foundations of {profile['topic']}",
                    "time_minutes": 25,
                    "key_concepts": [profile["topic"], "Core definitions", "Mental model"],
                    "teaching_strategy": profile["learning_style"],
                },
                {
                    "module_id": "M2",
                    "title": "Applied Practice & Worked Walkthroughs",
                    "time_minutes": 35,
                    "key_concepts": ["Step-by-step application", "Common mistakes"],
                    "teaching_strategy": profile["learning_style"],
                },
            ],
            "raw_fallback_notes": text[:500],
        }

    plan_data, used_fallback = parse_json_with_fallback(
        raw_out,
        required_keys=["pack_title", "learning_objectives", "modules"],
        fallback_factory=fallback_plan,
    )

    ctx.plan = plan_data
    ctx.stage_status[stage] = "completed"
    ctx.execution_trace.append(
        {
            "stage": "1. Planning",
            "model": model,
            "attempts": attempts,
            "fallback_used": used_fallback,
            "duration_sec": round(time.time() - t0, 2),
            "summary": f"Planned {len(plan_data.get('modules', []))} modules & {len(plan_data.get('learning_objectives', []))} objectives.",
        }
    )
    return ctx


def run_stage_2_content(
    ctx: StudyPackContext, client: Groq, model: str, max_retries: int
) -> StudyPackContext:
    """Stage 2: Generate tailored instructional content strictly grounded in Stage 1 Plan."""
    stage = "content"
    t0 = time.time()
    if not ctx.plan:
        raise PipelineStageError(stage, "Missing upstream context: Stage 1 Plan is empty.", recoverable=False)

    profile = ctx.learner_profile
    system_prompt = (
        "You are an expert Educator and Technical Author. Generate clear, deeply engaging study material "
        "in structured Markdown. Strictly cover every module and learning objective from the provided Curriculum Plan, "
        "adapted to the learner's level and preferred style. Include intuition/analogies, structured explanations, "
        "worked examples, summary comparison tables where helpful, and common misconceptions to avoid."
    )
    user_prompt = (
        f"LEARNER PROFILE:\n{json.dumps(profile, indent=2)}\n\n"
        f"STAGE 1 CURRICULUM PLAN (CONTEXT):\n{json.dumps(ctx.plan, indent=2)}\n\n"
        "Write the complete, self-contained Study Notes following the plan above."
    )

    content_md, attempts = call_groq_with_retry(
        client,
        model,
        system_prompt,
        user_prompt,
        stage,
        temperature=0.45,
        max_tokens=3000,
        max_retries=max_retries,
        json_mode=False,
    )

    ctx.content_markdown = content_md
    ctx.stage_status[stage] = "completed"
    ctx.execution_trace.append(
        {
            "stage": "2. Content Generation",
            "model": model,
            "attempts": attempts,
            "fallback_used": False,
            "duration_sec": round(time.time() - t0, 2),
            "summary": f"Generated {len(content_md.split())} words of personalized study notes.",
        }
    )
    return ctx


def run_stage_3_assessment(
    ctx: StudyPackContext, client: Groq, model: str, max_retries: int
) -> StudyPackContext:
    """Stage 3: Generate diagnostic & formative assessments mapped to Plan + Content."""
    stage = "assessment"
    t0 = time.time()
    if not ctx.plan or not ctx.content_markdown:
        raise PipelineStageError(stage, "Missing upstream context: Plan or Content is empty.", recoverable=False)

    system_prompt = (
        "You are an Assessment & Psychometrics Specialist. Output ONLY valid JSON with exact keys: "
        "'mcqs' (list of 4 objects: 'question', 'options' [list of 4 strings], 'correct_answer', 'explanation', 'objective_mapped'), "
        "'short_answer' (list of 2 objects: 'question', 'model_answer', 'grading_rubric'), and "
        "'applied_challenge' (object: 'scenario', 'task', 'solution_walkthrough')."
    )
    user_prompt = (
        f"LEARNER LEVEL: {ctx.learner_profile['level']}\n"
        f"LEARNING OBJECTIVES:\n{json.dumps(ctx.plan.get('learning_objectives', []), indent=2)}\n\n"
        f"STUDY CONTENT EXCERPT:\n{ctx.content_markdown[:5000]}\n\n"
        "Generate calibrated assessment items in JSON that directly test the learning objectives and concepts taught in the study content."
    )

    raw_out, attempts = call_groq_with_retry(
        client,
        model,
        system_prompt,
        user_prompt,
        stage,
        temperature=0.35,
        max_tokens=2200,
        max_retries=max_retries,
        json_mode=True,
    )

    def fallback_assessment(text: str) -> Dict[str, Any]:
        return {
            "mcqs": [
                {
                    "question": f"Which statement best captures a core principle of {ctx.learner_profile['topic']}?",
                    "options": [
                        "A) It relies on structured decomposition and clear constraints",
                        "B) It avoids verification and validation steps",
                        "C) It applies only to trivial single-step problems",
                        "D) None of the above",
                    ],
                    "correct_answer": "A",
                    "explanation": "Structured decomposition is fundamental to mastering the topic.",
                    "objective_mapped": "Objective 1",
                }
            ],
            "short_answer": [
                {
                    "question": f"Explain the primary workflow or mechanism of {ctx.learner_profile['topic']} in your own words.",
                    "model_answer": f"A complete answer defines core components of {ctx.learner_profile['topic']} and explains how they interact.",
                    "grading_rubric": "2 pts for accurate definition, 2 pts for interaction mechanism, 1 pt for example.",
                }
            ],
            "applied_challenge": {
                "scenario": f"You are tasked with applying {ctx.learner_profile['topic']} to a realistic case.",
                "task": "Outline your step-by-step approach and identify one major edge case.",
                "solution_walkthrough": text[:800],
            },
        }

    assessment_data, used_fallback = parse_json_with_fallback(
        raw_out,
        required_keys=["mcqs", "short_answer", "applied_challenge"],
        fallback_factory=fallback_assessment,
    )

    ctx.assessment = assessment_data
    ctx.stage_status[stage] = "completed"
    ctx.execution_trace.append(
        {
            "stage": "3. Assessment",
            "model": model,
            "attempts": attempts,
            "fallback_used": used_fallback,
            "duration_sec": round(time.time() - t0, 2),
            "summary": f"Built {len(assessment_data.get('mcqs', []))} MCQs, {len(assessment_data.get('short_answer', []))} short-answer prompts & 1 applied challenge.",
        }
    )
    return ctx


def run_stage_4_review(
    ctx: StudyPackContext, client: Groq, critic_model: str, max_retries: int
) -> StudyPackContext:
    """Stage 4: Pedagogical QA Critic auditing alignment, accuracy, clarity, and rigor."""
    stage = "review"
    t0 = time.time()
    if not (ctx.plan and ctx.content_markdown and ctx.assessment):
        raise PipelineStageError(stage, "Missing upstream artifacts required for QA Review.", recoverable=False)

    system_prompt = (
        "You are a Senior Pedagogical Quality Assurance Reviewer. Audit the generated Study Plan, Study Content, "
        "and Assessment against the Learner Profile. Output ONLY valid JSON with exact keys: "
        "'quality_score' (int 1-100), 'objective_coverage_ok' (bool), 'difficulty_calibrated' (bool), "
        "'strengths' (list of str), 'issues_found' (list of str), and "
        "'refinement_directives' (list of specific, actionable edits for the final editor)."
    )
    user_prompt = (
        f"LEARNER PROFILE:\n{json.dumps(ctx.learner_profile, indent=2)}\n\n"
        f"PLAN OBJECTIVES:\n{json.dumps(ctx.plan.get('learning_objectives', []), indent=2)}\n\n"
        f"CONTENT DRAFT:\n{ctx.content_markdown[:4500]}\n\n"
        f"ASSESSMENT DRAFT:\n{json.dumps(ctx.assessment, indent=2)[:2800]}\n\n"
        "Critically evaluate factual clarity, alignment between notes and quiz questions, and tone calibration in JSON."
    )

    raw_out, attempts = call_groq_with_retry(
        client,
        critic_model,
        system_prompt,
        user_prompt,
        stage,
        temperature=0.2,
        max_tokens=1400,
        max_retries=max_retries,
        json_mode=True,
    )

    def fallback_review(text: str) -> Dict[str, Any]:
        return {
            "quality_score": 85,
            "objective_coverage_ok": True,
            "difficulty_calibrated": True,
            "strengths": ["Clear modular progression", "Aligned practice questions"],
            "issues_found": ["Could benefit from a concise quick-reference cheat sheet before the assessment"],
            "refinement_directives": [
                "Add a Quick-Reference Cheat Sheet section before the practice assessment.",
                "Ensure every MCQ explanation explicitly references the underlying concept.",
            ],
            "raw_critic_notes": text[:400],
        }

    review_data, used_fallback = parse_json_with_fallback(
        raw_out,
        required_keys=["quality_score", "strengths", "issues_found", "refinement_directives"],
        fallback_factory=fallback_review,
    )

    ctx.review_report = review_data
    ctx.stage_status[stage] = "completed"
    ctx.execution_trace.append(
        {
            "stage": "4. Review (QA Critic)",
            "model": critic_model,
            "attempts": attempts,
            "fallback_used": used_fallback,
            "duration_sec": round(time.time() - t0, 2),
            "summary": f"QA Score: {review_data.get('quality_score', 'N/A')}/100 | {len(review_data.get('refinement_directives', []))} refinement directives.",
        }
    )
    return ctx


def format_assessment_markdown(assessment: Dict[str, Any]) -> str:
    """Deterministic helper converting structured assessment JSON into clean Markdown."""
    lines = ["## Practice Assessment & Answer Key\n", "### Part A: Multiple-Choice Questions\n"]
    for idx, mcq in enumerate(assessment.get("mcqs", []), start=1):
        lines.append(f"**Q{idx}. {mcq.get('question', '')}**")
        for opt in mcq.get("options", []):
            lines.append(f"- {opt}")
        lines.append(
            f"\n> **Answer:** {mcq.get('correct_answer', '')} — *{mcq.get('explanation', '')}*\n"
        )

    lines.append("### Part B: Short-Answer Questions\n")
    for idx, sa in enumerate(assessment.get("short_answer", []), start=1):
        lines.append(f"**Q{idx}. {sa.get('question', '')}**")
        lines.append(f"- **Model Answer:** {sa.get('model_answer', '')}")
        lines.append(f"- **Rubric:** {sa.get('grading_rubric', '')}\n")

    challenge = assessment.get("applied_challenge", {})
    if challenge:
        lines.append("### Part C: Applied Mastery Challenge\n")
        lines.append(f"**Scenario:** {challenge.get('scenario', '')}\n")
        lines.append(f"**Task:** {challenge.get('task', '')}\n")
        lines.append(f"**Solution Walkthrough:**\n{challenge.get('solution_walkthrough', '')}\n")

    return "\n".join(lines)


def run_stage_5_refinement(
    ctx: StudyPackContext, client: Groq, model: str, max_retries: int
) -> StudyPackContext:
    """Stage 5: Apply QA Critic directives to synthesize the final cohesive Study Pack."""
    stage = "refinement"
    t0 = time.time()
    if not (ctx.plan and ctx.content_markdown and ctx.assessment and ctx.review_report):
        raise PipelineStageError(stage, "Missing upstream context for Refinement stage.", recoverable=False)

    assessment_md = format_assessment_markdown(ctx.assessment)

    system_prompt = (
        "You are a Master Instructional Editor. Produce the final, publication-ready Personalized Study Pack "
        "in clean Markdown. Incorporate ALL refinement directives from the QA Review Report, fix any flagged gaps, "
        "add a crisp 'Quick-Reference Cheat Sheet' section, and seamlessly integrate the Study Plan roadmap, "
        "polished Study Notes, and the complete Practice Assessment with Answer Key."
    )
    user_prompt = (
        f"STUDY PACK TITLE: {ctx.plan.get('pack_title')}\n"
        f"LEARNER PROFILE: {json.dumps(ctx.learner_profile)}\n\n"
        f"QA REVIEW DIRECTIVES TO APPLY:\n{json.dumps(ctx.review_report.get('refinement_directives', []), indent=2)}\n"
        f"ISSUES TO RESOLVE:\n{json.dumps(ctx.review_report.get('issues_found', []), indent=2)}\n\n"
        f"DRAFT STUDY NOTES:\n{ctx.content_markdown}\n\n"
        f"FORMATTED ASSESSMENT & ANSWER KEY:\n{assessment_md}\n\n"
        "Output the complete, polished final Study Pack in Markdown."
    )

    final_md, attempts = call_groq_with_retry(
        client,
        model,
        system_prompt,
        user_prompt,
        stage,
        temperature=0.35,
        max_tokens=3600,
        max_retries=max_retries,
        json_mode=False,
    )

    ctx.final_study_pack = final_md
    ctx.stage_status[stage] = "completed"
    ctx.execution_trace.append(
        {
            "stage": "5. Refinement",
            "model": model,
            "attempts": attempts,
            "fallback_used": False,
            "duration_sec": round(time.time() - t0, 2),
            "summary": f"Assembled final refined pack ({len(final_md.split())} words).",
        }
    )
    return ctx


def build_bundle_zip(ctx: StudyPackContext) -> bytes:
    """Packages every stage artifact and context trace into a downloadable ZIP archive."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("00_pipeline_context_trace.json", ctx.to_json())
        if ctx.plan:
            zf.writestr("01_curriculum_plan.json", json.dumps(ctx.plan, indent=2, ensure_ascii=False))
        if ctx.content_markdown:
            zf.writestr("02_draft_study_notes.md", ctx.content_markdown)
        if ctx.assessment:
            zf.writestr("03_assessment_and_key.md", format_assessment_markdown(ctx.assessment))
        if ctx.review_report:
            zf.writestr("04_qa_review_report.json", json.dumps(ctx.review_report, indent=2, ensure_ascii=False))
        if ctx.final_study_pack:
            zf.writestr("05_FINAL_STUDY_PACK.md", ctx.final_study_pack)
    buf.seek(0)
    return buf.getvalue()
