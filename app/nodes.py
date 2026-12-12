import json
import statistics
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, List

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.types import interrupt

from app.schemas import (
    BatchSkillExtraction,
    IntakeResult,
    MarketBrief,
    SearchPlan,
)
from app.state import ScoutState
from app.tools import deduplicate_postings, search_jobs

load_dotenv()

# Use a fast, reliable Gemini model with low temperature for consistent structured output
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
llm_with_tools = llm.bind_tools([search_jobs])

CURRENCY_SYMBOLS = {
    "in": ("INR", "₹"),
    "us": ("USD", "$"),
    "gb": ("GBP", "£"),
    "ca": ("CAD", "CA$"),
    "au": ("AUD", "A$"),
    "de": ("EUR", "€"),
    "fr": ("EUR", "€"),
    "sg": ("SGD", "S$"),
}


# ---------------------------------------------------------------------------
# NODE 1: Intake the hiring request
# ---------------------------------------------------------------------------
def intake_node(state: ScoutState) -> Dict[str, Any]:
    raw_request = state["raw_request"]
    structured_llm = llm.with_structured_output(IntakeResult)

    prompt = [
        SystemMessage(content=(
            "You are a Talent Market Scout intake specialist. "
            "Extract the job role, location, and any optional preferences (seniority, work mode, currency). "
            "Set is_clear=False ONLY if the role is too broad/ambiguous (e.g., 'Engineer', 'Manager', 'Developer') "
            "OR the location is missing/too broad (e.g., an entire US state like 'Texas' or country when city matters). "
            "If is_clear=False, ask 1 to 3 concise, targeted clarifying questions. "
            "If both role and city/region are clear (e.g., 'Data Analyst, Bangalore'), set is_clear=True and leave questions empty."
        )),
        HumanMessage(content=f"Hiring request: {raw_request}"),
    ]

    result: IntakeResult = structured_llm.invoke(prompt)

    return {
        "role": result.role,
        "location": result.location,
        "seniority": result.seniority,
        "work_mode": result.work_mode,
        "currency": result.currency,
        "is_clear": result.is_clear,
        "clarifying_questions": result.clarifying_questions,
        "retry_count": 0,
        "postings": [],
        "assumptions": [],
        "errors": [],
    }


# ---------------------------------------------------------------------------
# NODE 2: Human-in-the-loop pause using interrupt()
# ---------------------------------------------------------------------------
def clarify_node(state: ScoutState) -> Dict[str, Any]:
    questions = state.get("clarifying_questions", [])
    # Pause execution and surface questions to the caller (CLI or Streamlit UI).
    # Execution resumes here when Command(resume=user_reply) is passed.
    user_reply = interrupt({
        "message": "Please clarify a few details before I search the job market:",
        "questions": questions,
    })

    reply_text = str(user_reply).strip()
    assumptions = list(state.get("assumptions", []))
    if not reply_text or len(reply_text) < 3:
        assumptions.append("User provided a minimal/vague clarification; proceeded with best-effort defaults.")

    return {
        "user_answers": reply_text,
        "is_clear": True,
        "assumptions": assumptions,
    }


# ---------------------------------------------------------------------------
# NODE 3: Plan the search
# ---------------------------------------------------------------------------
def plan_node(state: ScoutState) -> Dict[str, Any]:
    structured_llm = llm.with_structured_output(SearchPlan)

    context = (
        f"Original request: {state.get('raw_request')}\n"
        f"Parsed role: {state.get('role')}\n"
        f"Parsed location: {state.get('location')}\n"
        f"Seniority: {state.get('seniority')}\n"
        f"Work mode: {state.get('work_mode')}\n"
        f"Clarifying questions asked: {state.get('clarifying_questions')}\n"
        f"User answers: {state.get('user_answers')}\n"
    )

    prompt = [
        SystemMessage(content=(
            "You are a recruitment search strategist. Create a concrete SearchPlan for the Adzuna Jobs API. "
            "Generate 2-3 realistic title variants (e.g., ['Data Analyst', 'Business Data Analyst']). "
            "Pick the exact 2-letter country_code ('in' for India, 'us' for USA, 'gb' for UK, etc.). "
            "Keep location clean (e.g., 'Bangalore' or 'Austin, Texas')."
        )),
        HumanMessage(content=context),
    ]

    plan: SearchPlan = structured_llm.invoke(prompt)
    return {"search_plan": plan.model_dump()}


# ---------------------------------------------------------------------------
# NODE 4: Fetch postings via LLM tool calling + deduplication
# ---------------------------------------------------------------------------
def fetch_node(state: ScoutState) -> Dict[str, Any]:
    plan = state["search_plan"]
    existing_postings = list(state.get("postings", []))
    errors = list(state.get("errors", []))

    prompt = [
        SystemMessage(content=(
            "You have access to the `search_jobs` tool. "
            "Call `search_jobs` for each title variant in the search plan to gather real job postings. "
            "Use `results_per_page=50` and `page=1` for each variant."
        )),
        HumanMessage(content=f"Execute this search plan:\n{json.dumps(plan, indent=2)}"),
    ]

    ai_msg = llm_with_tools.invoke(prompt)
    new_postings: List[Dict[str, Any]] = []

    if ai_msg.tool_calls:
        for tool_call in ai_msg.tool_calls:
            if tool_call["name"] == "search_jobs":
                res = search_jobs.invoke(tool_call["args"])
                if res.get("error"):
                    errors.append(res["error"])
                new_postings.extend(res.get("postings", []))
    else:
        # Fallback if model didn't emit tool calls: execute primary variant directly
        res = search_jobs.invoke({
            "what": plan["title_variants"][0],
            "where": plan["location"],
            "country_code": plan["country_code"],
            "max_days_old": plan["days_old"],
            "results_per_page": 50,
            "page": 1,
        })
        if res.get("error"):
            errors.append(res["error"])
        new_postings.extend(res.get("postings", []))

    combined = deduplicate_postings(existing_postings + new_postings)
    return {
        "postings": combined,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# NODE 5: Broaden the search (max 2 retries)
# ---------------------------------------------------------------------------
def broaden_node(state: ScoutState) -> Dict[str, Any]:
    retry_count = state.get("retry_count", 0) + 1
    plan = dict(state["search_plan"])
    assumptions = list(state.get("assumptions", []))

    if retry_count == 1:
        # Retry 1: Widen date range to 60 days and drop city to broader region if comma-separated
        plan["days_old"] = 60
        if "," in plan["location"]:
            broader_loc = plan["location"].split(",")[-1].strip()
            assumptions.append(
                f"Retry 1: Only {len(state.get('postings', []))} postings found; "
                f"broadened location from '{plan['location']}' to '{broader_loc}' and window to 60 days."
            )
            plan["location"] = broader_loc
        else:
            assumptions.append(
                f"Retry 1: Only {len(state.get('postings', []))} postings found; widened date window to 60 days."
            )
    else:
        # Retry 2: Search country-wide and widen date range to 90 days
        old_loc = plan["location"]
        plan["location"] = ""
        plan["days_old"] = 90
        assumptions.append(
            f"Retry 2: Still under threshold ({len(state.get('postings', []))} postings); "
            f"broadened search from '{old_loc}' to country-wide ({plan['country_code'].upper()}) over 90 days."
        )

    return {
        "retry_count": retry_count,
        "search_plan": plan,
        "assumptions": assumptions,
    }


# ---------------------------------------------------------------------------
# NODE 6: Analyse the market (Batched LLM skills + Deterministic Python math)
# ---------------------------------------------------------------------------
def _normalize_annual_salary(low: Any, high: Any, assumptions: List[str]) -> float | None:
    """Convert raw min/max salary to a single annual midpoint; normalize hourly/monthly rates."""
    vals = [float(v) for v in (low, high) if v is not None and float(v) > 0]
    if not vals:
        return None
    midpoint = sum(vals) / len(vals)

    # Heuristic normalization for hourly (<300) or monthly (300 - 15000) rates
    if midpoint < 300:
        return midpoint * 2080  # 40 hrs/week * 52 weeks
    elif midpoint < 15000:
        return midpoint * 12
    return midpoint


def analyze_node(state: ScoutState) -> Dict[str, Any]:
    postings = state.get("postings", [])
    plan = state.get("search_plan", {})
    assumptions = list(state.get("assumptions", []))
    country_code = plan.get("country_code", "us")
    currency_code, currency_sym = CURRENCY_SYMBOLS.get(country_code, ("USD", "$"))

    total_postings = len(postings)
    if total_postings == 0:
        assumptions.append("Zero matching postings were returned by the jobs API after broadening.")
        return {
            "analysis_metrics": {
                "total_postings": 0,
                "recent_7d": 0,
                "recent_30d": 0,
                "top_employers": [],
                "currency": currency_code,
                "currency_symbol": currency_sym,
                "disclosed_salary_count": 0,
                "salary_disclosure_pct": 0.0,
                "salary_median": None,
                "salary_p25": None,
                "salary_p75": None,
                "top_skills": [],
            },
            "assumptions": assumptions,
        }

    # 1. Deterministic Demand & Recency
    now = datetime.now(timezone.utc)
    recent_7d = 0
    recent_30d = 0
    employer_counter = Counter()
    annual_salaries: List[float] = []
    hourly_converted = 0

    for p in postings:
        employer = p.get("company", "Unknown")
        if employer and employer.lower() != "unknown":
            employer_counter[employer] += 1

        created_str = p.get("created", "")
        if created_str:
            try:
                dt = datetime.fromisoformat(created_str.replace("Z", "+00:00"))
                age_days = (now - dt).days
                if age_days <= 7:
                    recent_7d += 1
                if age_days <= 30:
                    recent_30d += 1
            except ValueError:
                pass

        # 2. Deterministic Compensation Math
        s_min, s_max = p.get("salary_min"), p.get("salary_max")
        if (s_min and float(s_min) < 300) or (s_max and float(s_max) < 300):
            hourly_converted += 1
        norm_sal = _normalize_annual_salary(s_min, s_max, assumptions)
        if norm_sal is not None:
            annual_salaries.append(norm_sal)

    if hourly_converted > 0:
        assumptions.append(f"Converted {hourly_converted} hourly salary postings to annual using 2,080 hours/year.")

    disclosed_count = len(annual_salaries)
    disclosure_pct = round((disclosed_count / total_postings) * 100, 1)

    salary_median = round(statistics.median(annual_salaries), 2) if disclosed_count >= 1 else None
    if disclosed_count >= 4:
        quantiles = statistics.quantiles(annual_salaries, n=4)
        salary_p25, salary_p75 = round(quantiles[0], 2), round(quantiles[2], 2)
    elif disclosed_count >= 2:
        salary_p25, salary_p75 = round(min(annual_salaries), 2), round(max(annual_salaries), 2)
    else:
        salary_p25, salary_p75 = salary_median, salary_median

    # 3. Batched LLM Skill Extraction (handles >200 postings safely)
    batch_size = 40
    skill_counter = Counter()
    structured_skill_llm = llm.with_structured_output(BatchSkillExtraction)

    for i in range(0, total_postings, batch_size):
        batch = postings[i : i + batch_size]
        compact_batch = [
            {
                "id": p["id"],
                "title": p["title"],
                "description": p["description"][:400],  # Keep token usage predictable
            }
            for p in batch
        ]
        try:
            extraction: BatchSkillExtraction = structured_skill_llm.invoke([
                SystemMessage(content=(
                    "Extract the key technical and domain skills from each job posting. "
                    "Normalize spelling variants to canonical names (e.g., 'Postgres' -> 'PostgreSQL', "
                    "'JS' -> 'JavaScript', 'ML' -> 'Machine Learning', 'MS Excel' -> 'Excel'). "
                    "List each skill at most ONCE per posting."
                )),
                HumanMessage(content=json.dumps(compact_batch)),
            ])
            for item in extraction.items:
                # Deduplicate per posting in Python as an extra safeguard
                for skill in set(s.strip() for s in item.skills if s.strip()):
                    skill_counter[skill] += 1
        except Exception as e:
            assumptions.append(f"Skill extraction skipped for batch {i // batch_size + 1} due to LLM error: {e}")

    metrics = {
        "total_postings": total_postings,
        "recent_7d": recent_7d,
        "recent_30d": recent_30d,
        "top_employers": employer_counter.most_common(5),
        "currency": currency_code,
        "currency_symbol": currency_sym,
        "disclosed_salary_count": disclosed_count,
        "salary_disclosure_pct": disclosure_pct,
        "salary_median": salary_median,
        "salary_p25": salary_p25,
        "salary_p75": salary_p75,
        "top_skills": skill_counter.most_common(12),
    }

    return {
        "analysis_metrics": metrics,
        "assumptions": assumptions,
    }


# ---------------------------------------------------------------------------
# NODE 7: Write the structured Market Brief (JSON + Markdown)
# ---------------------------------------------------------------------------
def _render_markdown(brief: MarketBrief) -> str:
    lines = [
        f"# Talent Market Brief: {brief.role} — {brief.location}",
        "",
        "## Summary",
        brief.summary,
        "",
        f"## Hiring Outlook: **{brief.hiring_outlook}**",
        f"> {brief.outlook_reason}",
        "",
        "## Key Market Insights",
    ]
    for ins in brief.insights:
        lines.append(f"- **[{ins.confidence} Confidence | {ins.supporting_postings} postings]** {ins.finding}")

    lines.extend([
        "",
        "## Recommendations",
        f"- **Suggested Job Title:** {brief.recommendations.suggested_job_title}",
        f"- **Recommended Salary Band:** {brief.recommendations.salary_band}",
        f"- **Top Skills to Lead With:** {', '.join(brief.recommendations.top_skills)}",
        "",
        "## Run Notes",
        f"- **Postings Analysed:** {brief.run_notes.postings_analysed}",
        f"- **Clarifying Questions Asked:** {'; '.join(brief.run_notes.questions_asked) if brief.run_notes.questions_asked else 'None (request was clear)'}",
        f"- **User Answers:** {brief.run_notes.user_answers or 'N/A'}",
    ])
    if brief.run_notes.assumptions:
        lines.append("- **Assumptions & Notes:**")
        for a in brief.run_notes.assumptions:
            lines.append(f"  - {a}")

    return "\n".join(lines)


def write_brief_node(state: ScoutState) -> Dict[str, Any]:
    structured_brief_llm = llm.with_structured_output(MarketBrief)

    payload = {
        "role": state.get("role") or state.get("raw_request"),
        "location": state.get("location") or state.get("search_plan", {}).get("location", "Specified region"),
        "metrics": state.get("analysis_metrics", {}),
        "questions_asked": state.get("clarifying_questions", []),
        "user_answers": state.get("user_answers"),
        "assumptions": state.get("assumptions", []),
        "errors": state.get("errors", []),
    }

    brief: MarketBrief = structured_brief_llm.invoke([
        SystemMessage(content=(
            "You are a senior Talent Market Analyst at Joveo writing a concise, client-ready Market Brief. "
            "EVERY number you cite MUST come strictly from the provided `metrics` JSON. Never invent numbers. "
            "Apply these exact confidence tag thresholds to each insight:\n"
            "- High: >= 30 supporting postings (or >= 15 disclosed salaries for pay insights)\n"
            "- Medium: 10 to 29 supporting postings (or 5-14 disclosed salaries)\n"
            "- Low: < 10 supporting postings (or < 5 disclosed salaries)\n"
            "If salary data is missing, state that transparently and tag the compensation insight as Low."
        )),
        HumanMessage(content=json.dumps(payload, indent=2)),
    ])

    return {
        "market_brief": brief.model_dump(),
        "markdown_brief": _render_markdown(brief),
    }