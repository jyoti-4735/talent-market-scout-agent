from typing import Any, Dict, List, Optional, TypedDict


class ScoutState(TypedDict, total=False):
    # --- Step 1 & 2: Intake & Human-in-the-Loop ---
    raw_request: str                     # Original user prompt (e.g., "Engineer, Texas")
    role: Optional[str]                  # Parsed role
    location: Optional[str]              # Parsed location
    seniority: Optional[str]             # Optional seniority preference
    work_mode: Optional[str]             # Optional Remote/Hybrid/On-site
    currency: Optional[str]              # Optional currency preference
    is_clear: bool                       # Routing flag: True -> plan, False -> clarify
    clarifying_questions: List[str]      # 1-3 questions shown during interrupt()
    user_answers: Optional[str]          # User's reply injected via Command(resume=...)

    # --- Step 3: Search Planning & Fetching ---
    search_plan: Optional[Dict[str, Any]]  # Serialized SearchPlan
    postings: List[Dict[str, Any]]         # Deduplicated raw job postings from Adzuna
    retry_count: int                       # Broaden-search retry counter (max 2)

    # --- Step 4: Market Analysis ---
    analysis_metrics: Dict[str, Any]     # Deterministic stats (demand, salary, skills)

    # --- Step 5: Final Brief & Audit Trail ---
    market_brief: Optional[Dict[str, Any]] # Serialized MarketBrief
    markdown_brief: Optional[str]          # Rendered client-ready Markdown string
    assumptions: List[str]                 # Logged edge-case notes (broadening, salary conversions)
    errors: List[str]                      # Non-fatal API/tool errors captured gracefully