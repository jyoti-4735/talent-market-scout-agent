from typing import Literal
from app.state import ScoutState

MIN_POSTINGS_THRESHOLD = 15
MAX_RETRIES = 2


def route_after_intake(state: ScoutState) -> Literal["clarify", "plan"]:
    """
    Decision 1: If the hiring request is ambiguous, pause for human clarification.
    Otherwise, skip straight to planning the search.
    """
    if not state.get("is_clear", False):
        return "clarify"
    return "plan"


def route_after_fetch(state: ScoutState) -> Literal["broaden", "analyze"]:
    """
    Decision 2: If we have too few postings and haven't exhausted our 2 retries,
    broaden the search plan and fetch again. Otherwise, proceed to analysis.
    """
    postings_count = len(state.get("postings", []))
    retry_count = state.get("retry_count", 0)

    if postings_count < MIN_POSTINGS_THRESHOLD and retry_count < MAX_RETRIES:
        return "broaden"
    return "analyze"