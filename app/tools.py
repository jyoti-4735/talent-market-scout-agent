import os
from typing import Any, Dict, List, Optional
import requests
from dotenv import load_dotenv
from langchain_core.tools import tool
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

load_dotenv()

ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"


class AdzunaRateLimitError(Exception):
    """Raised when Adzuna returns HTTP 429 (Too Many Requests)."""
    pass


@retry(
    retry=retry_if_exception_type((AdzunaRateLimitError, requests.exceptions.Timeout, requests.exceptions.ConnectionError)),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=8),
    reraise=True,
)
def _call_adzuna_api(url: str, params: Dict[str, Any]) -> Dict[str, Any]:
    """Low-level HTTP helper with exponential backoff for transient errors & 429s."""
    response = requests.get(url, params=params, timeout=12)
    if response.status_code == 429:
        raise AdzunaRateLimitError("Adzuna API rate limit hit (HTTP 429).")
    response.raise_for_status()
    return response.json()


def _normalize_posting(raw: Dict[str, Any], country_code: str) -> Dict[str, Any]:
    """Extract only the fields we need into a clean, consistent dictionary."""
    company = raw.get("company") or {}
    location = raw.get("location") or {}
    return {
        "id": str(raw.get("id", "")),
        "title": (raw.get("title") or "").strip(),
        "company": (company.get("display_name") or "Unknown").strip(),
        "location": (location.get("display_name") or "").strip(),
        "created": raw.get("created") or "",
        "salary_min": raw.get("salary_min"),
        "salary_max": raw.get("salary_max"),
        "salary_is_predicted": str(raw.get("salary_is_predicted", "0")),
        "description": (raw.get("description") or "").strip(),
        "redirect_url": raw.get("redirect_url") or "",
        "country_code": country_code,
    }


def deduplicate_postings(postings: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Remove duplicate postings using Adzuna ID first, then a normalized
    (title, company, location) composite key to catch reposted listings.
    """
    seen_ids = set()
    seen_keys = set()
    unique: List[Dict[str, Any]] = []

    for job in postings:
        job_id = job.get("id", "")
        composite_key = (
            job.get("title", "").lower().strip(),
            job.get("company", "").lower().strip(),
            job.get("location", "").lower().strip(),
        )
        if (job_id and job_id in seen_ids) or composite_key in seen_keys:
            continue
        if job_id:
            seen_ids.add(job_id)
        seen_keys.add(composite_key)
        unique.append(job)

    return unique


@tool
def search_jobs(
    what: str,
    where: str = "",
    country_code: str = "us",
    max_days_old: int = 30,
    results_per_page: int = 50,
    page: int = 1,
) -> Dict[str, Any]:
    """
    Search live job postings from the Adzuna Jobs API.

    Args:
        what: Job title or keywords to search (e.g., 'Data Analyst').
        where: City, state, or region (e.g., 'Bangalore' or 'Austin, Texas'). Leave empty for country-wide.
        country_code: 2-letter Adzuna country code ('in', 'us', 'gb', 'ca', 'au', 'de', 'fr', 'sg').
        max_days_old: Only return postings created within the last N days.
        results_per_page: Number of postings per page (max 50).
        page: Page number starting at 1.

    Returns:
        A dict with 'postings' (list of normalized jobs), 'total_available' (int), and 'error' (optional str).
    """
    app_id = os.getenv("ADZUNA_APP_ID")
    app_key = os.getenv("ADZUNA_APP_KEY")

    if not app_id or not app_key:
        return {
            "postings": [],
            "total_available": 0,
            "error": "Missing ADZUNA_APP_ID or ADZUNA_APP_KEY in environment variables.",
        }

    url = f"{ADZUNA_BASE_URL}/{country_code.lower()}/search/{page}"
    params: Dict[str, Any] = {
        "app_id": app_id,
        "app_key": app_key,
        "what": what,
        "results_per_page": min(max(results_per_page, 1), 50),
        "max_days_old": max_days_old,
        "content-type": "application/json",
    }
    if where.strip():
        params["where"] = where.strip()

    try:
        data = _call_adzuna_api(url, params)
        raw_results = data.get("results", [])
        normalized = [_normalize_posting(item, country_code.lower()) for item in raw_results]
        return {
            "postings": normalized,
            "total_available": data.get("count", len(normalized)),
            "error": None,
        }
    except AdzunaRateLimitError as e:
        return {"postings": [], "total_available": 0, "error": str(e)}
    except requests.exceptions.HTTPError as e:
        return {"postings": [], "total_available": 0, "error": f"Adzuna HTTP error: {e}"}
    except Exception as e:
        return {"postings": [], "total_available": 0, "error": f"Adzuna request failed: {e}"}