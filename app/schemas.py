from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class IntakeResult(BaseModel):
    """Structured output for Step 1: parsing the user's request and checking clarity."""
    role: Optional[str] = Field(
        default=None,
        description="Extracted job role or title (e.g., 'Data Analyst')."
    )
    location: Optional[str] = Field(
        default=None,
        description="Extracted city, state, or country (e.g., 'Bangalore, India')."
    )
    seniority: Optional[str] = Field(
        default=None,
        description="Optional seniority level (e.g., 'Senior', 'Entry-level', 'Lead')."
    )
    work_mode: Optional[str] = Field(
        default=None,
        description="Optional work mode ('Remote', 'Hybrid', 'On-site')."
    )
    currency: Optional[str] = Field(
        default=None,
        description="Preferred currency code if mentioned (e.g., 'INR', 'USD', 'GBP')."
    )
    is_clear: bool = Field(
        description="True if role and location are specific enough to search; False if ambiguous."
    )
    clarifying_questions: List[str] = Field(
        default_factory=list,
        max_length=3,
        description="1 to 3 concise, targeted questions if is_clear is False. Empty if True."
    )


class SearchPlan(BaseModel):
    """Structured output for Step 3: defining how to query the jobs API."""
    title_variants: List[str] = Field(
        min_length=1,
        max_length=4,
        description="2-3 realistic job title variants to search (e.g., ['Data Analyst', 'BI Analyst'])."
    )
    location: str = Field(
        description="Normalized location string for the jobs API (e.g., 'Bangalore' or 'Austin, Texas')."
    )
    country_code: Literal["in", "us", "gb", "ca", "au", "de", "fr", "sg"] = Field(
        default="us",
        description="2-letter Adzuna country code matching the location."
    )
    days_old: int = Field(
        default=30,
        ge=7,
        le=90,
        description="How far back to search for job postings in days."
    )
    target_count: int = Field(
        default=50,
        ge=10,
        le=250,
        description="Target number of postings to fetch."
    )


class PostingSkills(BaseModel):
    """Skills extracted from a single job posting, normalized to canonical names."""
    posting_id: str = Field(description="The unique ID of the job posting.")
    skills: List[str] = Field(
        default_factory=list,
        description="Unique canonical skills mentioned in this posting (e.g., 'PostgreSQL' not 'Postgres')."
    )


class BatchSkillExtraction(BaseModel):
    """Structured output for Step 4: batch extraction of normalized skills."""
    items: List[PostingSkills] = Field(
        description="Normalized skills per posting in the current batch."
    )


class Insight(BaseModel):
    """A single evidence-backed finding in the final brief."""
    finding: str = Field(description="Specific, data-backed market insight.")
    confidence: Literal["High", "Medium", "Low"] = Field(
        description="High (>=30 postings), Medium (10-29 postings), or Low (<10 postings)."
    )
    supporting_postings: int = Field(
        ge=0,
        description="Exact number of real postings backing this insight."
    )


class Recommendations(BaseModel):
    """Actionable hiring advice for the client."""
    suggested_job_title: str = Field(description="Most effective job title to advertise.")
    salary_band: str = Field(description="Recommended salary range with currency and period (e.g., '₹10L - ₹15L / year').")
    top_skills: List[str] = Field(
        min_length=1,
        max_length=8,
        description="Top skills the job description should lead with."
    )


class RunNotes(BaseModel):
    """Audit trail for transparency and debugging."""
    questions_asked: List[str] = Field(default_factory=list)
    user_answers: Optional[str] = Field(default=None)
    postings_analysed: int = Field(ge=0)
    assumptions: List[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """Final structured output for Step 5: client-ready Talent Market Brief."""
    role: str
    location: str
    summary: str = Field(
        description="2-3 concise sentences summarizing the market for this role and location."
    )
    insights: List[Insight] = Field(
        min_length=3,
        max_length=6,
        description="Evidence-backed findings across demand, compensation, and skills."
    )
    recommendations: Recommendations
    hiring_outlook: Literal["Favourable", "Competitive", "Hard to fill"] = Field(
        description="Overall hiring difficulty rating."
    )
    outlook_reason: str = Field(
        description="One-line justification for the hiring outlook."
    )
    run_notes: RunNotes