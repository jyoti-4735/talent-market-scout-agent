# Talent Market Scout Agent — Technical Write-Up

## 1. Architecture
The agent is built as an explicit 7-node LangGraph `StateGraph` (`intake → clarify → plan → fetch → broaden → analyze → write_brief`) backed by a typed `ScoutState` schema.

- **Separation of concerns:** Deterministic Python logic handles deduplication, recency counts, employer tallies, and salary statistics (median, 25th/75th percentiles, disclosure rate), while the LLM handles semantic tasks (ambiguity detection, search planning, tool calling, skill normalization, and brief synthesis). This guarantees every number in the final brief traces back to real fetched postings rather than LLM estimation.
- **Structured outputs:** Every LLM boundary uses Pydantic models via `.with_structured_output()` (`IntakeResult`, `SearchPlan`, `BatchSkillExtraction`, `MarketBrief`), eliminating brittle free-text parsing.
- **Controlled retry loop:** `route_after_fetch` checks whether deduplicated postings meet the threshold (`MIN_POSTINGS_THRESHOLD = 15`). If not, `broaden` relaxes the location and date window (up to `MAX_RETRIES = 2`) and logs each step into `state["assumptions"]` for transparency.

## 2. Human-in-the-Loop (HITL)
Ambiguity is evaluated in `intake_node`. If the role or location is too broad (e.g., *"Engineer, Texas"*), `route_after_intake` routes to `clarify_node`, which calls LangGraph's native `interrupt()` with 1–3 targeted questions.

- **Checkpointing & Resumption:** The graph is compiled with `MemorySaver` and invoked with a `thread_id`. When `interrupt()` fires, the graph snapshots its exact state and yields control to the CLI (`main.py`) or Streamlit UI (`ui.py`). Once the user replies, execution resumes at `clarify_node` on the same thread via `Command(resume=user_reply)`, appending the answer to `ScoutState` before proceeding to `plan_node`. Clear requests (e.g., *"Data Analyst, Bangalore"*) bypass `clarify_node` entirely.

## 3. Failure Modes & Honest Limitations
- **Sparse or noisy salary data:** Adzuna listings frequently omit pay or mix hourly/monthly/annual figures. While our normalization heuristic converts hourly (`<300`) and monthly (`<15,000`) values to annual figures, unusual currencies or part-time rates can still skew the band. We mitigate this by disclosing the exact salary sample size and assigning `Low` confidence when fewer than 5 salaries are present.
- **Truncated descriptions & skill drift:** To stay within token limits on >200 postings, descriptions are batched (40 postings/batch) and truncated to 400 characters. Adzuna's API snippets are already short, so niche skills mentioned late in a full JD may be missed, and minor synonym drift (e.g., `"BI"` vs `"Business Intelligence"`) can occur across batches.
- **API rate limits & empty regions:** Adzuna enforces rate limits and has uneven coverage in smaller cities. Exponential backoff (`tenacity`) handles transient 429s/timeouts, and if 0 postings are returned after 2 broaden retries, the brief still completes gracefully with explicit `Low` confidence notes.

## 4. What's Next
- **Parallel batching with LangGraph `Send` API:** Map skill extraction batches concurrently to cut end-to-end latency on large (>200) result sets.
- **Second HITL checkpoint:** Add an optional pause after `plan_node` so a CSM can approve or tweak title variants before fetching.
- **Persistent state & long-term memory:** Swap `MemorySaver` for `PostgresSaver` and add a LangGraph `Store` to remember recruiter preferences (default currency, preferred regions) across sessions.