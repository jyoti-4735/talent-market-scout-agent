
# Talent Market Scout Agent

A human-in-the-loop AI agent built with **LangGraph**, **LangChain**, **Google Gemini**, and the **Adzuna Jobs API**. It turns a hiring request into a structured, evidence-backed Talent Market Brief (JSON + Markdown) covering hiring demand, compensation bands, top requested skills, and overall hiring outlook.

## Architecture

```text
START ──► intake ──(ambiguous?)──► clarify [HITL interrupt()] ──┐
            │                                                    ▼
         (clear)──────────────────────────────────────────────► plan
                                                                 │
                                                                 ▼
                                                               fetch ◄─────────┐
                                                                 │             │
                                                      (too few & retries < 2)  │
                                                                 ├──► broaden ─┘
                                                                 ▼
                                                              analyze (batched skills + Python math)
                                                                 │
                                                                 ▼
                                                            write_brief ──► END
```

### Key Design Highlights
- **Explicit `StateGraph` & Typed State:** All fields are tracked in `ScoutState` (`app/state.py`), with deterministic conditional routing in `app/edges.py`.
- **Human-in-the-Loop Pause:** Ambiguous requests (e.g., *"Engineer, Texas"*) pause via LangGraph's `interrupt()`, persist state with `MemorySaver`, and resume on the same `thread_id` via `Command(resume=...)`. Clear requests skip the pause.
- **Model-Driven Tool Calling:** The Adzuna Jobs API is exposed as a LangChain `@tool` (`search_jobs`) bound to the LLM, complete with exponential backoff (`tenacity`) and two-layer deduplication.
- **Deterministic Math + Batched LLM Analysis:** Recency, top employers, and salary statistics (median, 25th–75th percentile, disclosure rate) are computed in Python so every number traces back to real postings. Skill extraction runs in batches of 40 postings with canonical name normalization.
- **Strict Structured Outputs:** Every LLM step uses Pydantic schemas (`app/schemas.py`) via `.with_structured_output()`.

## Project Structure

```text
talent-market-scout-agent/
├── app/
│   ├── __init__.py
│   ├── schemas.py        # Pydantic models for structured outputs
│   ├── state.py          # TypedDict LangGraph state schema
│   ├── tools.py          # Adzuna API @tool with retry backoff & deduplication
│   ├── edges.py          # Conditional routing functions
│   ├── nodes.py          # 7 graph nodes (intake -> write_brief)
│   └── graph.py          # StateGraph assembly + MemorySaver checkpointer
├── samples/
│   ├── clear_run/        # "Data Analyst, Bangalore" (brief.json + brief.md)
│   └── ambiguous_run/    # "Engineer, Texas" (questions.txt + brief.json + brief.md)
├── main.py               # Interactive CLI runner
├── ui.py                 # Minimal Streamlit web UI
├── WRITEUP.md            # 1-page technical write-up
├── .env.example          # Environment variable template
├── requirements.txt
└── README.md
```

## Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/jyoti-4735/talent-market-scout-agent.git
   cd talent-market-scout-agent
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   ```
   - **Windows (PowerShell):**
     ```powershell
     .\venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     source venv/bin/activate
     ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables:**
   Copy `.env.example` to `.env` and add your API keys:
   ```env
   GOOGLE_API_KEY=your_gemini_api_key_here
   ADZUNA_APP_ID=your_adzuna_app_id_here
   ADZUNA_APP_KEY=your_adzuna_app_key_here
   ```

## How to Run

### 1. CLI Runner
```bash
# Clear request (skips clarification pause)
python main.py "Data Analyst, Bangalore" --save-dir samples/clear_run

# Ambiguous request (triggers HITL pause and prompts for clarification)
python main.py "Engineer, Texas" --save-dir samples/ambiguous_run
```

### 2. Streamlit Web UI
```bash
python -m streamlit run ui.py
```
Open `http://localhost:8501` in your browser. The UI supports the human-in-the-loop pause and lets you download the final brief as both `.md` and `.json`.

## Confidence Tag Thresholds
Every insight in the Market Brief includes a confidence tag and the exact number of supporting postings:
- **High:** $\ge 30$ postings (or $\ge 15$ disclosed salaries for compensation insights)
- **Medium:** $10\text{–}29$ postings (or $5\text{–}14$ disclosed salaries)
- **Low:** $< 10$ postings (or $< 5$ disclosed salaries)

## Known Limitations
- **Salary sparsity:** Many job postings omit salary figures. The agent excludes missing salaries from median/IQR math, reports the exact disclosure percentage, and tags sparse pay insights as `Low` confidence.
- **Salary period heuristics:** Hourly ($< 300$) and monthly ($< 15{,}000$) values are normalized to annual figures using standard heuristics (2,080 hrs/year, 12 months/year) and logged in `Run Notes`.
- **Description truncation:** Adzuna returns shortened job snippets, and descriptions are capped at 400 characters during batched skill extraction to keep token usage predictable on $>200$ postings.
- **In-memory checkpointer:** Uses `MemorySaver`, so paused threads do not persist across server restarts.