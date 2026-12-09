# Talash (तलाश)

A job search agent that finds **internships and fresher roles** across job boards and company career pages, filters out the obvious misfits, asks **Gemini** to score every remaining job against your profile, and keeps everything in a local **dashboard** where you review, save and track applications.

It finds and ranks jobs. It never applies on your behalf.

```mermaid
flowchart LR
  subgraph Sources
    A[LinkedIn · Indeed · Naukri · Glassdoor<br/>via JobSpy]
    B[Greenhouse · Lever · Ashby<br/>company career pages]
    C[Adzuna · Remotive · RemoteOK · JSearch<br/>job APIs]
    D[Internshala]
  end
  Sources --> N[Normalise + de-duplicate<br/>same company+title = one job]
  N --> F[Cheap filters<br/>title, location, age,<br/>experience, duration]
  F -->|passed| S[(SQLite)]
  F -->|dropped, with reason| S
  S --> L[Gemini scoring<br/>8 jobs per request,<br/>rate-limited]
  L --> S
  S --> W[Dashboard<br/>FastAPI + one HTML page]
```

## Quick start

```bash
git clone <your repo> talash && cd talash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

cp .env.example .env          # add GEMINI_API_KEY (free: https://aistudio.google.com/apikey)
cp profile.example.md profile.md   # then describe yourself in it
# edit config.yaml (see below)

python -m talash run          # first run: fetch → filter → score (a few minutes)
python -m talash serve        # dashboard at http://localhost:8000
```

`serve` also runs the agent on a timer (every `schedule.run_every_hours`, default 8) for as long as it's open, and the **Run now** button starts a run on demand. Only one run at a time uses the database: a lock file next to it (`data/talash.lock`) stops a CLI run, the dashboard and a Docker container from running at once.

With Docker: `docker compose up -d --build`, then open http://localhost:8000.

## The two files you edit

**`profile.md`** — plain English, read by the LLM for every job. Who you are, skills, projects, what you want, what to avoid. The more specific it is, the better the scores. Skills listed under `## Skills` also drive the keyword pre-ranking. Start from `profile.example.md`; `profile.md` itself is git-ignored so your details stay out of the repo.

**`config.yaml`** — the mechanical rules:

| Section | What it does |
|---|---|
| `roles` | A title must contain one of these words to be considered |
| `exclude_title_keywords` | Titles with these are dropped (senior, lead, II, sales…) |
| `exclude_title_exceptions` | Phrases ignored by that check, e.g. "member of technical staff" |
| `internship` | Latest start date and min/max duration (sent to the LLM as hard constraints; Internshala durations are also checked locally). Internship titles naming a later season ("Summer 2027") are dropped based on the date |
| `full_time.max_experience_years` | "3+ years" in a description drops a full-time role before the LLM sees it |
| `locations.accept` | Location must mention one of these (empty location is kept) |
| `max_job_age_days` | Older postings are dropped (not for Greenhouse/Lever/Ashby, which only list open jobs) |
| `scoring` | Model and fallback models, batch size, requests/minute, per-run cap, dashboard minimum score |
| `sources` | Turn each source on/off and set its queries / companies |

Words are matched whole, so `ii` excludes "SDE II" but not "ASCII", and `intern` doesn't match "internal". A space or hyphen inside a term also matches a hyphen or no gap, so `front end` matches "Front End", "front-end" and "Frontend".

## Sources

| Source | Key needed | Reliability | Notes |
|---|---|---|---|
| **JobSpy** → LinkedIn, Indeed, Naukri, Glassdoor | none | medium | Scraping. LinkedIn throttles one IP after ~10 pages, so keep `results_per_query` around 20 and run a few times a day at most. |
| **Greenhouse / Lever / Ashby** | none | high | Official public JSON APIs, straight from the company. Add the companies you want; check tokens with `python -m talash check-boards`. |
| **Adzuna** | free key | high | Has an India endpoint (`country: in`). |
| **JSearch** (RapidAPI) | free key | high | Google-for-Jobs results; free tier is small, so it's budgeted to ~150 requests/month. |
| **Remotive, RemoteOK** | none | high | Remote roles; most are US/EU-only and get filtered, the rest are checked by the LLM for India eligibility. |
| **Internshala** | none | medium | Scrapes listing pages. Matches listings by their `/internship/detail/` links, so it survives small redesigns; a big one shows up in the log as "0 listings parsed". |

A failing source (or one failing page, query or company) is recorded, shown in the dashboard after the run, and the run carries on with the rest. Adding a source = one class with a `fetch()` that yields `Job`s, registered in `talash/sources/__init__.py`.

## How scoring works

1. **De-duplication.** The same company + title from several boards becomes one job (company suffixes like "Pvt Ltd" are ignored), keeping the richest description and remembering every board it was seen on.
2. **Cheap filters** drop clear misfits and store the reason. You can see them all under *Filtered out* in the dashboard, so nothing disappears silently.
3. **Keyword pre-ranking** decides which jobs the LLM looks at first when there are more than `max_jobs_per_run`.
4. **Gemini** reads your profile plus up to 8 jobs per request and returns structured JSON per job: score 0–100, verdict (apply / maybe / skip), a one-line summary of what the role really is, why, matched skills, gaps, red flags (start date, duration, experience, unpaid, fee-charging…), location eligibility and pay. Jobs that violate a hard constraint are capped at 30.
5. Results are saved batch by batch. Per-minute limits are retried with backoff on the same model. If the model can't serve (see *Fallback models*), the run moves to the next model in `fallback_models`; if none is left, scoring stops cleanly and the rest are scored next run.

### Fallback models

```yaml
scoring:
  model: gemini-3.8-flash
  fallback_models: [gemini-3.5-flash, gemini-3.5-flash-lite, gemini-2.5-flash]
```

| The current model… | What happens |
|---|---|
| hits the per-minute limit (429) | throttle and retry, same model |
| is overloaded (503, "high demand", UNAVAILABLE) | one retry after ~15 s, then the next model |
| doesn't exist (404) or has used up its daily quota | the next model, straight away |

The batch that hit the problem is sent again to the new model, so no job is skipped, and the run stays on that model (it doesn't go back to an overloaded one for every batch). The next run starts from `model` again. Each switch is logged (`gemini-3.8-flash overloaded (503) → switching to gemini-3.5-flash`), the run summary lists `models_used`, `model_switches` and `scoring_stopped`, and the dashboard shows which model scored each job under *Details*. Without `fallback_models`, only `model` is used, as before. It works the same with `openai_compat`.

Free-tier daily limits are small and Google changes them, so the defaults (80 jobs per run in 10 requests, a run every 8 hours) stay modest. Daily quotas are per model, so `fallback_models` also stretches the free tier. If the dashboard keeps showing jobs "waiting for scoring", raise `jobs_per_request`, run less often, or add a Flash-Lite model to the list, which usually has a bigger free allowance.

Scored jobs are never re-scored unless a much richer description turns up later. Your statuses and notes are never overwritten by a run.

### Using another LLM

Set `scoring.provider: openai_compat`, `base_url` and `model`, and put the key in `LLM_API_KEY`. Works with OpenAI, Groq, OpenRouter, or a local Ollama (`base_url: http://localhost:11434/v1`, no key).

## Dashboard

- Tabs: To review → Saved → Applied → Interview → Offer / Rejected / Skipped, plus *All* and *Filtered out*
- Filter by internship / full-time, minimum score, source; search; sort by fit or recency
- Side panel with the LLM's reasoning, skills you have vs gaps, red flags, every listing link, the full description and your own notes
- Keyboard: `j`/`k` move, `enter` open, `s` save, `a` applied, `x` skip, `o` open link, `/` search
- Light and dark mode

API docs at `/api/docs`.

## CLI

```bash
python -m talash run                    # fetch + filter + score
python -m talash run --no-score         # fetch + filter only (no LLM calls)
python -m talash run --only internshala lever
python -m talash score                  # score what's waiting, no fetching
python -m talash top -n 20              # best unseen matches in the terminal
python -m talash check-boards           # validate Greenhouse/Lever/Ashby company tokens
python -m talash serve [--port 8000] [--no-schedule]
```

## Tests

```bash
pytest
```

Offline: parsers run on fixtures and a fake LLM stands in for Gemini, so no network or key is needed. Covers filters, Internshala/JobSpy parsing, batching, retry, quota handling and model fallback, the full pipeline and the API.

## Project layout

```
talash/
  sources/        one module per source family (jobspy, ats, aggregators, internshala)
  filters.py      deterministic filters + keyword pre-ranking
  scorer.py       prompt, batching, rate limiting, Gemini / OpenAI-compatible back-ends
  pipeline.py     the run: fetch → dedupe → filter → store → score
  db.py           SQLite store (jobs + runs)
  web/            FastAPI app + static/index.html dashboard
  cli.py
config.yaml       rules and sources
profile.md        you, in plain English
```

## Compared with the reference project

[ArnabTechiee/ai-job-application-agent](https://github.com/ArnabTechiee/ai-job-application-agent) is an n8n workflow (Remotive + Adzuna → Gemini score → drafts → Google Sheet). Talash keeps the same idea of LLM fit scoring with a human in the loop, and differs in that it is plain Python, covers Indian boards (Naukri, Internshala) and company career pages, de-duplicates across runs and sources, filters before calling the LLM, batches LLM calls to fit the free tier, and replaces the spreadsheet with a status-tracking dashboard.

## Limitations

- Scraped sources (JobSpy, Internshala) can break when sites change, and LinkedIn may rate-limit you.
- LLM scores are a sorting aid, not a verdict. Read the listing before applying.
- Start dates are rarely stated outside Internshala, so "can start by 20 Jan" is often "not stated"; the LLM flags it rather than guessing.
- Respect each site's terms; keep run frequency modest.

## Ideas for next steps

- Tailored cover note / LinkedIn message drafts for saved jobs
- Telegram or email alert when something scores 85+
- Semantic matching of your projects to each job (embeddings + Pinecone) for sharper "why" text
