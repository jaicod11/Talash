"""Cheap, deterministic filters that run before any LLM call.

They only drop jobs that are *clearly* wrong (senior titles, wrong country,
too old, 3+ years required). Anything borderline is kept and left to the LLM,
which reads the full description.
"""
from __future__ import annotations

import re
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache

from .models import Job

INTERN_TITLE_RE = re.compile(r"\b(intern|interns|internship|internships)\b", re.I)
TRAINEE_TITLE_RE = re.compile(r"\b(trainee|trainees|apprentice|apprenticeship)\b", re.I)
INTERN_TYPE_RE = re.compile(r"\bintern", re.I)
FULL_TIME_TYPE_RE = re.compile(r"full[\s_-]?time|\bpermanent\b", re.I)

# Company career boards only list jobs that are open right now, so the date a job
# was first published there says nothing about whether you can still apply.
OPEN_ONLY_SOURCES = ("greenhouse", "lever", "ashby")

GLOBAL_OK = ("anywhere", "worldwide", "global", "asia", "apac")
# Words that say *how* a job is remote rather than *where* it is restricted to.
_GENERIC_LOC = re.compile(r"\b(?:remote|work from home|wfh|hybrid|on-?site|anywhere|worldwide|global|"
                          r"only|in|or|and|from|based|fully|first)\b|[^\w\s]|\d", re.I)
_NOT_PLACES = {"remote", "work from home", "wfh", "anywhere", "hybrid"}


@lru_cache(maxsize=1024)
def _word_re(term: str) -> re.Pattern:
    """Whole-word match, so 'ii' doesn't hit 'ascii' and 'intern' doesn't hit 'internal'.
    A space or hyphen inside a term matches a space, a hyphen or nothing:
    'front end' matches 'Front End', 'front-end' and 'frontend'."""
    parts = [re.escape(p) for p in re.split(r"[\s\-]+", term.strip().lower()) if p]
    if not parts:
        return re.compile(r"(?!x)x")  # matches nothing
    return re.compile(r"(?<![a-z0-9])" + r"[\s\-]*".join(parts) + r"(?![a-z0-9])", re.I)


def has_term(text: str, terms) -> str:
    for t in terms or []:
        if t and _word_re(str(t)).search(text or ""):
            return str(t)
    return ""


def _strip_terms(text: str, terms) -> str:
    for t in terms or []:
        if t:
            text = _word_re(str(t)).sub(" ", text)
    return text


def classify_kind(job: Job) -> str:
    """'Intern' in the title or type wins. Otherwise a source that says the job is
    full-time is believed, even if the title says 'Trainee' (Graduate Engineer
    Trainee is a full-time fresher role). Trainee/apprentice titles only count as
    internships when the source gives no type at all."""
    etype = job.employment_type or ""
    if INTERN_TITLE_RE.search(job.title or "") or INTERN_TYPE_RE.search(etype):
        return "internship"
    if FULL_TIME_TYPE_RE.search(etype):
        return "full_time"
    if not etype.strip() and TRAINEE_TITLE_RE.search(job.title or ""):
        return "internship"
    return "full_time"


# ── internship seasons ───────────────────────────────────────

_SEASON_START = {"summer": (5, 1), "fall": (8, 1), "autumn": (8, 1)}
_SEASON_RE = re.compile(r"\b(summer|fall|autumn)\b\D{0,25}?\b(20\d\d)\b|\b(20\d\d)\b\D{0,25}?\b(summer|fall|autumn)\b",
                        re.I)


def latest_start_date(cfg: dict) -> date | None:
    v = (cfg.get("internship") or {}).get("latest_start_date")
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    try:
        return date.fromisoformat(str(v).strip())
    except (TypeError, ValueError):
        return None


def next_summer(latest: date) -> int:
    """The first summer whose internships start after `latest` (they start around May)."""
    return latest.year if date(latest.year, *_SEASON_START["summer"]) > latest else latest.year + 1


def late_season(title: str, latest: date | None) -> str:
    """'summer 2027' if the title names a season that starts after `latest`, else ''."""
    if not latest:
        return ""
    for m in _SEASON_RE.finditer(title or ""):
        season = (m.group(1) or m.group(4)).lower()
        year = int(m.group(2) or m.group(3))
        if date(year, *_SEASON_START[season]) > latest:
            return f"{season} {year}"
    return ""


# ── experience ───────────────────────────────────────────────

_NUM = r"(?<![\d.])(?P<n>\d{1,2}(?:\.\d{1,2})?)"
_RANGE = r"\s*\+?\s*(?:(?:-|–|to)\s*\d{1,2}(?:\.\d{1,2})?\s*\+?\s*)?"
_YRS = r"(?:years?|yrs?)\b"
_EXP_PATTERNS = [
    # "3+ years of experience", "2-4 yrs relevant experience"
    re.compile(_NUM + _RANGE + _YRS + r"(?:\s+of)?(?P<gap>(?:\s+[\w-]+){0,4}?)\s+experience", re.I),
    # "experience: 3 years", "experience of at least 2 yrs", "Experience: up to 2 years"
    re.compile(r"experience\s*(?:of|:|-|–)?\s*(?P<cap>up\s*to\s+|upto\s+|max(?:imum)?\.?\s+(?:of\s+)?|"
               r"not\s+more\s+than\s+)?(?:at\s+least\s+|minimum\s+(?:of\s+)?|min\.?\s+)?"
               + _NUM + _RANGE + _YRS, re.I),
    # "minimum 2 years" (but not "at least 18 years of age")
    re.compile(r"(?:minimum|at\s+least|min\.?)\s+(?:of\s+)?" + _NUM + r"\s*\+?\s*" + _YRS
               + r"(?!\s+(?:of\s+age|old)\b)", re.I),
]
# Words between "N years" and "experience" that mean it isn't a requirement:
# "2 years ago with deep experience", "10 years old company with experience", "2 year bond, no experience"
_GAP_STOP = {"ago", "old", "bond", "agreement", "age", "aged", "no"}
_UPPER_BOUND = re.compile(r"(?:up\s*to|upto|not\s+more\s+than|no\s+more\s+than|maximum(?:\s+of)?|max\.?|"
                          r"less\s+than|under|below|within)\s*$", re.I)
_MONTHS_TO = re.compile(r"(\d{1,2})\s*(?:months?|mos?)\s*(?:-|–|to)\s*$", re.I)
_MARKDOWN = re.compile(r"[*_`]+|\\(?=[^\w\s])")


def min_years_required(text: str, experience_range: str = "") -> int | float | None:
    """Smallest 'N years' requirement found, or None. Smallest = least likely to wrongly drop."""
    text = _MARKDOWN.sub("", text or "")      # JobSpy gives markdown: "**2+ years** of experience"
    found: list[float] = []
    for pat in _EXP_PATTERNS:
        for m in pat.finditer(text):
            gap = (m.groupdict().get("gap") or "").lower().split()
            if _GAP_STOP.intersection(gap):
                continue
            before = text[max(0, m.start("n") - 30):m.start("n")]
            if m.groupdict().get("cap") or _UPPER_BOUND.search(before):
                found.append(0)               # "up to 2 years" is a ceiling, freshers qualify
                continue
            months = _MONTHS_TO.search(before)
            if months:                        # "6 months to 2 years"
                found.append(int(months.group(1)) / 12)
                continue
            found.append(float(m.group("n")))
    m = re.match(r"\s*(\d{1,2})", experience_range or "")  # Naukri gives "2-5 Yrs"
    if m:
        found.append(float(m.group(1)))
    found = [n for n in found if n <= 20]
    if not found:
        return None
    n = min(found)
    return int(n) if n == int(n) else round(n, 2)


def duration_months(hint: str) -> float | None:
    m = re.search(r"(\d+(?:\.\d+)?)\s*(month|week)", hint or "", re.I)
    if not m:
        return None
    n = float(m.group(1))
    return n if m.group(2).lower().startswith("month") else n / 4.3


# ── the filter ───────────────────────────────────────────────

def apply_filters(job: Job, cfg: dict, now: datetime | None = None) -> str:
    """Returns '' if the job passes, else a short human-readable reason."""
    now = now or datetime.now(timezone.utc)
    title = job.title or ""
    if not title.strip() or not job.url:
        return "missing title/url"

    job.kind = classify_kind(job)
    if job.kind == "internship" and not (cfg.get("internship") or {}).get("enabled", True):
        return "internships disabled"
    if job.kind == "full_time" and not (cfg.get("full_time") or {}).get("enabled", True):
        return "full-time disabled"

    # "Member of Technical Staff" is an entry-level title even though "staff" is excluded.
    bad = has_term(_strip_terms(title, cfg.get("exclude_title_exceptions")), cfg.get("exclude_title_keywords"))
    if bad:
        return f"title has '{bad}'"
    if job.kind == "internship":
        latest = latest_start_date(cfg)
        season = late_season(title, latest)
        if season:
            return f"{season} start is after {latest.isoformat()}"
    roles = cfg.get("roles") or []
    if roles and not has_term(title, roles):
        return "title matches none of your roles"

    max_age = cfg.get("max_job_age_days")
    open_only = job.source.split(":")[0] in OPEN_ONLY_SOURCES
    if max_age and job.posted_at and not open_only:
        posted = job.posted_at if job.posted_at.tzinfo else job.posted_at.replace(tzinfo=timezone.utc)
        if now - posted > timedelta(days=int(max_age)):
            return f"posted over {max_age} days ago"

    loc = (job.location or "").lower()
    accept = (cfg.get("locations") or {}).get("accept") or []
    if loc and accept and not has_term(loc, accept):
        return f"location '{job.location[:40]}'"
    is_remote = bool(job.remote) or bool(has_term(loc, ["remote", "work from home", "wfh"]))
    if is_remote and loc:
        india = ["india"] + [a for a in accept if str(a).lower() not in _NOT_PLACES]
        restricted_to = _GENERIC_LOC.sub(" ", loc).split()   # what's left once "remote" etc. are gone
        if restricted_to and not has_term(loc, india) and not has_term(loc, GLOBAL_OK):
            return f"remote but restricted to '{job.location[:40]}'"

    if job.kind == "full_time":
        max_exp = (cfg.get("full_time") or {}).get("max_experience_years")
        if max_exp is not None:
            need = min_years_required(job.description, str(job.extra.get("experience_range", "")))
            if need is not None and need > float(max_exp):
                return f"needs {need}+ years"
    else:
        min_months = (cfg.get("internship") or {}).get("min_duration_months")
        months = duration_months(job.duration_hint)
        if min_months and months is not None and months < float(min_months) - 0.2:
            return f"only {job.duration_hint}"
    return ""


def keyword_score(job: Job, skills: list[str], roles: list[str]) -> int:
    """0–100 rough relevance, used only to decide which jobs the LLM scores first."""
    text = f"{job.title} {job.description}".lower()
    hits = sum(1 for s in skills if s and _word_re(s).search(text))
    score = min(hits, 8) * 7
    if has_term(job.title, roles):
        score += 20
    if "india" in (job.location or "").lower() or has_term(job.location, ["bengaluru", "bangalore", "hyderabad"]):
        score += 10
    if job.description and len(job.description) > 400:
        score += 5   # richer descriptions give the LLM more to go on
    if job.stipend_or_salary:
        score += 3
    return min(score, 100)


DEFAULT_SKILLS = ["python", "node", "node.js", "react", "docker", "langchain", "pinecone",
                  "websockets", "redis", "fastapi", "rag", "llm", "machine learning", "sql",
                  "javascript", "typescript", "backend", "api", "computer vision"]
