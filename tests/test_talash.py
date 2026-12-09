"""Offline tests: no network, no API key. A fake LLM stands in for Gemini."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from talash.config import Settings
from talash.db import DB
from talash.filters import apply_filters, classify_kind, min_years_required
from talash.models import Job
from talash.pipeline import merge_duplicates, run_once
from talash.scorer import LLMError, Scorer, build_prompt
from talash.sources.internshala import parse_listing
from talash.sources.jobspy_source import JobSpySource

ROOT = Path(__file__).resolve().parents[1]
FIX = Path(__file__).parent / "fixtures"
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())
NOW = datetime.now(timezone.utc)
CFG6 = {**CFG, "scoring": {**CFG["scoring"], "jobs_per_request": 6}}   # fixed batch size for scorer tests


def job(**kw) -> Job:
    base = dict(source="test", title="Software Engineer Intern", company="Acme", url="https://x/1",
                location="Bengaluru, India", description="Python, FastAPI and Redis.", posted_at=NOW)
    base.update(kw)
    return Job(**base)


# ── filters ─────────────────────────────────────────────
@pytest.mark.parametrize("title,expect", [
    ("Software Engineer Intern", ""),
    ("Senior Backend Engineer", "title has 'senior'"),
    ("SDE II", "title has 'sde ii'"),
    ("Sales Executive", "title has 'sales'"),
    ("HR Generalist", "title matches none of your roles"),
    ("Backend Developer (ASCII tools)", ""),          # 'ii' must not match inside 'ascii'
    ("Software Engineering Intern - Summer 2027", "summer 2027 start is after 2027-01-20"),
])
def test_title_filters(title, expect):
    assert apply_filters(job(title=title), CFG, NOW) == expect


def test_location_and_remote_filters():
    assert apply_filters(job(location="Berlin, Germany"), CFG, NOW).startswith("location")
    assert apply_filters(job(location="Remote — USA only", remote=True), CFG, NOW).startswith("remote but")
    assert apply_filters(job(location="Remote — Anywhere", remote=True), CFG, NOW) == ""
    assert apply_filters(job(location=""), CFG, NOW) == ""   # unknown: let the LLM decide


def test_age_and_experience_filters():
    assert "days ago" in apply_filters(job(posted_at=NOW - timedelta(days=30)), CFG, NOW)
    ft = job(title="Backend Developer", description="We need 3+ years of experience with Python.")
    assert apply_filters(ft, CFG, NOW) == "needs 3+ years"
    ok = job(title="Backend Developer", description="0-1 years experience. Freshers welcome.")
    assert apply_filters(ok, CFG, NOW) == ""
    assert min_years_required("Experience: 2-4 years") == 2
    assert min_years_required("Founded 10 years ago, great culture") is None


def test_internship_duration_filter():
    short = job(duration_hint="2 Months")
    assert apply_filters(short, CFG, NOW) == "only 2 Months"
    assert apply_filters(job(duration_hint="6 Months"), CFG, NOW) == ""


def test_kind_and_dedupe():
    assert classify_kind(job(title="Software Engineer", employment_type="Internship")) == "internship"
    assert classify_kind(job(title="Internal Tools Engineer")) == "full_time"
    a = job(company="Acme Technologies Pvt. Ltd.", source="jobspy:naukri", description="short")
    b = job(company="ACME", source="jobspy:linkedin", description="much longer description " * 20)
    merged = merge_duplicates([a, b])
    assert len(merged) == 1 and merged[0].source == "jobspy:linkedin"
    assert merged[0].extra["also_on"] == [["jobspy:naukri", "https://x/1"]]


# ── sources (parsing only) ──────────────────────────────
def test_internshala_parser():
    jobs = parse_listing((FIX / "internshala_listing.html").read_text(), "https://internshala.com/x")
    assert len(jobs) == 3
    sf = jobs[0]
    assert (sf.title, sf.company, sf.location) == ("Software Development", "Salesforce", "Bangalore, India")
    assert sf.duration_hint == "6 Months" and "1,00,000" in sf.stipend_or_salary
    assert sf.start_hint.lower().startswith("starts immediately")
    assert jobs[1].location == "Work from home, India" and jobs[1].remote
    # third card only has a bare link: falls back to the URL slug
    assert jobs[2].company == "Acme Labs" and jobs[2].employment_type == "Full-time job"


def test_jobspy_row_mapping():
    row = {"site": "naukri", "title": "SDE Intern", "company": "Foo", "job_url": "https://n/1",
           "job_url_direct": float("nan"), "location": {"city": "Pune", "state": "MH", "country": "India"},
           "date_posted": NOW.date(), "job_type": ["internship"], "min_amount": 20000.0,
           "max_amount": 30000.0, "currency": "INR", "interval": "monthly", "is_remote": False,
           "description": "Work on APIs", "experience_range": "0-1 Yrs"}
    j = JobSpySource._to_job(row)
    assert j.source == "jobspy:naukri" and j.url == "https://n/1"
    assert j.location == "Pune, MH, India" and j.employment_type == "internship"
    assert "20,000–30,000" in j.stipend_or_salary and j.posted_at.tzinfo


# ── scorer ──────────────────────────────────────────────
def fake_llm(system, prompt, model=None):
    assert "Hard constraints" in system and "2027-01-20" in system
    out = []
    for line in prompt.splitlines():
        if line.startswith("### J"):
            jid = line[4:].strip()
            out.append({"id": jid, "score": 82, "verdict": "apply", "kind": "internship",
                        "role_summary": "Backend intern", "why": "Good match.", "matched_skills": ["Python"],
                        "missing_skills": [], "red_flags": [], "location_ok": True,
                        "experience_required": "0", "pay": ""})
    return out


def test_scorer_batches_and_maps_ids():
    rows = [{"uid": f"u{i}", "title": "SDE Intern", "company": "C", "description": "d"} for i in range(7)]
    calls, got = [], {}
    def llm(system, prompt, model=None):
        calls.append(prompt)
        return fake_llm(system, prompt)
    n = Scorer(llm, CFG6, "profile", sleep=lambda s: None).score(rows, on_result=got.__setitem__)
    assert n == 7 and len(calls) == 2 and set(got) == {f"u{i}" for i in range(7)}


def test_scorer_retries_then_stops_on_daily_quota():
    state = {"n": 0}
    def llm(system, prompt, model=None):
        state["n"] += 1
        if state["n"] == 1:
            raise LLMError(429, "Resource exhausted, retry in 2s")
        if state["n"] == 2:
            return fake_llm(system, prompt)
        raise LLMError(429, "Quota exceeded for GenerateRequestsPerDay")
    rows = [{"uid": f"u{i}", "title": "t", "company": "c"} for i in range(12)]
    got = {}
    n = Scorer(llm, CFG6, "p", sleep=lambda s: None).score(rows, on_result=got.__setitem__)
    assert n == 6   # first batch after one retry, then the daily quota stops the run cleanly


def test_prompt_contains_profile_and_jobs():
    prompt, ids = build_prompt("I am Jaideep", [{"uid": "abc", "title": "SDE Intern", "company": "X"}])
    assert "I am Jaideep" in prompt and "### J1" in prompt and ids == {"J1": "abc"}


# ── end to end ──────────────────────────────────────────
def test_pipeline_end_to_end(tmp_path):
    settings = Settings(root=ROOT, cfg=CFG, env={}, profile_text=(ROOT / "profile.example.md").read_text())
    db = DB(tmp_path / "t.db")
    jobs = [job(title="Backend Intern", company="A", url="https://a"),
            job(title="Senior Engineer", company="B", url="https://b"),
            job(title="ML Intern", company="C", url="https://c", source="internshala")]
    fetch = lambda: (jobs, {"test": 3}, {})
    s = run_once(settings, db, fetcher=fetch, llm=fake_llm)
    assert s["ok"] and s["new_jobs"] == 3 and s["passed"] == 2 and s["scored"] == 2
    rows, total = db.query(min_score=60, status="new")
    assert total == 2 and rows[0]["llm"]["verdict"] == "apply"

    db.update_job(rows[0]["uid"], status="applied", notes="emailed HR")
    s2 = run_once(settings, db, fetcher=fetch, llm=fake_llm)   # re-run: nothing new, status kept
    assert s2["new_jobs"] == 0 and s2["scored"] == 0
    assert db.get(rows[0]["uid"])["status"] == "applied"


def test_api(tmp_path):
    from fastapi.testclient import TestClient
    from talash.web.app import create_app
    settings = Settings(root=ROOT, cfg=CFG, env={}, profile_text="p")
    db = DB(tmp_path / "a.db")
    run_once(settings, db, fetcher=lambda: ([job()], {}, {}), llm=fake_llm)
    c = TestClient(create_app(settings, db))
    assert c.get("/").status_code == 200
    data = c.get("/api/jobs").json()
    assert data["total"] == 1
    uid = data["jobs"][0]["uid"]
    assert c.patch(f"/api/jobs/{uid}", json={"status": "saved"}).json()["status"] == "saved"
    assert c.patch(f"/api/jobs/{uid}", json={"status": "bogus"}).status_code == 400
    st = c.get("/api/stats").json()
    assert st["by_status"]["saved"] == 1 and st["last_run"]["scored"] == 1
