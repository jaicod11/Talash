"""Model fallback in scoring: scoring.fallback_models are tried in order when the current
model can't serve (overloaded after one retry, not found, daily quota used up). Offline."""
from __future__ import annotations

import json
import logging
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient

import talash.scorer as scorer_mod
from talash.config import Settings
from talash.db import DB
from talash.models import Job
from talash.pipeline import run_once
from talash.scorer import (DEFAULT_MODEL, GeminiLLM, LLMError, OpenAICompatLLM, Scorer, classify_error,
                           model_chain)
from talash.web.app import create_app

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())
PROFILE = (ROOT / "profile.example.md").read_text()
P, F1, F2, F3 = "gemini-3.8-flash", "gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-2.5-flash"
CHAIN = [P, F1, F2, F3]


# Error texts as GeminiLLM produces them: LLMError(e.code, str(e)) of google-genai's errors.
def overloaded():
    return LLMError(503, "503 UNAVAILABLE. {'error': {'code': 503, 'message': 'This model is currently "
                         "experiencing high demand. Spikes in demand are usually temporary. Please try again "
                         "later.', 'status': 'UNAVAILABLE'}}")


def not_found():
    return LLMError(404, "404 NOT_FOUND. {'error': {'code': 404, 'message': 'models/gemini-3.8-flash is not "
                         "found for API version v1beta, or is not supported for generateContent.', "
                         "'status': 'NOT_FOUND'}}")


def daily_quota():
    return LLMError(429, "429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded your current "
                         "quota.', 'details': [{'violations': [{'quotaId': "
                         "'GenerateRequestsPerDayPerProjectPerModel-FreeTier'}]}]}}")


def per_minute():
    return LLMError(429, "429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded your current "
                         "quota. Please retry in 3.2s.', 'details': [{'violations': [{'quotaId': "
                         "'GenerateRequestsPerMinutePerProjectPerModel-FreeTier'}]}]}}")


def answers(prompt: str) -> list[dict]:
    return [{"id": line[4:].strip(), "score": 75, "verdict": "apply", "kind": "internship", "role_summary": "r",
             "why": "w", "matched_skills": [], "missing_skills": [], "red_flags": [], "location_ok": True,
             "experience_required": "0", "pay": ""}
            for line in prompt.splitlines() if line.startswith("### J")]


class ScriptedLLM:
    """Plays a script per model: a list of outcomes ("ok" or an error factory), one per call;
    the last outcome repeats. Models not in the script always answer."""

    def __init__(self, script: dict):
        self.script = {m: list(steps) for m, steps in script.items()}
        self.calls: list[str] = []

    def __call__(self, system, prompt, model=None):
        self.calls.append(model)
        steps = self.script.get(model, ["ok"])
        step = steps.pop(0) if len(steps) > 1 else steps[0]
        if step != "ok":
            raise step()
        return answers(prompt)


def scoring_cfg(chain=CHAIN, **extra) -> dict:
    scoring = {**CFG["scoring"], "model": chain[0], "jobs_per_request": 4, "requests_per_minute": 0, **extra}
    if len(chain) > 1:
        scoring["fallback_models"] = list(chain[1:])
    else:
        scoring.pop("fallback_models", None)
    return {**CFG, "scoring": scoring}


def score(llm, n_rows=8, chain=CHAIN):
    sleeps, got, missed = [], {}, []
    sc = Scorer(llm, scoring_cfg(chain), PROFILE, sleep=sleeps.append)
    rows = [{"uid": f"u{i}", "title": "SDE Intern", "company": f"C{i}"} for i in range(n_rows)]
    n = sc.score(rows, on_result=got.__setitem__, on_miss=missed.extend)
    return SimpleNamespace(sc=sc, n=n, got=got, missed=missed, sleeps=sleeps, calls=llm.calls)


def jobs(prefix: str, n: int) -> list[Job]:
    now = datetime.now(timezone.utc)
    return [Job(source="test", title="Software Engineer Intern", company=f"{prefix}{i}", url=f"https://x/{prefix}{i}",
                location="Bengaluru, India", description="Python and SQL.", posted_at=now) for i in range(n)]


def settings(chain=CHAIN) -> Settings:
    return Settings(root=ROOT, cfg=scoring_cfg(chain), env={}, profile_text=PROFILE)


# ── the scenarios ───────────────────────────────────────

def test_overloaded_twice_then_fallback_scores_the_batch(caplog):
    caplog.set_level(logging.INFO, logger="talash")
    r = score(ScriptedLLM({P: [overloaded]}))
    assert r.calls == [P, P, F1, F1]              # retry once on the primary, then the same batch on F1
    assert r.sleeps == [15.0]
    assert r.n == 8 and r.missed == []
    assert {res["model"] for res in r.got.values()} == {F1}
    assert r.sc.switches == [{"from": P, "to": F1, "reason": "overloaded (503)"}]
    assert "gemini-3.8-flash overloaded (503) → switching to gemini-3.5-flash" in caplog.text


def test_overloaded_once_then_the_retry_works():
    r = score(ScriptedLLM({P: [overloaded, "ok"]}))
    assert r.calls == [P, P, P] and r.sc.switches == [] and r.sleeps == [15.0]
    assert {res["model"] for res in r.got.values()} == {P}


def test_not_found_switches_immediately():
    r = score(ScriptedLLM({P: [not_found]}))
    assert r.calls == [P, F1, F1] and r.sleeps == []          # no retry on a model that doesn't exist
    assert r.n == 8 and r.sc.switches == [{"from": P, "to": F1, "reason": "not found (404)"}]


def test_daily_quota_moves_to_the_next_model():
    r = score(ScriptedLLM({P: ["ok", daily_quota]}))
    assert r.calls == [P, P, F1] and r.sleeps == []
    assert r.n == 8 and r.sc.used == {P: 4, F1: 4}
    assert [r.got[f"u{i}"]["model"] for i in range(8)] == [P] * 4 + [F1] * 4
    assert r.sc.switches == [{"from": P, "to": F1, "reason": "daily quota used up (429)"}]
    # several models out of quota: keeps going down the list within the same batch
    r = score(ScriptedLLM({P: [daily_quota], F1: [daily_quota]}))
    assert r.calls == [P, F1, F2, F2] and {res["model"] for res in r.got.values()} == {F2}


def test_every_model_failing_stops_cleanly_and_leaves_jobs_unscored(tmp_path, monkeypatch):
    monkeypatch.setattr(scorer_mod, "OVERLOAD_RETRY_S", 0.0)
    db = DB(tmp_path / "t.db")
    llm = ScriptedLLM({P: [overloaded], F1: [not_found], F2: [daily_quota], F3: [overloaded]})
    s = run_once(settings(), db, fetcher=lambda: (jobs("A", 8), {}, {}), llm=llm)
    assert s["ok"] and s["scored"] == 0
    assert llm.calls == [P, P, F1, F2, F3, F3]       # one batch through the whole list, then stop
    assert [sw["to"] for sw in s["model_switches"]] == [F1, F2, F3]
    assert s["scoring_stopped"] == "gemini-2.5-flash overloaded (503) and no fallback model is left"
    assert len(db.unscored(100)) == 8                # nobody penalised: all wait for the next run
    assert db.stats(0)["awaiting_score"] == 8


def test_run_stays_on_the_fallback_after_switching():
    # the primary would answer again from its 3rd call on: the run must not go back to it
    r = score(ScriptedLLM({P: [overloaded, overloaded, "ok"]}), n_rows=16)
    assert r.calls == [P, P, F1, F1, F1, F1]
    assert r.n == 16 and r.sc.used == {F1: 16}


def test_next_run_starts_from_the_primary(tmp_path, monkeypatch):
    monkeypatch.setattr(scorer_mod, "OVERLOAD_RETRY_S", 0.0)
    db = DB(tmp_path / "t.db")
    llm = ScriptedLLM({P: [overloaded, overloaded, "ok"]})     # busy during run 1, fine by run 2
    first = run_once(settings(), db, fetcher=lambda: (jobs("A", 8), {}, {}), llm=llm)
    assert llm.calls == [P, P, F1, F1]
    assert first["models_used"] == {F1: 8} and len(first["model_switches"]) == 1

    llm.calls.clear()
    second = run_once(settings(), db, fetcher=lambda: (jobs("B", 8), {}, {}), llm=llm)
    assert llm.calls == [P, P]
    assert second["models_used"] == {P: 8} and second["model_switches"] == []


# ── record keeping ──────────────────────────────────────

def test_model_is_saved_per_job_and_per_run(tmp_path, monkeypatch):
    monkeypatch.setattr(scorer_mod, "OVERLOAD_RETRY_S", 0.0)
    db = DB(tmp_path / "t.db")
    batch = jobs("A", 8)
    run_once(settings(), db, fetcher=lambda: (batch, {}, {}), llm=ScriptedLLM({P: ["ok", daily_quota]}))
    c = TestClient(create_app(settings(), db))
    models = {j.uid: c.get(f"/api/jobs/{j.uid}").json()["llm"]["model"] for j in batch}
    assert Counter(models.values()) == {P: 4, F1: 4}

    last = c.get("/api/stats").json()["last_run"]
    assert json.loads(last["models"]) == {
        "models_used": {P: 4, F1: 4}, "scoring_stopped": "",
        "model_switches": [{"from": P, "to": F1, "reason": "daily quota used up (429)"}]}
    assert c.get("/api/config").json()["fallback_models"] == [F1, F2, F3]
    html = (ROOT / "talash" / "web" / "static" / "index.html").read_text()
    assert 'field("Scored by", txt(L.model))' in html      # shown under Details in the drawer


def test_old_database_gets_the_runs_models_column(tmp_path):
    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE runs (id INTEGER PRIMARY KEY AUTOINCREMENT, started_at TEXT, finished_at TEXT, "
                "ok INTEGER, fetched INTEGER, unique_jobs INTEGER, new_jobs INTEGER, passed INTEGER, "
                "scored INTEGER, by_source TEXT, errors TEXT)")
    con.commit()
    con.close()
    db = DB(path)
    db.record_run(started_at="x", ok=1, models={"models_used": {P: 1}})
    assert json.loads(db.stats(0)["last_run"]["models"]) == {"models_used": {P: 1}}


# ── unchanged behaviour ─────────────────────────────────

def test_per_minute_limit_is_retried_on_the_same_model():
    r = score(ScriptedLLM({P: [per_minute, "ok"]}))
    assert r.calls == [P, P, P] and r.sleeps == [4.2] and r.sc.switches == []
    r = score(ScriptedLLM({P: [per_minute]}), n_rows=4)        # still limited after 3 retries
    assert r.calls == [P] * 4 and r.sc.switches == [] and r.n == 0


def test_without_fallback_models_behaves_as_before():
    assert model_chain({"model": P}) == [P] and model_chain({}) == [DEFAULT_MODEL]
    assert model_chain({"model": P, "fallback_models": [F1, P, "", None, f" {F2} "]}) == [P, F1, F2]
    assert model_chain({"model": P, "fallback_models": F1}) == [P, F1]
    assert model_chain(CFG["scoring"]) == CHAIN

    r = score(ScriptedLLM({P: [overloaded]}), chain=[P])      # 3 retries with backoff, then the batch fails
    assert r.calls == [P] * 8 and r.sleeps == [20.0, 40.0, 80.0] * 2 and r.n == 0
    r = score(ScriptedLLM({P: [not_found]}), chain=[P])        # each batch fails, no retry
    assert r.calls == [P, P] and r.sleeps == []
    r = score(ScriptedLLM({P: ["ok", daily_quota]}), chain=[P])  # daily quota stops the run
    assert r.calls == [P, P] and r.n == 4 and r.sc.stopped.startswith(f"{P} daily quota used up")


def test_error_classification():
    assert classify_error(overloaded()) == "overloaded"
    assert classify_error(LLMError(500, "500 INTERNAL. The model is overloaded.")) == "overloaded"
    assert classify_error(LLMError(500, "500 INTERNAL. An internal error has occurred.")) == "other"
    assert classify_error(not_found()) == "not_found"
    assert classify_error(daily_quota()) == "daily"
    assert classify_error(LLMError(429, "Rate limit exceeded: free-models-per-day")) == "daily"   # OpenRouter
    assert classify_error(per_minute()) == "rate"
    assert classify_error(LLMError(400, "API key not valid")) == "other"


# ── the real back-ends ──────────────────────────────────

def test_gemini_backend_switches_on_real_google_errors(monkeypatch):
    from google import genai
    from google.genai import errors

    def fail(cls, code, status, message):
        return lambda: cls(code, {"error": {"code": code, "message": message, "status": status}})

    outcomes = {P: fail(errors.ServerError, 503, "UNAVAILABLE", "The model is overloaded. Please try again later."),
                F1: fail(errors.ClientError, 404, "NOT_FOUND", f"models/{F1} is not found for API version v1beta"),
                F2: fail(errors.ClientError, 429, "RESOURCE_EXHAUSTED",
                         "Quota exceeded for quota metric 'GenerateRequestsPerDayPerProjectPerModel-FreeTier'")}
    calls = []

    def generate_content(model, contents, config):
        calls.append(model)
        if model in outcomes:
            raise outcomes[model]()
        return SimpleNamespace(parsed=None, text=json.dumps(answers(contents)))

    monkeypatch.setattr(genai, "Client", lambda **kw: SimpleNamespace(
        models=SimpleNamespace(generate_content=generate_content)))
    llm = GeminiLLM("key", P)
    sleeps, got = [], {}
    sc = Scorer(llm, scoring_cfg(), PROFILE, sleep=sleeps.append)
    sc.score([{"uid": "u0", "title": "SDE Intern", "company": "C"}], on_result=got.__setitem__)
    assert calls == [P, P, F1, F2, F3] and got["u0"]["model"] == F3
    assert [s["reason"] for s in sc.switches] == ["overloaded (503)", "not found (404)", "daily quota used up (429)"]


def test_openai_compat_backend_falls_back_too():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body["model"])
        if body["model"] == "llama-big":
            return httpx.Response(404, json={"error": {"message": "The model `llama-big` does not exist",
                                                       "code": "model_not_found"}})
        content = json.dumps({"results": answers(body["messages"][1]["content"])})
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    llm = OpenAICompatLLM("k", "llama-big", "https://llm.example/v1")
    llm.http = httpx.Client(transport=httpx.MockTransport(handler), base_url="https://llm.example/v1")
    cfg = scoring_cfg(["llama-big", "llama-small"], provider="openai_compat")
    got = {}
    Scorer(llm, cfg, PROFILE, sleep=lambda s: None).score(
        [{"uid": "u0", "title": "SDE Intern", "company": "C"}], on_result=got.__setitem__)
    assert seen == ["llama-big", "llama-small"] and got["u0"]["model"] == "llama-small"


def test_gemini_backend_still_defaults_to_its_own_model(monkeypatch):
    from google import genai
    calls = []
    monkeypatch.setattr(genai, "Client", lambda **kw: SimpleNamespace(models=SimpleNamespace(
        generate_content=lambda model, contents, config: calls.append(model) or SimpleNamespace(parsed=None, text="[]"))))
    GeminiLLM("key", P)("system", "prompt")
    assert calls == [P]


@pytest.mark.parametrize("bad", [None, [], ""])
def test_empty_fallback_list_is_the_same_as_none(bad):
    assert model_chain({"model": P, "fallback_models": bad}) == [P]
