"""fetch → normalise → de-duplicate → filter → store → LLM score."""
from __future__ import annotations

import logging
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Callable

from .config import Settings
from .db import DB, now_iso
from .filters import DEFAULT_SKILLS, apply_filters, keyword_score
from .models import Job
from .runlock import RunLock
from .scorer import Scorer, make_llm
from .sources import build_sources, make_client

log = logging.getLogger("talash")


class RunState:
    """Shared progress, read by the dashboard while a run is going."""

    def __init__(self):
        self.lock = threading.Lock()
        self.running = False
        self.stage = "idle"
        self.detail = ""
        self.started_at: str | None = None
        self.last_summary: dict | None = None

    def set(self, stage: str, detail: str = ""):
        self.stage, self.detail = stage, detail
        log.info("%s %s", stage, detail)

    def as_dict(self) -> dict:
        return {"running": self.running, "stage": self.stage, "detail": self.detail,
                "started_at": self.started_at, "last_summary": self.last_summary}


STATE = RunState()


def _skills_from_profile(profile: str) -> list[str]:
    """Pull the list under '## Skills' in profile.md (up to the next heading or blank line);
    fall back to a sensible default."""
    lines = profile.splitlines()
    for i, line in enumerate(lines):
        if line.strip().lower().startswith("## skills"):
            body: list[str] = []
            for nxt in lines[i + 1:]:
                s = nxt.strip()
                if s.startswith("#"):
                    break
                if not s:
                    if body:
                        break
                    continue
                body.append(s.lstrip("-*• "))
            items = re.split(r"[,;\n]", "\n".join(body))
            skills = [s.strip(" .").lower() for s in items if 1 < len(s.strip(" .")) < 30]
            if skills:
                return list(dict.fromkeys(skills + DEFAULT_SKILLS))
    return DEFAULT_SKILLS


_FILL_FROM_DUPLICATE = ("stipend_or_salary", "duration_hint", "start_hint", "posted_at", "employment_type", "remote")


def _union_locations(*locations: str) -> str:
    out, seen = [], set()
    for loc in locations:
        for part in (loc or "").split(";"):
            p = part.strip()
            if p and p.lower() not in seen:
                seen.add(p.lower())
                out.append(p)
    return "; ".join(out)


def merge_duplicates(jobs: list[Job]) -> list[Job]:
    """Same company + title from several boards → one job, keeping the richest description.
    Every listing's (source, url) is kept in extra["also_on"], and the locations are combined,
    so a Bengaluru posting isn't lost behind a same-titled one in Dublin."""
    by_uid: dict[str, Job] = {}
    for j in jobs:
        j.extra.setdefault("also_on", [])
        cur = by_uid.get(j.uid)
        if cur is None:
            by_uid[j.uid] = j
            continue
        win, lose = (j, cur) if len(j.description or "") > len(cur.description or "") else (cur, j)
        win.extra["also_on"] = win.extra["also_on"] + lose.extra.get("also_on", []) + [[lose.source, lose.url]]
        win.location = _union_locations(win.location, lose.location)
        for f in _FILL_FROM_DUPLICATE:
            if getattr(win, f) in (None, "") and getattr(lose, f) not in (None, ""):
                setattr(win, f, getattr(lose, f))
        if not win.extra.get("experience_range") and lose.extra.get("experience_range"):
            win.extra["experience_range"] = lose.extra["experience_range"]
        by_uid[j.uid] = win
    return list(by_uid.values())


def fetch_all(settings: Settings, only: list[str] | None = None) -> tuple[list[Job], dict, dict]:
    """Returns (jobs, jobs per source, problems per source)."""
    client = make_client()
    sources = build_sources(settings.cfg.get("sources") or {}, client, settings.env, only)
    counts: dict[str, int] = {}
    errors: dict[str, str] = {}
    jobs: list[Job] = []
    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            for src, found in zip(sources, pool.map(lambda s: s.safe_fetch(), sources)):
                counts[src.name] = len(found)
                if src.errors:
                    errors[src.name] = "; ".join(src.errors)[:600]
                elif src.enabled() and not found and not src.missing_keys():
                    errors[src.name] = "0 jobs found"
                jobs.extend(found)
    finally:
        client.close()
    return jobs, counts, errors


_MODEL_KEYS = ("models_used", "model_switches", "scoring_stopped")


def _record(db: DB, summary: dict, ok: bool, by_source: dict, errors: dict) -> None:
    db.record_run(started_at=summary["started_at"], finished_at=now_iso(), ok=int(ok),
                  fetched=summary.get("fetched"), unique_jobs=summary.get("unique_jobs"),
                  new_jobs=summary.get("new_jobs"), passed=summary.get("passed"),
                  scored=summary.get("scored"), by_source=by_source, errors=errors,
                  models={k: summary[k] for k in _MODEL_KEYS if k in summary})


def run_once(settings: Settings, db: DB, *, score: bool = True, only_sources: list[str] | None = None,
             llm: Callable | None = None, fetcher: Callable | None = None) -> dict:
    """One full agent run. Safe to call from the CLI or the dashboard: one at a time per
    process (STATE.lock) and per database across processes (the lock file next to it)."""
    if not STATE.lock.acquire(blocking=False):
        return {"ok": False, "error": "a run is already in progress"}
    file_lock = RunLock.for_db(db.path)
    if not file_lock.acquire():
        STATE.lock.release()
        msg = f"another Talash process is already running ({file_lock.describe_holder()})"
        log.warning(msg)
        return {"ok": False, "error": msg}
    started = now_iso()
    STATE.running, STATE.started_at = True, started
    summary: dict = {"started_at": started}
    counts: dict = {}
    errors: dict = {}
    try:
        cfg = settings.cfg
        if score and llm is None:
            # Fail on a missing API key now, not after minutes of scraping.
            llm = make_llm(settings.scoring, settings.env)

        STATE.set("fetching", "querying job sources…")
        jobs, counts, errors = (fetcher or (lambda: fetch_all(settings, only_sources)))()
        summary.update(fetched=len(jobs), by_source=counts, errors=errors)

        STATE.set("filtering", f"{len(jobs)} listings")
        unique = merge_duplicates(jobs)
        skills = _skills_from_profile(settings.profile_text)
        now = datetime.now(timezone.utc)
        reasons: Counter = Counter()
        new = passed = 0
        for j in unique:
            j.filtered_reason = apply_filters(j, cfg, now)
            if j.filtered_reason:
                reasons[j.filtered_reason.split("'")[0].strip()] += 1
            else:
                passed += 1
                j.keyword_score = keyword_score(j, skills, cfg.get("roles") or [])
            new += db.upsert(j)
            for other_source, other_url in j.extra.get("also_on", []):   # every board it was seen on
                db.upsert(Job(**{**j.__dict__, "source": other_source, "url": other_url or j.url, "extra": {}}),
                          uid=j.uid)
        summary.update(unique_jobs=len(unique), new_jobs=new, passed=passed,
                       filtered_reasons=dict(reasons.most_common(8)))

        summary["scored"] = 0
        if score:
            limit = int((cfg.get("scoring") or {}).get("max_jobs_per_run", 90))
            rows = [dict(r) for r in db.unscored(limit)]
            # A new Scorer per run: every run starts on the primary model again.
            scorer = Scorer(llm, cfg, settings.profile_text)
            summary.update(scorer.report())
            if rows:
                STATE.set("scoring", f"0 / {len(rows)} jobs")

                def on_result(uid: str, result: dict) -> None:
                    db.save_score(uid, result)
                    summary["scored"] += 1

                try:
                    scorer.score(rows, on_result=on_result, on_miss=db.note_score_miss,
                                 progress=lambda d, t: STATE.set("scoring", f"{d} / {t} jobs"))
                finally:
                    summary.update(scorer.report())   # kept even if scoring crashed part-way
        _record(db, summary, True, counts, errors)
        summary["ok"] = True
        STATE.set("done", f"{new} new, {passed} passed filters, {summary['scored']} scored")
        return summary
    except SystemExit as e:  # config problems (e.g. missing API key) → show, don't crash the server
        summary.update(ok=False, error=str(e))
        _record(db, summary, False, counts, {**errors, "run": str(e)})
        STATE.set("error", str(e))
        return summary
    except Exception as e:  # noqa: BLE001
        log.exception("run failed")
        summary.update(ok=False, error=f"{type(e).__name__}: {e}")
        _record(db, summary, False, counts, {**errors, "run": summary["error"]})
        STATE.set("error", summary["error"])
        return summary
    finally:
        STATE.last_summary = summary
        STATE.running = False
        file_lock.release()
        STATE.lock.release()
