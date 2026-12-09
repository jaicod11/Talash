"""LinkedIn, Indeed, Naukri and Glassdoor via the open-source JobSpy scraper.

https://github.com/speedyapply/JobSpy — no API keys, but it *is* scraping:
sites rate-limit (LinkedIn usually after ~10 pages from one IP) and layouts
change. Keep results_per_query modest and run a few times a day at most.
"""
from __future__ import annotations

import math
from datetime import datetime, time, timezone
from typing import Iterable

from ..models import Job
from .base import Source, log, parse_dt


def _clean(v):
    """pandas gives NaN for missing values; turn those into None."""
    if v is None:
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    return v


def _location(loc) -> str:
    loc = _clean(loc)
    if not loc:
        return ""
    if isinstance(loc, dict):
        parts = [loc.get("city"), loc.get("state"), loc.get("country")]
        return ", ".join(str(p) for p in parts if p and str(p).lower() != "none")
    return str(loc)


def _salary(row: dict) -> str:
    lo, hi = _clean(row.get("min_amount")), _clean(row.get("max_amount"))
    if not lo and not hi:
        return ""
    cur = _clean(row.get("currency")) or ""
    interval = _clean(row.get("interval")) or ""
    if isinstance(interval, dict):  # enum dumped as value
        interval = interval.get("value", "")
    rng = f"{int(lo):,}–{int(hi):,}" if lo and hi else f"{int(lo or hi):,}"
    return f"{cur} {rng} /{interval}".strip()


class JobSpySource(Source):
    name = "jobspy"

    def fetch(self) -> Iterable[Job]:
        try:
            from jobspy import scrape_jobs
        except ImportError:  # pragma: no cover
            log.warning("     jobspy not installed: pip install python-jobspy")
            return

        sites = self.cfg.get("sites") or ["linkedin", "indeed", "naukri", "glassdoor"]
        hours_old = int(self.cfg.get("hours_old") or 72)
        for query in self.cfg.get("queries") or []:
            for location in self.cfg.get("locations") or ["India"]:
                try:
                    df = scrape_jobs(
                        site_name=sites,
                        search_term=query,
                        location=location,
                        results_wanted=int(self.cfg.get("results_per_query", 20)),
                        hours_old=hours_old,
                        country_indeed=self.cfg.get("country_indeed", "india"),
                        fetch_description=bool(self.cfg.get("fetch_description", True)),
                        description_format="markdown",
                        verbose=0,
                    )
                except Exception as e:  # noqa: BLE001
                    self.note_error(f"{query!r} @ {location}", e)
                    continue
                for site, err in ((getattr(df, "attrs", {}) or {}).get("errors") or {}).items():
                    self.note_error(f"{site} {query!r}", err)
                for row in df.to_dict("records"):
                    yield self._to_job(row)

    @staticmethod
    def _to_job(row: dict) -> Job:
        posted = _clean(row.get("date_posted"))
        if posted is not None and not isinstance(posted, datetime):
            try:  # a datetime.date
                posted = datetime.combine(posted, time(), tzinfo=timezone.utc)
            except TypeError:
                posted = parse_dt(str(posted))
        jt = _clean(row.get("job_type")) or []
        if not isinstance(jt, (list, tuple)):
            jt = [jt]
        jt = ", ".join(str(getattr(t, "value", t)) for t in jt if t)
        site = _clean(row.get("site")) or "jobspy"
        return Job(
            source=f"jobspy:{site}",
            title=str(_clean(row.get("title")) or ""),
            company=str(_clean(row.get("company")) or ""),
            url=str(_clean(row.get("job_url_direct")) or _clean(row.get("job_url")) or ""),
            location=_location(row.get("location")),
            description=str(_clean(row.get("description")) or "")[:6000],
            posted_at=posted,
            employment_type=jt,
            remote=_clean(row.get("is_remote")),
            stipend_or_salary=_salary(row),
            extra={"experience_range": _clean(row.get("experience_range")) or "",
                   "skills": _clean(row.get("skills")) or []},
        )
