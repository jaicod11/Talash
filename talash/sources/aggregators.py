"""Job aggregator APIs (need free API keys) and remote job boards (no key).

Each query/category is fetched on its own, so one failing request is recorded
(see Source.note_error) and the rest still run.
"""
from __future__ import annotations

from typing import Iterable

from ..models import Job
from .base import Source, html_to_text, parse_dt, with_india

# JSearch gives ISO country codes; the location filter matches the word "India".
_COUNTRY_NAMES = {"IN": "India"}


def _money_range(lo, hi, fmt: str) -> str:
    try:
        return fmt.format(int(lo), int(hi)) if lo and hi else ""
    except (TypeError, ValueError):
        return ""


class Adzuna(Source):
    """https://developer.adzuna.com: free key, supports India (country=in)."""

    name = "adzuna"

    def missing_keys(self) -> list[str]:
        return [k for k in ("ADZUNA_APP_ID", "ADZUNA_APP_KEY") if not self.env.get(k)]

    def fetch(self) -> Iterable[Job]:
        country = str(self.cfg.get("country", "in")).lower()
        for q in self.cfg.get("queries") or []:
            try:
                r = self.client.get(
                    f"https://api.adzuna.com/v1/api/jobs/{country}/search/1",
                    params={
                        "app_id": self.env["ADZUNA_APP_ID"],
                        "app_key": self.env["ADZUNA_APP_KEY"],
                        "what": q,
                        "results_per_page": self.cfg.get("results_per_query", 50),
                        "max_days_old": self.cfg.get("max_days_old", 14),
                        "sort_by": "date",
                        "content-type": "application/json",
                    },
                )
                if r.status_code != 200:
                    self.note_error(repr(q), f"HTTP {r.status_code}")
                    continue
                batch = [self._job(j, country) for j in r.json().get("results", [])]
            except Exception as e:  # noqa: BLE001
                self.note_error(repr(q), e)
                continue
            yield from batch

    @staticmethod
    def _job(j: dict, country: str) -> Job:
        location = (j.get("location") or {}).get("display_name", "")
        return Job(
            source="adzuna",
            title=html_to_text(j.get("title", "")),
            company=(j.get("company") or {}).get("display_name", ""),
            url=j.get("redirect_url", ""),
            location=with_india(location) if country == "in" else location,
            description=html_to_text(j.get("description", "")),
            posted_at=parse_dt(j.get("created")),
            employment_type=j.get("contract_time") or "",
            stipend_or_salary=_money_range(j.get("salary_min"), j.get("salary_max"),
                                           "₹{:,}–₹{:,}/yr" if country == "in" else "{:,}–{:,}/yr"),
        )


class JSearch(Source):
    """JSearch on RapidAPI: Google for Jobs results, so it covers listings from
    LinkedIn, Naukri, Indeed, Glassdoor and company sites. Free tier ≈ 200 req/month."""

    name = "jsearch"
    HOST = "jsearch.p.rapidapi.com"

    def missing_keys(self) -> list[str]:
        return [] if self.env.get("RAPIDAPI_KEY") else ["RAPIDAPI_KEY"]

    def fetch(self) -> Iterable[Job]:
        headers = {"X-RapidAPI-Key": self.env["RAPIDAPI_KEY"], "X-RapidAPI-Host": self.HOST}
        for q in self.cfg.get("queries") or []:
            try:
                r = self.client.get(
                    f"https://{self.HOST}/search",
                    headers=headers,
                    params={
                        "query": q,
                        "page": 1,
                        "num_pages": self.cfg.get("pages_per_query", 1),
                        "country": self.cfg.get("country", "in"),
                        "date_posted": self.cfg.get("date_posted", "week"),
                    },
                )
                if r.status_code != 200:
                    self.note_error(repr(q), f"HTTP {r.status_code}")
                    continue
                batch = [self._job(j) for j in r.json().get("data", []) or []]
            except Exception as e:  # noqa: BLE001
                self.note_error(repr(q), e)
                continue
            yield from batch

    @staticmethod
    def _job(j: dict) -> Job:
        country = j.get("job_country") or ""
        country = _COUNTRY_NAMES.get(country.upper(), country) if len(country) == 2 else country
        loc = ", ".join(x for x in (j.get("job_city"), j.get("job_state"), country) if x)
        return Job(
            source=f"jsearch:{j.get('job_publisher') or ''}".rstrip(":"),
            title=j.get("job_title", ""),
            company=j.get("employer_name", ""),
            url=j.get("job_apply_link") or j.get("job_google_link", ""),
            location=loc or ("Remote" if j.get("job_is_remote") else ""),
            description=(j.get("job_description") or "")[:6000],
            posted_at=parse_dt(j.get("job_posted_at_datetime_utc") or j.get("job_posted_at_timestamp")),
            employment_type=j.get("job_employment_type") or "",
            remote=j.get("job_is_remote"),
        )


class Remotive(Source):
    """https://remotive.com/api/remote-jobs, no key needed."""

    name = "remotive"

    def fetch(self) -> Iterable[Job]:
        seen: set = set()
        for cat in self.cfg.get("categories") or ["software-dev"]:
            try:
                r = self.client.get("https://remotive.com/api/remote-jobs", params={"category": cat, "limit": 150})
                r.raise_for_status()
                listings = r.json().get("jobs", [])
            except Exception as e:  # noqa: BLE001
                self.note_error(cat, e)
                continue
            for j in listings:
                if j.get("id") in seen:
                    continue
                seen.add(j.get("id"))
                yield Job(
                    source="remotive",
                    title=j.get("title", ""),
                    company=j.get("company_name", ""),
                    url=j.get("url", ""),
                    location="Remote — " + (j.get("candidate_required_location") or "Anywhere"),
                    description=html_to_text(j.get("description", "")),
                    posted_at=parse_dt(j.get("publication_date")),
                    employment_type=j.get("job_type") or "",
                    remote=True,
                    stipend_or_salary=j.get("salary") or "",
                )


class RemoteOK(Source):
    """https://remoteok.com/api. The first array element is a legal notice."""

    name = "remoteok"

    def fetch(self) -> Iterable[Job]:
        r = self.client.get("https://remoteok.com/api")
        r.raise_for_status()
        wanted = {str(t).lower() for t in self.cfg.get("tags") or []}
        for j in r.json():
            if not isinstance(j, dict) or "position" not in j:
                continue
            tags = {str(t).lower() for t in j.get("tags") or []}
            if wanted and not (tags & wanted):
                continue
            yield Job(
                source="remoteok",
                title=j.get("position", ""),
                company=j.get("company", ""),
                url=j.get("apply_url") or j.get("url", ""),
                location="Remote — " + (j.get("location") or "Anywhere"),
                description=html_to_text(j.get("description", "")),
                posted_at=parse_dt(j.get("date") or j.get("epoch")),
                remote=True,
                stipend_or_salary=_money_range(j.get("salary_min"), j.get("salary_max"), "${:,}–${:,}/yr"),
            )
