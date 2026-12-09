"""Company career pages hosted on Greenhouse, Lever and Ashby.

All three expose free, public, no-key JSON APIs for their job boards, so
this is the most reliable data you can get: straight from the company.
"""
from __future__ import annotations

from typing import Iterable

from ..models import Job
from .base import Source, html_to_text, parse_dt, short_error


class _ATSSource(Source):
    def companies(self) -> list[str]:
        return [str(c) for c in (self.cfg.get("companies") or []) if c]

    def fetch(self) -> Iterable[Job]:
        for company in self.companies():
            try:
                jobs = list(self.fetch_company(company))
            except Exception as e:  # noqa: BLE001  one bad board shouldn't stop the rest
                self.note_error(company, e)
                continue
            yield from jobs

    def fetch_company(self, company: str) -> Iterable[Job]:  # pragma: no cover
        raise NotImplementedError

    def check(self, company: str) -> tuple[bool, str]:
        """Used by `talash check-boards`."""
        try:
            jobs = list(self.fetch_company(company))
            return True, f"{len(jobs)} open roles"
        except Exception as e:  # noqa: BLE001
            return False, short_error(e)[:80]


class Greenhouse(_ATSSource):
    name = "greenhouse"

    def fetch_company(self, company: str) -> Iterable[Job]:
        url = f"https://boards-api.greenhouse.io/v1/boards/{company}/jobs"
        r = self.client.get(url, params={"content": "true"})
        r.raise_for_status()
        for j in r.json().get("jobs", []):
            loc = (j.get("location") or {}).get("name", "")
            offices = ", ".join(o.get("name", "") for o in j.get("offices") or [])
            yield Job(
                source=f"greenhouse:{company}",
                title=j.get("title", ""),
                company=(j.get("company_name") or company).strip(),
                url=j.get("absolute_url", ""),
                location=loc or offices,
                description=html_to_text(j.get("content", "")),
                posted_at=parse_dt(j.get("first_published") or j.get("updated_at")),
            )


def _pretty(token: str) -> str:
    """'cred' -> 'CRED'-ish display name; good enough until the LLM sees the page."""
    return token.replace("-", " ").replace("_", " ").title()


class Lever(_ATSSource):
    name = "lever"

    def fetch_company(self, company: str) -> Iterable[Job]:
        r = self.client.get(f"https://api.lever.co/v0/postings/{company}", params={"mode": "json"})
        r.raise_for_status()
        for j in r.json():
            cats = j.get("categories") or {}
            locs = cats.get("allLocations") or [cats.get("location", "")]
            desc = j.get("descriptionPlain") or html_to_text(j.get("description", ""))
            lists = " ".join(
                f"{l.get('text', '')}: {html_to_text(l.get('content', ''), 1500)}"
                for l in j.get("lists") or []
            )
            yield Job(
                source=f"lever:{company}",
                title=j.get("text", ""),
                company=_pretty(company),
                url=j.get("hostedUrl", ""),
                location=", ".join(x for x in locs if x),
                description=(desc + " " + lists)[:6000],
                posted_at=parse_dt(j.get("createdAt")),
                employment_type=cats.get("commitment") or "",
                remote=(j.get("workplaceType") == "remote") or None,
            )


class Ashby(_ATSSource):
    name = "ashby"

    def fetch_company(self, company: str) -> Iterable[Job]:
        r = self.client.get(
            f"https://api.ashbyhq.com/posting-api/job-board/{company}",
            params={"includeCompensation": "true"},
        )
        r.raise_for_status()
        for j in r.json().get("jobs", []):
            if j.get("isListed") is False:
                continue
            secondary = [s.get("location", "") for s in j.get("secondaryLocations") or []]
            comp = (j.get("compensation") or {}).get("compensationTierSummary", "")
            yield Job(
                source=f"ashby:{company}",
                title=j.get("title", ""),
                company=_pretty(company),
                url=j.get("jobUrl") or j.get("applyUrl", ""),
                location=", ".join(x for x in [j.get("location", ""), *secondary] if x),
                description=j.get("descriptionPlain") or html_to_text(j.get("descriptionHtml", "")),
                posted_at=parse_dt(j.get("publishedAt")),
                employment_type=j.get("employmentType") or "",
                remote=j.get("isRemote"),
                stipend_or_salary=comp or "",
            )
