from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from html import unescape
from typing import Iterable, Optional

import httpx
from bs4 import BeautifulSoup

from ..models import Job

log = logging.getLogger("talash")

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36 talash-job-agent"
)


def make_client() -> httpx.Client:
    return httpx.Client(
        timeout=httpx.Timeout(25.0, connect=10.0),
        headers={"User-Agent": USER_AGENT, "Accept-Language": "en-IN,en;q=0.9"},
        follow_redirects=True,
    )


_SECRET_PARAM = re.compile(r"((?:app_key|app_id|api_key|apikey|key|token)=)[^&\s'\"]+", re.I)


def short_error(err) -> str:
    """One line for the run log and the dashboard. Never includes a request URL,
    which can carry API keys (Adzuna puts its key in the query string)."""
    if isinstance(err, httpx.HTTPStatusError):
        msg = f"HTTP {err.response.status_code}"
    elif isinstance(err, BaseException):
        msg = f"{type(err).__name__}: {err}"
    else:
        msg = str(err)
    return _SECRET_PARAM.sub(r"\1***", " ".join(msg.split()))[:200]


class Source:
    """A job source. Subclasses implement fetch() and yield Job objects."""

    name = "base"

    def __init__(self, cfg: dict, client: httpx.Client, env: dict):
        self.cfg = cfg or {}
        self.client = client
        self.env = env
        self.errors: list[str] = []   # problems in this run, shown in the dashboard

    def enabled(self) -> bool:
        return bool(self.cfg.get("enabled", True))

    def missing_keys(self) -> list[str]:
        return []

    def fetch(self) -> Iterable[Job]:  # pragma: no cover
        raise NotImplementedError

    def note_error(self, where: str, err) -> None:
        """Record a problem with one page/query/company and carry on with the rest."""
        msg = f"{where}: {short_error(err)}" if where else short_error(err)
        log.warning("     %s %s", self.name, msg)
        self.errors.append(msg)

    def safe_fetch(self) -> list[Job]:
        """Run fetch(); a failing source logs a warning and never breaks the run.
        Jobs fetched before an error are kept."""
        if not self.enabled():
            return []
        missing = self.missing_keys()
        if missing:
            log.info("skip %-12s missing %s", self.name, ", ".join(missing))
            return []
        jobs: list[Job] = []
        try:
            for job in self.fetch():
                jobs.append(job)
        except Exception as e:  # noqa: BLE001
            log.warning("fail %-12s %s (kept the %d jobs fetched before it)", self.name, short_error(e), len(jobs))
            self.errors.append(short_error(e))
            return jobs
        log.info("ok   %-12s %4d jobs", self.name, len(jobs))
        return jobs


# ── helpers ──────────────────────────────────────────────────

def html_to_text(html: str, limit: int = 6000) -> str:
    if not html:
        return ""
    html = unescape(html)  # Greenhouse double-escapes its content
    text = BeautifulSoup(html, "html.parser").get_text(" ", strip=True)
    text = re.sub(r"\s+", " ", text)
    return text[:limit]


def with_india(location: str) -> str:
    """For India-only sources: append ", India" so the location filter accepts every
    Indian city, not just the ones listed in config.yaml."""
    location = (location or "").strip()
    return location if not location or "india" in location.lower() else f"{location}, India"


def parse_dt(value) -> Optional[datetime]:
    """Parse ISO strings, epoch seconds or epoch milliseconds into aware datetimes."""
    if value in (None, ""):
        return None
    try:
        if isinstance(value, (int, float)):
            v = float(value)
            if v > 1e12:  # milliseconds
                v /= 1000
            return datetime.fromtimestamp(v, tz=timezone.utc)
        s = str(value).strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(s)
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except (ValueError, OverflowError, OSError):
        return None
