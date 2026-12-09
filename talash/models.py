from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

# Text fields a source might hand over as None (e.g. a JSON null) or as a non-string.
_TEXT_FIELDS = ("source", "title", "company", "url", "location", "description", "employment_type",
                "stipend_or_salary", "duration_hint", "start_hint", "kind", "filtered_reason")


def safe_url(u) -> str:
    """Keep only http(s) links. Job data comes from third parties, and a
    'javascript:' link would run inside the dashboard if it were clicked."""
    u = str(u or "").strip()
    return u if re.match(r"https?://", u, re.I) else ""


@dataclass
class Job:
    """One job posting, normalised across all sources."""

    source: str                      # e.g. "greenhouse:hackerrank", "internshala", "jobspy:linkedin"
    title: str
    company: str
    url: str
    location: str = ""
    description: str = ""            # plain text, may be truncated
    posted_at: Optional[datetime] = None
    employment_type: str = ""        # raw hint from the source: "Internship", "FULLTIME", ...
    remote: Optional[bool] = None
    stipend_or_salary: str = ""
    duration_hint: str = ""          # e.g. "6 Months" (Internshala lists it)
    start_hint: str = ""             # e.g. "Starts Immediately"
    extra: dict = field(default_factory=dict)

    # Filled in later by the pipeline
    kind: str = ""                   # "internship" | "full_time"
    keyword_score: int = 0
    filtered_reason: str = ""        # why the cheap filters dropped it ("" = passed)
    llm: dict = field(default_factory=dict)

    def __post_init__(self):
        for name in _TEXT_FIELDS:
            v = getattr(self, name)
            setattr(self, name, "" if v is None else str(v))
        self.url = safe_url(self.url)
        if self.extra is None:
            self.extra = {}
        if self.llm is None:
            self.llm = {}

    @property
    def uid(self) -> str:
        """Stable id for deduplication: the same role listed on two boards matches.
        With no company name there is nothing to match on, so the URL is the identity."""
        company = norm_company(self.company)
        key = f"{company}|{_norm(self.title)}" if company else f"url|{self.url}"
        return hashlib.sha1(key.encode()).hexdigest()[:16]

    @property
    def desc_hash(self) -> str:
        return hashlib.sha1((self.title + self.description).encode()).hexdigest()[:12]

    @property
    def score(self) -> int:
        return int(self.llm.get("score", self.keyword_score))


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


_COMPANY_SUFFIX = re.compile(
    r"\b(private limited|pvt ltd|pvt|ltd|limited|llp|inc|llc|corp|corporation|"
    r"technologies|technology|solutions|software|labs|india|co)\b"
)


def norm_company(s: str) -> str:
    """'Acme Technologies Pvt. Ltd.' and 'Acme' should dedupe to the same key."""
    n = _COMPANY_SUFFIX.sub(" ", _norm(s))
    return re.sub(r"\s+", " ", n).strip() or _norm(s)
