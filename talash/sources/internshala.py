"""Internshala listing pages (internships + fresher jobs). No API, so this scrapes HTML.

It finds listings by their detail-link pattern (/internship/detail/... or
/job/detail/...) rather than by CSS class names alone, so small layout changes
don't break it. If Internshala redesigns, this is the source most likely to
need a fix; the run logs "internshala 0 jobs" when that happens.
"""
from __future__ import annotations

import re
from typing import Iterable, Optional
from urllib.parse import urljoin

from bs4 import BeautifulSoup, Tag

from ..models import Job
from .base import Source, html_to_text, with_india

BASE = "https://internshala.com"
DETAIL_RE = re.compile(r"/(internship|job)/detail/")
DURATION_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:month|week)s?\b", re.I)
AGO_RE = re.compile(r"\bago\b", re.I)   # "2 weeks ago" is when it was posted, not how long it lasts
# Cards mark each detail with an icon: calendar = duration, money = stipend/salary, briefcase = experience.
CALENDAR, MONEY, BRIEFCASE = "i.ic-16-calendar", "i.ic-16-money", "i.ic-16-briefcase"


def _text(el: Optional[Tag]) -> str:
    return re.sub(r"\s+", " ", el.get_text(" ", strip=True)).strip() if el else ""


def _first(card: Tag, *selectors: str) -> str:
    for sel in selectors:
        t = _text(card.select_one(sel))
        if t:
            return t
    return ""


def _card_for(link: Tag) -> Tag:
    """Walk up from a detail link to the listing card that contains it."""
    node = link
    for _ in range(8):
        if node.parent is None:
            break
        node = node.parent
        classes = " ".join(node.get("class", []))
        if "individual_internship" in classes or node.get("internshipid") or node.get("data-href"):
            return node
    return link.parent or link


def parse_listing(html: str, page_url: str) -> list[Job]:
    soup = BeautifulSoup(html, "html.parser")
    jobs: list[Job] = []
    seen: set[str] = set()

    cards = soup.select("div.individual_internship")
    links: list[tuple[Tag, Tag]] = []
    if cards:
        for card in cards:
            a = card.find("a", href=DETAIL_RE)
            href = card.get("data-href") or (a.get("href") if a else "")
            if href:
                links.append((card, a or card))
    else:  # fallback: any detail link on the page
        for a in soup.find_all("a", href=DETAIL_RE):
            links.append((_card_for(a), a))

    for card, a in links:
        href = card.get("data-href") or a.get("href") or ""
        url = urljoin(BASE, href.split("?")[0])
        if not DETAIL_RE.search(url) or url in seen:
            continue
        seen.add(url)
        is_job = "/job/detail/" in url

        title = _first(card, ".job-internship-name", "h3 a", "h3", "a.job-title-href") or _text(a)
        company = _first(card, ".company-name", ".company_name", "p.company-name", "h4")
        location = _first(card, ".locations", ".location_link", ".row-1-item.locations")
        stipend = _first(card, ".stipend", ".salary", f".row-1-item:has({MONEY}) .mobile", f".row-1-item:has({MONEY})")
        experience = _first(card, f".row-1-item:has({BRIEFCASE})")
        duration = ""
        start = ""
        items = card.select(f".row-1-item:has({CALENDAR})") + card.select(".row-1-item, .item_body, .other_detail_item")
        for item in items:
            t = _text(item)
            m = DURATION_RE.search(t)
            if m and not duration and not AGO_RE.search(t):
                duration = m.group(0)
            if re.search(r"\bstarts?\b", t, re.I) and not start:
                start = t
        if not start and re.search(r"starts?\s+immediately", _text(card), re.I):
            start = "Starts immediately"

        if not title or not company:
            # Fall back to the slug: <title>-internship-in-<loc>-at-<company><id>
            slug = url.rstrip("/").rsplit("/", 1)[-1]
            m = re.match(r"(?:part-time-|work-from-home-)?(.+?)-(?:internship|job)(?:-in-(.+?))?-at-(.+?)\d+$", slug)
            if m:
                title = title or m.group(1).replace("-", " ").title()
                location = location or (m.group(2) or "").replace("-", " ").title()
                company = company or m.group(3).replace("-", " ").title()
        if "work-from-home" in url and not location:
            location = "Work from home"
        location = with_india(location)   # Internshala is India-only; its locations never say so

        jobs.append(Job(
            source="internshala",
            title=title,
            company=company,
            url=url,
            location=location,
            description=_text(card)[:1500],   # listing snippet; the LLM sees duration/stipend/skills here
            employment_type="Full-time job" if is_job else "Internship",
            remote=("work from home" in location.lower()) or None,
            stipend_or_salary=stipend,
            duration_hint=duration,
            start_hint=start,
            extra={"experience_range": experience} if experience else {},
        ))
    return jobs


class Internshala(Source):
    name = "internshala"

    def fetch(self) -> Iterable[Job]:
        urls = list(self.cfg.get("internship_urls") or []) + list(self.cfg.get("job_urls") or [])
        for page_url in urls:
            try:
                r = self.client.get(page_url)
                if r.status_code != 200:
                    self.note_error(page_url, f"HTTP {r.status_code}")
                    continue
                found = parse_listing(r.text, page_url)
            except Exception as e:  # noqa: BLE001  one bad page shouldn't lose the others
                self.note_error(page_url, e)
                continue
            if not found:
                self.note_error(page_url, "0 listings parsed (layout changed?)")
            yield from found


__all__ = ["Internshala", "parse_listing", "html_to_text"]
