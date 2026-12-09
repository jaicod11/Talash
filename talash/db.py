"""SQLite store. One row per de-duplicated job; your status/notes survive re-runs."""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .models import Job

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    uid TEXT PRIMARY KEY,
    title TEXT, company TEXT, url TEXT, location TEXT, description TEXT,
    source TEXT, sources TEXT DEFAULT '[]', urls TEXT DEFAULT '[]', links TEXT DEFAULT '[]',
    posted_at TEXT, employment_type TEXT, remote INTEGER,
    stipend_or_salary TEXT, duration_hint TEXT, start_hint TEXT,
    kind TEXT, keyword_score INTEGER DEFAULT 0, filtered_reason TEXT DEFAULT '',
    desc_hash TEXT,
    llm TEXT DEFAULT '{}', score INTEGER, verdict TEXT, scored_at TEXT, score_attempts INTEGER DEFAULT 0,
    status TEXT DEFAULT 'new', notes TEXT DEFAULT '',
    first_seen TEXT, last_seen TEXT, status_changed_at TEXT
);
CREATE INDEX IF NOT EXISTS ix_jobs_score ON jobs(score);
CREATE INDEX IF NOT EXISTS ix_jobs_status ON jobs(status);
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT, finished_at TEXT, ok INTEGER,
    fetched INTEGER, unique_jobs INTEGER, new_jobs INTEGER, passed INTEGER,
    scored INTEGER, by_source TEXT, errors TEXT, models TEXT DEFAULT '{}'
);
"""
# Columns added after the first release, for databases created before them.
MIGRATIONS = {
    "jobs": {"links": "TEXT DEFAULT '[]'", "score_attempts": "INTEGER DEFAULT 0"},
    "runs": {"models": "TEXT DEFAULT '{}'"},
}

STATUSES = ("new", "saved", "applied", "interview", "offer", "rejected", "skipped")
MAX_SCORE_ATTEMPTS = 3    # after this many answers that left a job out, stop sending it to the LLM
UNSCORABLE = f"scored_at IS NULL AND COALESCE(score_attempts, 0) >= {MAX_SCORE_ATTEMPTS}"
SHOW_AS_FILTERED = f"(filtered_reason != '' OR ({UNSCORABLE}))"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _as_utc(value) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            return None
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


class DB:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        with self.lock:
            self.conn.executescript(SCHEMA)
            for table, cols in MIGRATIONS.items():
                have = {r["name"] for r in self.conn.execute(f"PRAGMA table_info({table})")}
                for col, decl in cols.items():
                    if col not in have:
                        self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")
            self.conn.commit()
            self.conn.execute("PRAGMA journal_mode=WAL")

    # ── writes ───────────────────────────────────────────────
    def upsert(self, job: Job, uid: str | None = None) -> bool:
        """Insert or refresh a job. Returns True if it is new.
        `uid` overrides job.uid (used to record the other boards a merged job was seen on)."""
        uid = uid or job.uid
        ts = now_iso()
        link = {"source": job.source, "url": job.url}
        posted = job.posted_at.isoformat() if job.posted_at else None
        with self.lock:
            row = self.conn.execute(
                "SELECT source, url, sources, links, description, status, posted_at FROM jobs WHERE uid=?",
                (uid,)).fetchone()
            if row is None:
                self.conn.execute(
                    """INSERT INTO jobs (uid,title,company,url,location,description,source,sources,urls,links,
                       posted_at,employment_type,remote,stipend_or_salary,duration_hint,start_hint,kind,
                       keyword_score,filtered_reason,desc_hash,status,first_seen,last_seen)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?, 'new', ?, ?)""",
                    (uid, job.title, job.company, job.url, job.location, job.description,
                     job.source, json.dumps([job.source]), json.dumps([job.url] if job.url else []),
                     json.dumps([link] if job.url else []), posted,
                     job.employment_type, None if job.remote is None else int(bool(job.remote)),
                     job.stipend_or_salary, job.duration_hint, job.start_hint, job.kind,
                     job.keyword_score, job.filtered_reason, job.desc_hash, ts, ts))
                self.conn.commit()
                return True

            sources = json.loads(row["sources"] or "[]")
            links = json.loads(row["links"] or "[]") or (
                [{"source": row["source"], "url": row["url"]}] if row["url"] else [])
            if job.source and job.source not in sources:
                sources.append(job.source)
            # A clearly later posting date means the job was re-posted: its link goes first.
            stored = _as_utc(row["posted_at"])
            new_date = _as_utc(job.posted_at)
            reposted = bool(stored and new_date and new_date > stored + timedelta(days=1))
            if job.url:
                same = next((x for x in links if x.get("url") == job.url), None)
                if same is None and reposted:
                    links.insert(0, link)
                elif same is None:
                    links.append(link)
                elif reposted:
                    links.remove(same)
                    links.insert(0, same)
            longer = len(job.description or "") > len(row["description"] or "")
            # A much richer description arrived for a job scored on a stub: rescore it, but only
            # while it's still "to review" (unscored() never re-scores jobs you've acted on).
            rescore = (longer and row["status"] == "new"
                       and len(job.description) > 1.5 * len(row["description"] or "") + 200)

            sets = ["sources=?", "urls=?", "links=?", "last_seen=?", "keyword_score=MAX(keyword_score, ?)",
                    "filtered_reason=?", "kind=?"]
            args = [json.dumps(sources), json.dumps([x["url"] for x in links]), json.dumps(links), ts,
                    job.keyword_score, job.filtered_reason, job.kind]
            if links:
                sets += ["source=?", "url=?"]
                args += [links[0]["source"], links[0]["url"]]
            if reposted or (stored is None and posted):
                sets.append("posted_at=?")
                args.append(posted)
            if longer:
                sets += ["description=?", "desc_hash=?", "location=COALESCE(NULLIF(location,''), ?)"]
                args += [job.description, job.desc_hash, job.location]
            if rescore:
                sets += ["llm='{}'", "score=NULL", "verdict=NULL", "scored_at=NULL", "score_attempts=0"]
            self.conn.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE uid=?", (*args, uid))
            self.conn.commit()
            return False

    def save_score(self, uid: str, result: dict) -> None:
        with self.lock:
            self.conn.execute(
                "UPDATE jobs SET llm=?, score=?, verdict=?, scored_at=? WHERE uid=?",
                (json.dumps(result), int(result.get("score", 0)), result.get("verdict", ""), now_iso(), uid))
            self.conn.commit()

    def note_score_miss(self, uids: list[str]) -> None:
        """The LLM answered but left these jobs out (or its answer was unusable)."""
        if not uids:
            return
        with self.lock:
            self.conn.executemany("UPDATE jobs SET score_attempts = COALESCE(score_attempts, 0) + 1 WHERE uid=?",
                                  [(u,) for u in uids])
            self.conn.commit()

    def update_job(self, uid: str, status: str | None = None, notes: str | None = None) -> dict | None:
        with self.lock:
            if status is not None:
                if status not in STATUSES:
                    raise ValueError(f"status must be one of {STATUSES}")
                self.conn.execute("UPDATE jobs SET status=?, status_changed_at=? WHERE uid=?",
                                  (status, now_iso(), uid))
            if notes is not None:
                self.conn.execute("UPDATE jobs SET notes=? WHERE uid=?", (notes, uid))
            self.conn.commit()
        return self.get(uid)

    def record_run(self, **kw) -> None:
        kw = {k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in kw.items()}
        cols = ",".join(kw)
        with self.lock:
            self.conn.execute(f"INSERT INTO runs ({cols}) VALUES ({','.join('?' * len(kw))})", tuple(kw.values()))
            self.conn.commit()

    # ── reads ────────────────────────────────────────────────
    def unscored(self, limit: int) -> list[sqlite3.Row]:
        with self.lock:
            return self.conn.execute(
                """SELECT * FROM jobs WHERE filtered_reason='' AND scored_at IS NULL AND status='new'
                   AND COALESCE(score_attempts, 0) < ?
                   ORDER BY keyword_score DESC, COALESCE(posted_at, first_seen) DESC LIMIT ?""",
                (MAX_SCORE_ATTEMPTS, limit)).fetchall()

    def get(self, uid: str) -> dict | None:
        with self.lock:
            row = self.conn.execute("SELECT * FROM jobs WHERE uid=?", (uid,)).fetchone()
        return row_to_dict(row) if row else None

    def last_run_finished(self) -> str | None:
        with self.lock:
            row = self.conn.execute("SELECT finished_at FROM runs ORDER BY id DESC LIMIT 1").fetchone()
        return row[0] if row else None

    def query(self, *, min_score: int | None = None, kind: str | None = None, status: str | None = None,
              source: str | None = None, q: str | None = None, include_filtered: bool = False,
              include_unscored: bool = False, only_filtered: bool = False, sort: str = "score",
              limit: int = 200, offset: int = 0) -> tuple[list[dict], int]:
        where, args = [], []
        if only_filtered:          # the "Filtered out" tab: dropped by a filter, or the LLM gave up on it
            where.append(SHOW_AS_FILTERED)
        else:
            if not include_filtered:   # jobs you've acted on stay visible even if they later age out
                where.append("(filtered_reason='' OR status!='new')")
            if not include_unscored:
                where.append("scored_at IS NOT NULL")
        if min_score is not None:
            where.append("COALESCE(score, 0) >= ?")
            args.append(min_score)
        if kind in ("internship", "full_time"):
            where.append("kind=?")
            args.append(kind)
        if status == "active":
            where.append("status IN ('saved','applied','interview','offer')")
        elif status and status != "all":
            where.append("status=?")
            args.append(status)
        if source:
            where.append("sources LIKE ?")
            args.append(f'%"{source}%')
        if q:
            where.append("(title LIKE ? OR company LIKE ? OR location LIKE ? OR description LIKE ?)")
            args += [f"%{q}%"] * 4
        order = {
            "score": "COALESCE(score,-1) DESC, COALESCE(posted_at, first_seen) DESC",
            "recent": "COALESCE(posted_at, first_seen) DESC",
            "updated": "COALESCE(status_changed_at, last_seen) DESC",
        }.get(sort, "COALESCE(score,-1) DESC")
        clause = ("WHERE " + " AND ".join(where)) if where else ""
        limit, offset = max(1, min(int(limit), 500)), max(0, int(offset))
        with self.lock:
            total = self.conn.execute(f"SELECT COUNT(*) FROM jobs {clause}", args).fetchone()[0]
            rows = self.conn.execute(
                f"SELECT * FROM jobs {clause} ORDER BY {order} LIMIT ? OFFSET ?", [*args, limit, offset]
            ).fetchall()
        return [row_to_dict(r, brief=True) for r in rows], total

    def stats(self, min_score: int) -> dict:
        with self.lock:
            c = self.conn
            by_status = dict(c.execute(
                "SELECT status, COUNT(*) FROM jobs WHERE (filtered_reason='' OR status!='new') GROUP BY status").fetchall())
            matches = c.execute(
                "SELECT COUNT(*) FROM jobs WHERE filtered_reason='' AND status='new' AND score>=?",
                (min_score,)).fetchone()[0]
            by_kind = dict(c.execute(
                "SELECT kind, COUNT(*) FROM jobs WHERE filtered_reason='' AND status='new' AND score>=? GROUP BY kind",
                (min_score,)).fetchall())
            totals = c.execute(
                f"""SELECT COUNT(*), SUM({SHOW_AS_FILTERED}), SUM(scored_at IS NOT NULL),
                   SUM(filtered_reason='' AND scored_at IS NULL AND status='new'
                       AND COALESCE(score_attempts, 0) < {MAX_SCORE_ATTEMPTS}) FROM jobs""").fetchone()
            sources: dict[str, int] = {}
            for (s,) in c.execute("SELECT sources FROM jobs WHERE filtered_reason='' AND score IS NOT NULL"):
                for src in json.loads(s or "[]"):
                    key = src.split(":")[0] if not src.startswith("jobspy:") else src
                    sources[key] = sources.get(key, 0) + 1
            last = c.execute("SELECT * FROM runs ORDER BY id DESC LIMIT 1").fetchone()
        return {
            "matches": matches, "by_status": by_status, "by_kind": by_kind,
            "total": totals[0] or 0, "filtered": totals[1] or 0, "scored": totals[2] or 0,
            "awaiting_score": totals[3] or 0, "sources": dict(sorted(sources.items(), key=lambda x: -x[1])),
            "last_run": dict(last) if last else None,
        }


def row_to_dict(row: sqlite3.Row, brief: bool = False) -> dict:
    d = dict(row)
    for k in ("sources", "urls", "links", "llm"):
        d[k] = json.loads(d.get(k) or ("{}" if k == "llm" else "[]"))
    if not d["links"] and d.get("url"):
        d["links"] = [{"source": d.get("source"), "url": d["url"]}]
    if not d.get("filtered_reason") and d.get("scored_at") is None \
            and (d.get("score_attempts") or 0) >= MAX_SCORE_ATTEMPTS:
        d["filtered_reason"] = f"the LLM left it out {MAX_SCORE_ATTEMPTS} times"
    if brief:
        d["description"] = (d.get("description") or "")[:280]
    return d
