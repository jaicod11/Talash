"""Dashboard: a small FastAPI app over the SQLite store, plus an optional timer
that runs the agent every N hours while the dashboard is open."""
from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel

from ..config import Settings
from ..db import DB, STATUSES
from ..pipeline import STATE, run_once

log = logging.getLogger("talash")
STATIC = Path(__file__).parent / "static"


class JobUpdate(BaseModel):
    status: Optional[str] = None
    notes: Optional[str] = None


def _require_same_origin_json(request: Request) -> None:
    """A cross-site HTML form can POST here without any CORS check, but it can't send
    application/json, and a browser always sends Origin on a cross-site POST."""
    if "application/json" not in request.headers.get("content-type", "").lower():
        raise HTTPException(415, "send this request with Content-Type: application/json")
    origin = request.headers.get("origin")
    if origin and urlparse(origin).netloc != request.headers.get("host", ""):
        raise HTTPException(403, "cross-origin request refused")


def create_app(settings: Settings, db: DB | None = None) -> FastAPI:
    db = db or DB(settings.db_path)
    app = FastAPI(title="Talash", docs_url="/api/docs")
    min_score_default = int(settings.scoring.get("min_score", 60))

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/config")
    def config():
        return {"min_score": min_score_default, "statuses": STATUSES,
                "run_every_hours": (settings.cfg.get("schedule") or {}).get("run_every_hours", 0),
                "model": settings.scoring.get("model"), "provider": settings.scoring.get("provider"),
                "fallback_models": settings.scoring.get("fallback_models") or []}

    @app.get("/api/jobs")
    def jobs(min_score: int = 0, kind: str = "", status: str = "new", source: str = "", q: str = "",
             include_filtered: bool = False, include_unscored: bool = False, only_filtered: bool = False,
             sort: str = "score", limit: int = 100, offset: int = 0):
        rows, total = db.query(min_score=min_score or None, kind=kind or None, status=status or None,
                               source=source or None, q=q.strip() or None, include_filtered=include_filtered,
                               include_unscored=include_unscored, only_filtered=only_filtered, sort=sort,
                               limit=max(1, min(limit, 500)), offset=max(0, offset))
        return {"total": total, "jobs": rows}

    @app.get("/api/jobs/{uid}")
    def job(uid: str):
        j = db.get(uid)
        if not j:
            raise HTTPException(404, "job not found")
        return j

    @app.patch("/api/jobs/{uid}")
    def update(uid: str, body: JobUpdate):
        if not db.get(uid):
            raise HTTPException(404, "job not found")
        try:
            return db.update_job(uid, status=body.status, notes=body.notes)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    @app.get("/api/stats")
    def stats(min_score: int | None = None):
        return db.stats(min_score if min_score is not None else min_score_default)

    @app.get("/api/run")
    def run_status():
        return STATE.as_dict()

    @app.post("/api/run")
    def start_run(request: Request, score: bool = True):
        _require_same_origin_json(request)
        if STATE.running:
            return {"started": False, **STATE.as_dict()}
        threading.Thread(target=run_once, args=(settings, db), kwargs={"score": score}, daemon=True).start()
        time.sleep(0.05)
        return {"started": True, **STATE.as_dict()}

    return app


CHECK_EVERY_S = 300.0   # the scheduler re-reads the last run time at least this often


def seconds_until_due(db: DB, hours: float, now: datetime | None = None) -> float:
    """Seconds until the next scheduled run is due (<= 0: due now). Counts from the last
    run of any kind, so pressing Run now pushes the next scheduled run back."""
    last = db.last_run_finished()
    if not last:
        return 0.0
    finished = datetime.fromisoformat(last)
    if finished.tzinfo is None:
        finished = finished.replace(tzinfo=timezone.utc)
    elapsed = ((now or datetime.now(timezone.utc)) - finished).total_seconds()
    return hours * 3600 - elapsed


def _scheduler(settings: Settings, db: DB, hours: float, sleep: Callable[[float], None] = time.sleep):
    log.info("scheduler: running the agent every %.1f h", hours)
    sleep(60.0)  # never run before the dashboard is up
    while True:
        try:
            wait = seconds_until_due(db, hours)
            if wait <= 0:
                if not STATE.running:
                    run_once(settings, db)
                wait = 60.0   # re-check soon: a run that couldn't start (lock held) is retried
            sleep(min(wait, CHECK_EVERY_S))
        except Exception:  # noqa: BLE001  the timer must outlive any single failure
            log.exception("scheduler: check failed; trying again in a minute")
            sleep(60.0)


def serve(settings: Settings, host: str = "127.0.0.1", port: int = 8000, schedule: bool = True):
    import uvicorn

    db = DB(settings.db_path)
    hours = float((settings.cfg.get("schedule") or {}).get("run_every_hours") or 0)
    if schedule and hours > 0:
        threading.Thread(target=_scheduler, args=(settings, db, hours), daemon=True).start()
    print(f"\n  Talash dashboard → http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{port}\n")
    uvicorn.run(create_app(settings, db), host=host, port=port, log_level="warning")
