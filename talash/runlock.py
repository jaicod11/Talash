"""A lock file next to the database, so only one Talash run uses it at a time:
a CLI run, the dashboard (Run now or its timer) and a Docker container all check it.

It is a plain file created with O_EXCL rather than an flock, because advisory locks
aren't shared between a Mac and a Docker Desktop container on the same bind mount,
while the file itself is. The holder touches it every few seconds; a lock nobody has
touched for STALE_AFTER seconds (a crashed run) is taken over.
"""
from __future__ import annotations

import json
import os
import socket
import threading
import time
from pathlib import Path


class RunLock:
    STALE_AFTER = 300.0     # seconds without a heartbeat before a lock counts as abandoned
    HEARTBEAT = 20.0

    def __init__(self, path: Path | str | None):
        self.path = Path(path) if path else None
        self._stop = threading.Event()
        self._beat: threading.Thread | None = None
        self.held = False

    @classmethod
    def for_db(cls, db_path: Path | str) -> "RunLock":
        """data/talash.db → data/talash.lock (no lock for an in-memory database)."""
        if str(db_path) == ":memory:":
            return cls(None)
        return cls(Path(db_path).with_suffix(".lock"))

    def acquire(self) -> bool:
        if self.path is None:
            self.held = True
            return True
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(2):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError:
                if self._stale():
                    self.path.unlink(missing_ok=True)
                    continue
                return False
            with os.fdopen(fd, "w") as f:
                json.dump({"pid": os.getpid(), "host": socket.gethostname(),
                           "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, f)
            self.held = True
            self._stop.clear()
            self._beat = threading.Thread(target=self._heartbeat, name="talash-runlock", daemon=True)
            self._beat.start()
            return True
        return False

    def release(self) -> None:
        if not self.held:
            return
        self.held = False
        self._stop.set()
        if self._beat:
            self._beat.join(timeout=2)
        if self.path is not None:
            info = self.holder_info()
            if info.get("pid") == os.getpid() and info.get("host") == socket.gethostname():
                self.path.unlink(missing_ok=True)

    def holder_info(self) -> dict:
        try:
            return json.loads(self.path.read_text()) if self.path else {}
        except (OSError, ValueError):
            return {}

    def describe_holder(self) -> str:
        info = self.holder_info()
        if not info:
            return f"lock file {self.path}"
        return f"pid {info.get('pid')} on {info.get('host')}, started {info.get('started')}; lock file {self.path}"

    def _heartbeat(self) -> None:
        while not self._stop.wait(self.HEARTBEAT):
            try:
                os.utime(self.path)
            except OSError:
                pass

    def _stale(self) -> bool:
        try:
            age = time.time() - self.path.stat().st_mtime
        except FileNotFoundError:
            return True
        if age > self.STALE_AFTER:
            return True
        info = self.holder_info()
        if info.get("host") == socket.gethostname():
            pid = info.get("pid")
            if pid == os.getpid():      # left behind by an earlier run of this same process
                return True
            if isinstance(pid, int) and not _pid_alive(pid):
                return True
        return False


def _pid_alive(pid: int) -> bool:
    if os.name == "nt":   # os.kill(pid, 0) sends Ctrl-C on Windows; rely on the heartbeat age there
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return True
    return True
