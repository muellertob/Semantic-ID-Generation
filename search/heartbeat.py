"""
The heartbeat of one run: a file in the run folder that says which process runs it and when it last showed life.

A thread rewrites the file every INTERVAL while the run lives. A killed worker stops rewriting it, so a reader on any
host can tell a dead run from a live one by the age of the time in the file: `alive` is the one rule for the reaper and
the rerun queue. The first beat is written on entry, before any stage starts. A failed write is logged, not raised: a
short NFS hiccup must not end a run.
"""
import logging
import os
import socket
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

from search.json_files import read_json, replace_json
from search.layout import HEARTBEAT

logger = logging.getLogger(__name__)

INTERVAL = timedelta(seconds=60)
GRACE = 15 * INTERVAL  # 15 beats: a stalled write or a slow NFS server never makes a live run look dead; the clocks
                       # of the servers need to agree to minutes only


def require_aware(now: datetime) -> None:
    # beats and stamps hold UTC with an offset; a naive time cannot be compared with them
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")


def stamp(now: datetime) -> dict:
    """Which process wrote a file, and when: the content of beats, queue claims and releases, and reaper marks."""
    return {"host": socket.gethostname(), "pid": os.getpid(), "time": now.isoformat(timespec="seconds")}


def read_stamp(path: str | Path) -> datetime | None:
    """The time of the stamp in `path`, or None if there is no such file."""
    data = read_json(path)
    return datetime.fromisoformat(data["time"]) if data is not None else None


def alive(folder: str | Path, fallback: datetime, now: datetime) -> bool:
    """The run in `folder` shows life: its last beat, or `fallback` before the first one, is at most GRACE old."""
    require_aware(now)
    last_sign = read_stamp(Path(folder) / HEARTBEAT) or fallback
    return now - last_sign <= GRACE


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Heartbeat:
    def __init__(self, path: str | Path, interval_s: float = INTERVAL.total_seconds()):
        self._path = Path(path)
        self._interval_s = interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="heartbeat", daemon=True)

    def __enter__(self) -> "Heartbeat":
        self._beat()
        self._thread.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self._stop.set()  # wakes the thread at once, it does not wait out the interval
        self._thread.join()

    def _loop(self) -> None:
        while not self._stop.wait(self._interval_s):
            self._beat()

    def _beat(self) -> None:
        try:
            replace_json(self._path, stamp(_now()))
        except Exception:
            logger.exception("heartbeat write failed: %s", self._path)
