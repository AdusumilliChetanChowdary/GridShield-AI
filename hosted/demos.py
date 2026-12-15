"""Browser-specific, disposable simulator workspaces for a single Render process."""
from dataclasses import dataclass
from pathlib import Path
import secrets
from threading import Lock
from time import monotonic

from flask import g

DEMO_PASSWORD = "Admin@123"


@dataclass
class Workspace:
    key: str
    path: Path
    expires: float
    busy: int = 0
    personalized: bool = False
    closed: bool = False


class DemoStore:
    """Only server-created, live handles can select a demo database."""

    def __init__(self, directory, *, lifetime=1200, capacity=64):
        self.directory = Path(directory)
        self.lifetime = lifetime
        self.capacity = capacity
        self.lock = Lock()
        self.active = {}

    def _sweep(self, now):
        for key, item in list(self.active.items()):
            if not item.busy and (item.closed or item.expires <= now):
                item.path.unlink(missing_ok=True)
                del self.active[key]

    def _attach(self, item, now):
        item.busy += 1
        item.expires = now + self.lifetime
        g.demo = item
        g.grid_db = item.path
        return item

    def start(self):
        with self.lock:
            now = monotonic()
            self._sweep(now)
            if len(self.active) >= self.capacity:
                return None
            key = secrets.token_urlsafe(32)
            item = Workspace(key, self.directory / (key + ".db"), now + self.lifetime)
            self.active[key] = item
            return self._attach(item, now)

    def resume(self, key):
        with self.lock:
            now = monotonic()
            self._sweep(now)
            item = self.active.get(key)
            if not item or item.closed or item.expires <= now:
                return None
            return self._attach(item, now)

    def release(self, *, discard=False):
        item = g.pop("demo", None)
        if item is not None:
            with self.lock:
                item.closed |= discard
                item.busy -= 1
                self._sweep(monotonic())
