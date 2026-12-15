"""Bounded activity storage and revocable sessions for a single Render process."""
from dataclasses import dataclass, field
from pathlib import Path
import secrets
from threading import Lock
from time import monotonic

from flask import g
from src import database


@dataclass
class Workspace:
    path: Path
    version: int
    expires: float
    tickets: dict = field(default_factory=dict)
    busy: int = 0


class Workspaces:
    def __init__(self, directory, *, lifetime=1200, capacity=64):
        self.directory = Path(directory)
        self.lifetime = lifetime
        self.capacity = capacity
        self.lock = Lock()
        self.active = {}

    def _sweep(self, now):
        for key, item in list(self.active.items()):
            if not item.busy and item.expires <= now:
                item.path.unlink(missing_ok=True)
                del self.active[key]

    def issue(self, user):
        """Only a successful registration, login or password update can issue a ticket."""
        key, version = user["account_id"], user["version"]
        with self.lock:
            now = monotonic()
            self._sweep(now)
            item = self.active.get(key)
            if not item:
                if len(self.active) >= self.capacity:
                    return None
                item = Workspace(self.directory / (secrets.token_hex(24) + ".db"), version,
                                 now + self.lifetime)
                g.grid_db = item.path
                database.initialize()
                self.active[key] = item
            if version < item.version:
                return None
            if version > item.version:
                item.tickets.clear()
                item.version = version
            item.expires = now + self.lifetime
            item.tickets = {k: v for k, v in item.tickets.items() if v > now}
            if len(item.tickets) >= 12:
                del item.tickets[min(item.tickets, key=item.tickets.get)]
            token = secrets.token_urlsafe(32)
            item.tickets[token] = item.expires
            return token

    def bind(self, user, ticket):
        with self.lock:
            now = monotonic()
            self._sweep(now)
            item = self.active.get(user.get("account_id"))
            if not item or item.version != user.get("version") or item.tickets.get(ticket, 0) <= now:
                return False
            item.busy += 1
            g.workspace = item
            g.grid_db = item.path
            return True

    def refresh(self, ticket):
        with self.lock:
            item = g.workspace
            if ticket in item.tickets:
                item.expires = item.tickets[ticket] = monotonic() + self.lifetime

    def revoke(self, ticket):
        with self.lock:
            g.workspace.tickets.pop(ticket, None)

    def release(self):
        item = g.pop("workspace", None)
        if item is not None:
            with self.lock:
                item.busy -= 1
                self._sweep(monotonic())
