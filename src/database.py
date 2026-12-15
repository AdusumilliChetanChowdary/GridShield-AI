from __future__ import annotations

import json
import sqlite3
from contextvars import ContextVar
from time import time
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Dict, List, Optional

from flask import g, has_request_context

from .auth import STARTER_PASSWORD, check_password, hash_password, needs_upgrade, verify_password
from .config import DB_PATH

# During a request both account checks and activity use the selected workspace.
# Looking up a missing binding must fail closed, never open the operator database.
_transaction = ContextVar("gridshield_db", default=None)
LOGIN_LIMIT = 5
LOGIN_WINDOW = 60



@contextmanager
def connection(*, account=False):
    path = g.grid_db if has_request_context() else DB_PATH
    active = _transaction.get()
    if active is not None and active[0] == path:
        yield active[1]
        return
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    if path != DB_PATH:
        conn.execute("PRAGMA max_page_count=1024")  # ~4 MiB per disposable demo
    token = _transaction.set((path, conn))
    try:
        yield conn
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    finally:
        _transaction.reset(token)
        conn.close()


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, definition: str) -> None:
    existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in existing:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def initialize(*, account=False) -> None:
    with connection(account=account) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS login_attempts (
                source TEXT NOT NULL,
                attempted_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'operator',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS command_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                username TEXT NOT NULL,
                command TEXT NOT NULL,
                intent TEXT NOT NULL,
                semantic_confidence REAL NOT NULL,
                semantic_margin REAL NOT NULL DEFAULT 0,
                semantic_backend TEXT NOT NULL,
                label TEXT NOT NULL,
                risk_level TEXT NOT NULL,
                reason TEXT NOT NULL,
                action TEXT NOT NULL,
                rule_id TEXT NOT NULL DEFAULT '',
                evidence_json TEXT NOT NULL DEFAULT '{}',
                grid_state_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS simulation_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                username TEXT NOT NULL,
                mode TEXT NOT NULL,
                committed INTEGER NOT NULL,
                payload_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                command_log_id INTEGER,
                timestamp TEXT NOT NULL,
                severity TEXT NOT NULL,
                message TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'open'
            );
            """
        )

        # Serialize schema changes when both launchers open a new installation.
        conn.execute("BEGIN IMMEDIATE")
        _ensure_column(conn, "command_logs", "semantic_margin", "REAL NOT NULL DEFAULT 0")
        _ensure_column(conn, "command_logs", "rule_id", "TEXT NOT NULL DEFAULT ''")
        _ensure_column(conn, "command_logs", "evidence_json", "TEXT NOT NULL DEFAULT '{}'")

        _ensure_column(conn, "users", "session_version", "INTEGER NOT NULL DEFAULT 1")
        if "must_change" not in {r["name"] for r in conn.execute("PRAGMA table_info(users)")}:
            conn.execute("ALTER TABLE users ADD COLUMN must_change INTEGER NOT NULL DEFAULT 0")
            # A legacy copy may already have the sample password. Keep all other hashes intact.
            row = conn.execute("SELECT password_hash FROM users WHERE username='admin'").fetchone()
            if row and verify_password(STARTER_PASSWORD, row[0]):
                conn.execute("UPDATE users SET must_change=1, session_version=session_version+1 "
                             "WHERE username='admin'")


def initialize_demo(starter_hash):
    """Create a demo principal in a fresh database. Never touch the private user."""
    if g.grid_db == DB_PATH or g.grid_db != g.demo.path:
        raise RuntimeError("An isolated database is required for a demo.")
    initialize()
    with connection() as conn:
        conn.execute(
            "INSERT INTO users(username, password_hash, role, created_at) VALUES(?,?,?,?)",
            ("admin", starter_hash, "demo", datetime.now(timezone.utc).isoformat()),
        )
    return {"username": "admin", "role": "demo", "version": 1, "must_change": False}


def admin_exists() -> bool:
    with connection(account=True) as conn:
        return conn.execute("SELECT 1 FROM users WHERE username='admin'").fetchone() is not None


def first_sign_in_pending() -> bool:
    with connection(account=True) as conn:
        row = conn.execute("SELECT must_change FROM users WHERE username='admin'").fetchone()
        return bool(row and row[0])


def set_admin_password(password: str, *, reset: bool = False) -> None:
    """Local provisioning only. Never overwrite an existing password on startup."""
    initial = not reset and password == STARTER_PASSWORD
    check_password(password, initial=initial)
    with connection(account=True) as conn:
        if reset:
            cursor = conn.execute(
                "UPDATE users SET password_hash=?, must_change=0, session_version=session_version+1 WHERE username='admin'",
                (hash_password(password),))
            if not cursor.rowcount:
                raise ValueError("No administrator exists yet. Start the application first.")
        else:
            conn.execute(
                "INSERT OR IGNORE INTO users(username,password_hash,role,created_at,must_change) VALUES(?,?,?,?,?)",
                ("admin", hash_password(password), "admin", datetime.now(timezone.utc).isoformat(), int(initial)),
            )


def valid_session(user) -> bool:
    if not isinstance(user, dict) or not user.get("username"):
        return False
    with connection(account=True) as conn:
        row = conn.execute("SELECT session_version,role,must_change FROM users WHERE username=?",
                           (user["username"],)).fetchone()
        return bool(row and row["session_version"] == user.get("version") and row["role"] == user.get("role")
                    and bool(row["must_change"]) == bool(user.get("must_change")))


def reserve_login(source: str) -> bool:
    """Count each attempt before hashing. SQLite serialises concurrent reservations."""
    now = time()
    with connection(account=True) as conn:
        conn.execute("DELETE FROM login_attempts WHERE attempted_at <= ?", (now - LOGIN_WINDOW,))
        n = conn.execute("SELECT COUNT(*) FROM login_attempts WHERE source=?", (source,)).fetchone()[0]
        if n >= LOGIN_LIMIT:
            return False
        conn.execute("INSERT INTO login_attempts VALUES (?,?)", (source, now))
        return True


def clear_logins(source: str) -> None:
    with connection(account=True) as conn:
        conn.execute("DELETE FROM login_attempts WHERE source=?", (source,))


def authenticate(username: str, password: str) -> Optional[Dict]:
    with connection(account=True) as conn:
        row = conn.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
        if not row or not verify_password(password, row["password_hash"]):
            return None
        if needs_upgrade(row["password_hash"]):
            conn.execute("UPDATE users SET password_hash=? WHERE id=? AND password_hash=?",
                         (hash_password(password), row["id"], row["password_hash"]))
        return {"username": row["username"], "role": row["role"], "version": row["session_version"],
                "must_change": bool(row["must_change"])}


def change_password(username: str, old_password: str, new_password: str) -> bool:
    check_password(new_password)
    if new_password == old_password:
        raise ValueError("Choose a different password.")
    with connection(account=True) as conn:
        row = conn.execute("SELECT password_hash FROM users WHERE username=?", (username,)).fetchone()
        if not row or not verify_password(old_password, row[0]):
            return False
        cursor = conn.execute(
            "UPDATE users SET password_hash=?, must_change=0, session_version=session_version+1 WHERE username=? AND password_hash=?",
            (hash_password(new_password), username, row[0]),
        )
        return cursor.rowcount == 1


def get_log(log_id: int):
    if not 0 < log_id <= 2**63 - 1:
        return None
    with connection() as conn:
        row = conn.execute("SELECT * FROM command_logs WHERE id=?", (log_id,)).fetchone()
        return dict(row) if row else None


def log_command(username: str, result: Dict, grid_state: Dict) -> int:
    with connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO command_logs(
                timestamp, username, command, intent, semantic_confidence,
                semantic_margin, semantic_backend, label, risk_level, reason,
                action, rule_id, evidence_json, grid_state_json
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                result["timestamp_utc"],
                username,
                result["command"],
                result["intent"],
                result["semantic_confidence"],
                result.get("semantic_margin", 0.0),
                result["semantic_backend"],
                result["label"],
                result["risk_level"],
                result["reason"],
                result["action"],
                result.get("rule_id", ""),
                json.dumps(result.get("evidence", {})),
                json.dumps(grid_state),
            ),
        )
        return int(cur.lastrowid)


def log_simulation(username, mode, committed, payload):
    with connection() as conn:
        conn.execute('INSERT INTO simulation_runs(timestamp,username,mode,committed,payload_json) VALUES(?,?,?,?,?)',
            (datetime.now(timezone.utc).isoformat(), username, mode, int(committed), json.dumps(payload)))


def simulation_history(username, limit=15):
    with connection() as conn:
        rows = conn.execute('SELECT * FROM simulation_runs WHERE username=? ORDER BY id DESC LIMIT ?',
                            (username, limit)).fetchall()
    return [dict(row, payload=json.loads(row['payload_json'])) for row in rows]


def create_alert(command_log_id: int, severity: str, message: str) -> None:
    with connection() as conn:
        conn.execute(
            "INSERT INTO alerts(command_log_id,timestamp,severity,message,status) VALUES(?,?,?,?,?)",
            (command_log_id, datetime.now(timezone.utc).isoformat(), severity, message, "open"),
        )


def resolve_alert(alert_id: int) -> bool:
    if not 0 < alert_id <= 2**63 - 1:
        return False
    with connection() as conn:
        return conn.execute("UPDATE alerts SET status='resolved' WHERE id=? AND status='open'", (alert_id,)).rowcount == 1


def fetch_logs(limit: int = 500) -> List[Dict]:
    with connection() as conn:
        rows = conn.execute(
            "SELECT * FROM command_logs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


PAGE_SIZE = 50


def _log_filter(filters):
    parts, args = [], []
    for key, column in [("label", "label"), ("risk", "risk_level")]:
        value = filters.get(key, "all")
        if value != "all":
            parts.append(column + " = ?")
            args.append(value)
    if filters.get("q"):
        parts.append("instr(lower(command), lower(?)) > 0")
        args.append(filters["q"])
    return (" WHERE " + " AND ".join(parts) if parts else ""), args


def log_page(filters, page):
    clause, args = _log_filter(filters)
    with connection() as conn:
        count = conn.execute("SELECT COUNT(*) FROM command_logs" + clause, args).fetchone()[0]
        rows = conn.execute("SELECT * FROM command_logs" + clause +
                            " ORDER BY id DESC LIMIT ? OFFSET ?", (*args, PAGE_SIZE, (page - 1) * PAGE_SIZE))
        return [dict(row) for row in rows], count


def iter_log_rows(filters):
    """Return column names even for an empty export. Close SQLite on disconnect."""
    clause, args = _log_filter(filters)
    with connection() as conn:
        rows = conn.execute("SELECT * FROM command_logs" + clause + " ORDER BY id DESC", args)
        yield [column[0] for column in rows.description]
        for row in rows:
            yield tuple(row)


def fetch_alerts(limit: int = 200) -> List[Dict]:
    with connection() as conn:
        rows = conn.execute(
            """
            SELECT
                a.id, a.command_log_id, a.timestamp, a.severity, a.message, a.status,
                c.command, c.intent, c.rule_id, c.reason
            FROM alerts a
            LEFT JOIN command_logs c ON c.id = a.command_log_id
            ORDER BY a.id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def dashboard_counts() -> Dict[str, int]:
    with connection() as conn:
        total = conn.execute("SELECT COUNT(*) c FROM command_logs").fetchone()["c"]
        normal = conn.execute("SELECT COUNT(*) c FROM command_logs WHERE label='normal'").fetchone()["c"]
        invalid = conn.execute("SELECT COUNT(*) c FROM command_logs WHERE label='invalid'").fetchone()["c"]
        malicious = conn.execute("SELECT COUNT(*) c FROM command_logs WHERE label='malicious'").fetchone()["c"]
        alerts = conn.execute("SELECT COUNT(*) c FROM alerts WHERE status='open'").fetchone()["c"]
    return {
        "total": total,
        "normal": normal,
        "invalid": invalid,
        "malicious": malicious,
        "blocked": malicious + invalid,
        "open_alerts": alerts,
    }
