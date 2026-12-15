from __future__ import annotations

import json
import sqlite3
from contextvars import ContextVar
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Dict, List

from flask import g

# Only authenticated requests can bind an activity database.
_transaction = ContextVar("gridshield_db", default=None)


@contextmanager
def connection():
    path = g.grid_db
    active = _transaction.get()
    if active is not None and active[0] == path:
        yield active[1]
        return
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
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


def initialize() -> None:
    with connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS last_result (
                id INTEGER PRIMARY KEY CHECK(id=1),
                metrics TEXT NOT NULL,
                predictions BLOB NOT NULL,
                hybrid_rules_disagreements BLOB,
                paper_predictions BLOB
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
