"""Independent email accounts. Only identity records belong in the account store."""
from collections import deque
from contextlib import contextmanager
import hashlib
from pathlib import Path
import secrets
import sqlite3
from threading import Lock
from time import monotonic
import unicodedata

import certifi
import psycopg
from email_validator import EmailNotValidError, validate_email

from src.auth import MAX_PASSWORD, check_password, hash_password, verify_password


class AccountStoreError(Exception):
    """The account database is unavailable."""


def identity(email):
    try:
        value = validate_email(email.strip(), check_deliverability=False, allow_smtputf8=False)
    except EmailNotValidError:
        raise ValueError("Enter a valid email address.") from None
    # Email is a login identifier only. There is no mailing or recovery service.
    return hashlib.sha256(value.ascii_email.lower().encode("ascii")).hexdigest()


def display_name(raw):
    value = unicodedata.normalize("NFC", raw).strip()
    if not value or len(value) > 80 or not value.isprintable():
        raise ValueError("Enter a name of up to 80 characters.")
    return value


class Attempts:
    """Bound expensive password work without one shared five-attempt lockout."""
    def __init__(self):
        self.lock = Lock()
        self.recent = deque()

    def allow(self, key, browser):
        with self.lock:
            now = monotonic()
            while self.recent and self.recent[0][0] <= now - 60:
                self.recent.popleft()
            if (len(self.recent) >= 120 or sum(k == key for _, k, _ in self.recent) >= 5
                    or sum(b == browser for _, _, b in self.recent) >= 12):
                return False
            self.recent.append((now, key, browser))
            return True

    def clear(self, key):
        with self.lock:
            self.recent = deque(entry for entry in self.recent if entry[1] != key)


class Accounts:
    def __init__(self, directory, url=None):
        self.url = url
        self.path = Path(directory) / "accounts.sqlite"
        self.dummy = hash_password(secrets.token_urlsafe())
        # Only the local SQLite database is created by the application.
        # The hosted role has no schema or table creation permissions.
        if not url:
            with self.transaction() as execute:
                execute("""CREATE TABLE IF NOT EXISTS gridshield_accounts (
                    account_id TEXT PRIMARY KEY, email_key TEXT NOT NULL UNIQUE,
                    display_name TEXT NOT NULL, password_hash TEXT NOT NULL,
                    version INTEGER NOT NULL DEFAULT 1,
                    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                )""")

    @contextmanager
    def transaction(self):
        if self.url:
            try:
                with psycopg.connect(
                    self.url, connect_timeout=12, sslmode="verify-full",
                    sslrootcert=certifi.where(), channel_binding="require",
                ) as db:
                    db.execute("SET LOCAL statement_timeout = '8s'")
                    yield lambda sql, args=(): db.execute(sql.replace("?", "%s"), args)
            except psycopg.Error:
                raise AccountStoreError("Account storage is unavailable.") from None
            return
        # Offline tests have a disposable SQLite store and use no hosted credentials.
        db = sqlite3.connect(self.path, timeout=5)
        try:
            with db:
                yield db.execute
        finally:
            db.close()

    def current(self, user):
        with self.transaction() as execute:
            return execute("SELECT 1 FROM gridshield_accounts WHERE account_id=? AND version=?",
                           (user["account_id"], user["version"])).fetchone() is not None

    def register(self, email_key, name, password):
        name = display_name(name)
        check_password(password)
        account_id = secrets.token_hex(16)
        encoded = hash_password(password)
        with self.transaction() as execute:
            result = execute("""INSERT INTO gridshield_accounts
                (account_id, email_key, display_name, password_hash)
                VALUES (?,?,?,?) ON CONFLICT (email_key) DO NOTHING""",
                (account_id, email_key, name, encoded))
            if not result.rowcount:
                raise ValueError("Unable to create this account. If you already registered, use Login.")
        return dict(account_id=account_id, username=name, version=1)

    def login(self, email_key, password):
        with self.transaction() as execute:
            row = execute("""SELECT account_id, display_name, version, password_hash
                FROM gridshield_accounts WHERE email_key=?""", (email_key,)).fetchone()
        if (len(password) > MAX_PASSWORD or not verify_password(password, row[3] if row else self.dummy)
                or not row):
            return None
        return dict(account_id=row[0], username=row[1], version=row[2])

    def change(self, user, current, new):
        check_password(new)
        if current == new:
            raise ValueError("Choose a password different from your current one.")
        owner = (user["account_id"], user["version"])
        with self.transaction() as execute:
            row = execute("""SELECT password_hash FROM gridshield_accounts
                WHERE account_id=? AND version=?""", owner).fetchone()
        if not row or len(current) > MAX_PASSWORD or not verify_password(current, row[0]):
            raise ValueError("Check your current password.")
        encoded = hash_password(new)
        with self.transaction() as execute:
            changed = execute("""UPDATE gridshield_accounts SET password_hash=?, version=version+1
                WHERE account_id=? AND version=?""", (encoded, *owner))
            if not changed.rowcount:
                raise ValueError("Your account changed. Please log in again.")
        return dict(user, version=user["version"] + 1)
