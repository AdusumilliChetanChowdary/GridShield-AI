from __future__ import annotations

import hashlib
import hmac
import os

_ITERATIONS = 600_000
STARTER_PASSWORD = ""  # disabled in the hosted preview
MIN_PASSWORD = 8
MAX_PASSWORD = 128


def check_password(password: str, *, initial=False) -> None:
    """Apply the same limits to account creation, reset and password changes."""
    if not isinstance(password, str) or not MIN_PASSWORD <= len(password.strip()) or len(password) > MAX_PASSWORD:
        raise ValueError(f"Use {MIN_PASSWORD} to {MAX_PASSWORD} characters. Outer spaces do not count toward the minimum.")
    if not initial and password.strip() == STARTER_PASSWORD:
        raise ValueError("Choose a password different from the starter password.")


def needs_upgrade(encoded: str) -> bool:
    return int(encoded.split("$", 2)[1]) < _ITERATIONS



def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _ITERATIONS)
    return f"pbkdf2_sha256${_ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_password(password: str, encoded: str) -> bool:
    try:
        algo, iterations, salt_hex, digest_hex = encoded.split("$", 3)
        if algo != "pbkdf2_sha256" or not 1 <= int(iterations) <= 5_000_000:
            return False
        digest = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            bytes.fromhex(salt_hex),
            int(iterations),
        )
        return hmac.compare_digest(digest.hex(), digest_hex)
    except Exception:
        return False
