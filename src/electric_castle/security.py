"""API token format, generation and hashing.

Tokens look like ``ec_<prefix>_<secret>``. The prefix (8 hex chars) is stored in clear and used
for lookup; only a SHA-256 of the secret is stored. Secrets are 256-bit random values, so a slow
password hash adds nothing.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from dataclasses import dataclass
from typing import Literal

Scope = Literal["read", "write", "admin"]

SCOPE_LEVELS: dict[str, int] = {"read": 1, "write": 2, "admin": 3}

TOKEN_RE = re.compile(r"^ec_([0-9a-f]{8})_([A-Za-z0-9_-]{32,})$")


@dataclass(frozen=True)
class GeneratedToken:
    token: str
    prefix: str
    secret_hash: str


def hash_secret(secret: str) -> str:
    return hashlib.sha256(secret.encode()).hexdigest()


def generate_token() -> GeneratedToken:
    prefix = secrets.token_hex(4)
    secret = secrets.token_urlsafe(32)
    return GeneratedToken(f"ec_{prefix}_{secret}", prefix, hash_secret(secret))


def parse_token(token: str) -> tuple[str, str] | None:
    """Return ``(prefix, secret)`` or ``None`` when the token is malformed."""
    m = TOKEN_RE.match(token)
    return (m.group(1), m.group(2)) if m else None


def secret_matches(secret: str, secret_hash: str) -> bool:
    return hmac.compare_digest(hash_secret(secret), secret_hash)


def scope_level(scopes: list[str] | tuple[str, ...]) -> int:
    """Scopes are hierarchical: admin implies write, write implies read."""
    return max((SCOPE_LEVELS.get(s, 0) for s in scopes), default=0)
