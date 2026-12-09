"""Bearer-token authentication with hierarchical scopes (read < write < admin)."""

from __future__ import annotations

import hmac
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from electric_castle.api.errors import ApiError
from electric_castle.config import Settings
from electric_castle.db.repo import ApiKeyRepo
from electric_castle.security import SCOPE_LEVELS, Scope, parse_token, scope_level, secret_matches

LAST_USED_RESOLUTION = timedelta(minutes=1)

bearer_scheme = HTTPBearer(auto_error=False, scheme_name="bearerAuth")


@dataclass(frozen=True)
class Principal:
    name: str
    scopes: tuple[str, ...]
    key_id: str | None = field(default=None)

    @property
    def level(self) -> int:
        return scope_level(self.scopes)


def _unauthorized(message: str) -> ApiError:
    return ApiError(401, "unauthenticated", message, headers={"WWW-Authenticate": "Bearer"})


async def authenticate(app: FastAPI, token: str) -> Principal | None:
    settings: Settings = app.state.ec.settings
    for i, bootstrap in enumerate(settings.auth.bootstrap_keys):
        if hmac.compare_digest(token.encode(), bootstrap.get_secret_value().encode()):
            return Principal(name=f"bootstrap-{i}", scopes=("admin",))

    parsed = parse_token(token)
    if parsed is None:
        return None
    prefix, secret = parsed
    async with app.state.ec.sessionmaker.begin() as session:
        key = await ApiKeyRepo(session).by_prefix(prefix)
        if key is None or key.revoked_at is not None or not secret_matches(secret, key.secret_hash):
            return None
        now = datetime.now(UTC)
        if key.last_used_at is None or now - key.last_used_at > LAST_USED_RESOLUTION:
            key.last_used_at = now
        return Principal(name=key.name, scopes=tuple(key.scopes), key_id=key.id)


class RequireScope:
    """Dependency enforcing a minimum scope. Instances are inspected to document the scope."""

    def __init__(self, scope: Scope) -> None:
        self.scope = scope

    async def __call__(
        self,
        request: Request,
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
    ) -> Principal:
        settings: Settings = request.app.state.ec.settings
        if not settings.auth.enabled:
            return Principal(name="anonymous", scopes=("admin",))
        if credentials is None:
            raise _unauthorized("missing bearer token")
        principal = await authenticate(request.app, credentials.credentials)
        if principal is None:
            raise _unauthorized("invalid or revoked token")
        if principal.level < SCOPE_LEVELS[self.scope]:
            raise ApiError(
                403,
                "forbidden",
                f"requires {self.scope!r} scope",
                {"required_scope": self.scope, "granted_scopes": list(principal.scopes)},
            )
        request.state.principal = principal
        return principal


require_read = RequireScope("read")
require_write = RequireScope("write")
require_admin = RequireScope("admin")
_REQUIREMENTS = {"read": require_read, "write": require_write, "admin": require_admin}


def scoped(scope: Scope) -> dict[str, Any]:
    """Route decorator kwargs that enforce ``scope`` and document it as ``x-required-scope``."""
    return {
        "dependencies": [Depends(_REQUIREMENTS[scope])],
        "openapi_extra": {"x-required-scope": scope},
    }
