"""API key management."""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, Response
from pydantic import BaseModel, Field

from electric_castle.api.auth import scoped
from electric_castle.api.deps import SessionDep
from electric_castle.api.errors import ApiError, ErrorResponse
from electric_castle.db.models import ApiKey
from electric_castle.db.repo import ApiKeyRepo
from electric_castle.security import Scope

router = APIRouter(prefix="/api-keys", tags=["api-keys"])
ADMIN = scoped("admin")


class ApiKeyCreate(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    scopes: list[Scope] = Field(min_length=1)


class ApiKeyView(BaseModel):
    id: str
    name: str
    prefix: str
    scopes: list[str]
    created_at: datetime
    last_used_at: datetime | None
    revoked_at: datetime | None


class ApiKeyCreated(ApiKeyView):
    token: str = Field(description="Shown only once.")


class ApiKeyList(BaseModel):
    items: list[ApiKeyView]


def key_view(key: ApiKey) -> ApiKeyView:
    return ApiKeyView(
        id=key.id,
        name=key.name,
        prefix=key.prefix,
        scopes=key.scopes,
        created_at=key.created_at,
        last_used_at=key.last_used_at,
        revoked_at=key.revoked_at,
    )


@router.post("", name="create", status_code=201, summary="Create an API key", **ADMIN)
async def create_api_key(body: ApiKeyCreate, session: SessionDep) -> ApiKeyCreated:
    key, token = ApiKeyRepo(session).create(body.name, body.scopes, datetime.now(UTC))
    await session.commit()
    return ApiKeyCreated(**key_view(key).model_dump(), token=token)


@router.get("", name="list", summary="List API keys", **ADMIN)
async def list_api_keys(session: SessionDep) -> ApiKeyList:
    return ApiKeyList(items=[key_view(k) for k in await ApiKeyRepo(session).list_all()])


@router.delete(
    "/{key_id}",
    name="revoke",
    status_code=204,
    summary="Revoke an API key",
    **ADMIN,
    responses={404: {"model": ErrorResponse, "description": "Unknown key"}},
)
async def revoke_api_key(key_id: str, session: SessionDep) -> Response:
    key = await ApiKeyRepo(session).get(key_id)
    if key is None:
        raise ApiError(404, "api_key_not_found", f"API key {key_id!r} not found")
    if key.revoked_at is None:
        key.revoked_at = datetime.now(UTC)
        await session.commit()
    return Response(status_code=204)
