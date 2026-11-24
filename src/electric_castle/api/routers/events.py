"""Event log."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Query
from pydantic import BaseModel

from electric_castle.api.auth import scoped
from electric_castle.api.deps import SessionDep
from electric_castle.db.models import EventRecord
from electric_castle.db.repo import EventRepo

router = APIRouter(prefix="/events", tags=["events"])


class EventView(BaseModel):
    id: int
    ts: datetime
    instance_id: str | None
    type: str
    from_status: str | None
    to_status: str | None
    message: str | None
    data: dict[str, Any] | None


class EventList(BaseModel):
    items: list[EventView]


def event_view(e: EventRecord) -> EventView:
    return EventView(
        id=e.id,
        ts=e.ts,
        instance_id=e.instance_id,
        type=e.type,
        from_status=e.from_status,
        to_status=e.to_status,
        message=e.message,
        data=e.data,
    )


@router.get(
    "",
    name="list",
    summary="List events",
    description="Oldest first. Page with `after_id` set to the last id received.",
    **scoped("read"),
)
async def list_events(
    session: SessionDep,
    instance_id: str | None = None,
    type: Annotated[list[str] | None, Query(description="Repeat to match several.")] = None,
    since: datetime | None = None,
    after_id: int | None = None,
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
) -> EventList:
    rows = await EventRepo(session).list_events(
        instance_id=instance_id, types=type, since=since, after_id=after_id, limit=limit
    )
    return EventList(items=[event_view(e) for e in rows])
