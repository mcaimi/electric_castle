"""Nodes and their runtime profiles."""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from electric_castle.api.auth import scoped
from electric_castle.api.deps import SessionDep
from electric_castle.api.errors import ApiError, ErrorResponse
from electric_castle.db.models import Gpu, Instance, Node
from electric_castle.runtime.profiles import ProfileStatus

router = APIRouter(prefix="/nodes", tags=["nodes"])


class ProfileView(BaseModel):
    name: str
    vllm_executable: str
    checked: bool = Field(description="False while `vllm --version` is still running.")
    version: str | None
    error: str | None


class NodeView(BaseModel):
    id: str
    hostname: str
    status: str
    gpu_vendor: str | None
    agent_url: str | None = Field(description="Null for the node the manager runs on.")
    gpu_count: int = Field(description="Physical GPUs present, including those in MIG mode.")
    mig_slice_count: int = Field(description="MIG slices present.")
    instance_count: int
    profiles: list[ProfileView]
    first_seen: datetime
    last_seen: datetime


class NodeList(BaseModel):
    items: list[NodeView]


def _profiles(request: Request, node_id: str) -> list[ProfileView]:
    state = request.app.state
    if node_id != state.agent.node_id:
        return []
    checked: dict[str, ProfileStatus] = getattr(state, "profile_status", {})
    views = []
    for name, profile in sorted(state.settings.runtime.profiles.items()):
        status = checked.get(name)
        views.append(
            ProfileView(
                name=name,
                vllm_executable=str(profile.vllm_executable),
                checked=status is not None,
                version=status.version if status else None,
                error=status.error if status else None,
            )
        )
    return views


async def _views(request: Request, session: SessionDep, nodes: list[Node]) -> list[NodeView]:
    counts: dict[tuple[str, str], int] = {
        (node_id, kind): int(count)
        for node_id, kind, count in (
            await session.execute(
                select(Gpu.node_id, Gpu.kind, func.count())
                .where(Gpu.present)
                .group_by(Gpu.node_id, Gpu.kind)
            )
        ).all()
    }
    instance_counts = dict(
        (
            await session.execute(select(Instance.node_id, func.count()).group_by(Instance.node_id))
        ).all()
    )
    return [
        NodeView(
            id=n.id,
            hostname=n.hostname,
            status=n.status,
            gpu_vendor=n.gpu_vendor,
            agent_url=n.agent_url,
            gpu_count=counts.get((n.id, "gpu"), 0),
            mig_slice_count=counts.get((n.id, "mig"), 0),
            instance_count=int(instance_counts.get(n.id, 0)),
            profiles=_profiles(request, n.id),
            first_seen=n.first_seen,
            last_seen=n.last_seen,
        )
        for n in nodes
    ]


@router.get("", name="list", summary="List nodes", **scoped("read"))
async def list_nodes(request: Request, session: SessionDep) -> NodeList:
    nodes = list((await session.scalars(select(Node).order_by(Node.id))).all())
    return NodeList(items=await _views(request, session, nodes))


@router.get(
    "/{node_id}",
    name="get",
    summary="Get a node",
    **scoped("read"),
    responses={404: {"model": ErrorResponse, "description": "Unknown node"}},
)
async def get_node(node_id: str, request: Request, session: SessionDep) -> NodeView:
    node = await session.get(Node, node_id)
    if node is None:
        raise ApiError(404, "node_not_found", f"node {node_id!r} not found", {"node_id": node_id})
    return (await _views(request, session, [node]))[0]
