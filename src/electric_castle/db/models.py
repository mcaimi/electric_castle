"""ORM models."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from electric_castle.db.types import UTCDateTime

# Deterministic constraint names keep Alembic batch migrations on SQLite reproducible.
NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class Node(Base):
    __tablename__ = "nodes"

    id: Mapped[str] = mapped_column(String(255), primary_key=True)
    hostname: Mapped[str] = mapped_column(String(255))
    agent_url: Mapped[str | None] = mapped_column(String(1024), default=None)
    status: Mapped[str] = mapped_column(String(32))
    gpu_vendor: Mapped[str | None] = mapped_column(String(16), default=None)
    first_seen: Mapped[datetime] = mapped_column(UTCDateTime())
    last_seen: Mapped[datetime] = mapped_column(UTCDateTime())

    gpus: Mapped[list[Gpu]] = relationship(back_populates="node", cascade="all, delete-orphan")


class Gpu(Base):
    __tablename__ = "gpus"

    uuid: Mapped[str] = mapped_column(String(128), primary_key=True)
    node_id: Mapped[str] = mapped_column(ForeignKey("nodes.id", ondelete="CASCADE"), index=True)
    index: Mapped[int] = mapped_column(Integer)
    vendor: Mapped[str] = mapped_column(String(16))
    name: Mapped[str] = mapped_column(String(255))
    pci_bus_id: Mapped[str] = mapped_column(String(64))
    memory_total_bytes: Mapped[int] = mapped_column(BigInteger)
    mig_enabled: Mapped[bool] = mapped_column(Boolean, default=False)
    kind: Mapped[str] = mapped_column(String(8), default="gpu", server_default="gpu")
    # Plain column, not a foreign key: slices and parents are synced together and a vanished
    # parent must not block marking its slices absent.
    parent_uuid: Mapped[str | None] = mapped_column(String(128), index=True, default=None)
    mig_profile: Mapped[str | None] = mapped_column(String(32), default=None)
    mig_gi_id: Mapped[int | None] = mapped_column(Integer, default=None)
    mig_ci_id: Mapped[int | None] = mapped_column(Integer, default=None)
    present: Mapped[bool] = mapped_column(Boolean, default=True)
    first_seen: Mapped[datetime] = mapped_column(UTCDateTime())
    last_seen: Mapped[datetime] = mapped_column(UTCDateTime())

    node: Mapped[Node] = relationship(back_populates="gpus")


class Instance(Base):
    __tablename__ = "instances"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    name: Mapped[str] = mapped_column(String(63), unique=True)
    node_id: Mapped[str] = mapped_column(ForeignKey("nodes.id"), index=True)
    spec: Mapped[dict[str, Any]] = mapped_column(JSON)
    generation: Mapped[int] = mapped_column(Integer, default=1)
    desired_state: Mapped[str] = mapped_column(String(16))
    status: Mapped[str] = mapped_column(String(16), index=True)
    status_reason: Mapped[str | None] = mapped_column(Text, default=None)
    port: Mapped[int | None] = mapped_column(Integer, unique=True, default=None)
    runtime_backend: Mapped[str] = mapped_column(String(32))
    runtime_handle: Mapped[dict[str, Any] | None] = mapped_column(JSON, default=None)
    run_count: Mapped[int] = mapped_column(Integer, default=0)
    restart_count: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    restart_streak: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    streak_started_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), default=None)
    backoff_until: Mapped[datetime | None] = mapped_column(UTCDateTime(), default=None)
    running_since: Mapped[datetime | None] = mapped_column(UTCDateTime(), default=None)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime())
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime())

    reservations: Mapped[list[GpuReservation]] = relationship(
        back_populates="instance", cascade="all, delete-orphan", passive_deletes=True
    )


class GpuReservation(Base):
    __tablename__ = "gpu_reservations"
    __table_args__ = (UniqueConstraint("instance_id", "gpu_uuid"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    instance_id: Mapped[str] = mapped_column(
        ForeignKey("instances.id", ondelete="CASCADE"), index=True
    )
    gpu_uuid: Mapped[str] = mapped_column(ForeignKey("gpus.uuid"), index=True)
    memory_fraction: Mapped[float] = mapped_column(Float)
    exclusive: Mapped[bool] = mapped_column(Boolean)

    instance: Mapped[Instance] = relationship(back_populates="reservations")


class InstanceRun(Base):
    __tablename__ = "instance_runs"
    __table_args__ = (UniqueConstraint("instance_id", "run_no"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    instance_id: Mapped[str] = mapped_column(
        ForeignKey("instances.id", ondelete="CASCADE"), index=True
    )
    run_no: Mapped[int] = mapped_column(Integer)
    pid: Mapped[int] = mapped_column(Integer)
    port: Mapped[int] = mapped_column(Integer)
    gpu_uuids: Mapped[list[str]] = mapped_column(JSON)
    memory_fraction: Mapped[float] = mapped_column(Float)
    log_path: Mapped[str] = mapped_column(Text)
    started_at: Mapped[datetime] = mapped_column(UTCDateTime())
    ended_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), default=None)
    exit_code: Mapped[int | None] = mapped_column(Integer, default=None)
    signal: Mapped[int | None] = mapped_column(Integer, default=None)
    end_reason: Mapped[str | None] = mapped_column(String(32), default=None)


class EventRecord(Base):
    """Audit log. Not linked by foreign key so events outlive deleted instances."""

    __tablename__ = "events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ts: Mapped[datetime] = mapped_column(UTCDateTime(), index=True)
    instance_id: Mapped[str | None] = mapped_column(String(36), index=True, default=None)
    type: Mapped[str] = mapped_column(String(64), index=True)
    from_status: Mapped[str | None] = mapped_column(String(16), default=None)
    to_status: Mapped[str | None] = mapped_column(String(16), default=None)
    message: Mapped[str | None] = mapped_column(Text, default=None)
    data: Mapped[dict[str, Any] | None] = mapped_column(JSON, default=None)


class ApiKey(Base):
    __tablename__ = "api_keys"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    name: Mapped[str] = mapped_column(String(128))
    prefix: Mapped[str] = mapped_column(String(8), unique=True)
    secret_hash: Mapped[str] = mapped_column(String(64))
    scopes: Mapped[list[str]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime())
    last_used_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), default=None)
    revoked_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), default=None)
