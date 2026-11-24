"""Command-line interface."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer
import uvicorn
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from electric_castle import __version__
from electric_castle.config import ConfigError, Settings, load_settings
from electric_castle.db import migrate
from electric_castle.logging import configure_logging

app = typer.Typer(
    name="electric-castle",
    help="Manager and REST API for vLLM instances on shared GPUs.",
    no_args_is_help=True,
    add_completion=False,
)
db_app = typer.Typer(help="Database schema management.", no_args_is_help=True)
app.add_typer(db_app, name="db")
apikey_app = typer.Typer(help="API key management.", no_args_is_help=True)
app.add_typer(apikey_app, name="apikey")


@app.callback()
def _root(
    ctx: typer.Context,
    config: Annotated[
        Path | None,
        typer.Option(
            "--config",
            "-c",
            help="TOML configuration file (default: $EC_CONFIG_FILE or ./electric_castle.toml).",
        ),
    ] = None,
) -> None:
    ctx.obj = config


def _settings(ctx: typer.Context) -> Settings:
    try:
        return load_settings(ctx.obj)
    except (ConfigError, ValidationError) as exc:
        typer.echo(f"error: invalid configuration: {exc}", err=True)
        raise typer.Exit(code=2) from exc


@app.command()
def serve(
    ctx: typer.Context,
    host: Annotated[str | None, typer.Option(help="Bind address (overrides config).")] = None,
    port: Annotated[int | None, typer.Option(help="Bind port (overrides config).")] = None,
) -> None:
    """Run the API server (always a single worker process)."""
    from electric_castle.api.app import create_app

    settings = _settings(ctx)
    updates = {k: v for k, v in {"host": host, "port": port}.items() if v is not None}
    if updates:
        server = settings.server.model_validate({**settings.server.model_dump(), **updates})
        settings = settings.model_copy(update={"server": server})

    configure_logging(settings.logging.level, settings.logging.format)
    uvicorn.run(
        create_app(settings),
        host=settings.server.host,
        port=settings.server.port,
        log_config=None,
        proxy_headers=False,
    )


@app.command()
def openapi(
    ctx: typer.Context,
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Write to file instead of stdout.")
    ] = None,
) -> None:
    """Print the OpenAPI schema without starting the server."""
    from electric_castle.api.app import create_app

    schema = create_app(_settings(ctx)).openapi()
    text = json.dumps(schema, indent=2, sort_keys=True) + "\n"
    if output is None:
        typer.echo(text, nl=False)
    else:
        output.write_text(text)


@app.command()
def gpus(
    ctx: typer.Context,
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON.")] = False,
) -> None:
    """Detect GPUs with the configured provider and print inventory and current telemetry."""
    from electric_castle.gpu.base import GpuProviderError
    from electric_castle.gpu.factory import create_provider

    settings = _settings(ctx)
    configure_logging(settings.logging.level, "console")
    try:
        provider = create_provider(settings.gpu)
    except GpuProviderError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    try:
        devices = provider.list_devices()
        samples = {s.uuid: s for s in provider.sample()}
    finally:
        provider.shutdown()

    if as_json:
        payload = [
            {**d.model_dump(), "telemetry": s.model_dump(mode="json") if s else None}
            for d in devices
            for s in [samples.get(d.uuid)]
        ]
        typer.echo(json.dumps({"vendor": provider.vendor, "gpus": payload}, indent=2))
        return

    if not devices:
        typer.echo("no GPUs detected")
        return
    gib = 1024**3
    typer.echo(f"{'IDX':<4}{'NAME':<28}{'UUID':<44}{'MEMORY (GiB)':<16}{'UTIL':>6}")
    for d in devices:
        s = samples.get(d.uuid)
        used = f"{s.memory_used_bytes / gib:.1f}" if s else "?"
        util = f"{s.utilization_ratio:.0%}" if s and s.utilization_ratio is not None else "-"
        memory = f"{used}/{d.memory_total_bytes / gib:.1f}"
        typer.echo(f"{d.index:<4}{d.name[:27]:<28}{d.uuid[:43]:<44}{memory:<16}{util:>6}")


@app.command()
def profiles(
    ctx: typer.Context,
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON.")] = False,
) -> None:
    """Check configured vLLM runtime profiles and report their versions."""
    from electric_castle.runtime.profiles import probe_profile

    settings = _settings(ctx)
    statuses = [probe_profile(name, p) for name, p in sorted(settings.runtime.profiles.items())]
    if as_json:
        typer.echo(json.dumps([s.model_dump() for s in statuses], indent=2))
    elif not statuses:
        typer.echo("no runtime profiles configured")
    else:
        for s in statuses:
            detail = s.version if s.error is None else f"ERROR: {s.error}"
            typer.echo(f"{s.name:<16}{detail:<32}{s.vllm_executable}")
    if any(s.error for s in statuses):
        raise typer.Exit(code=1)


@app.command()
def version() -> None:
    """Print the version."""
    typer.echo(__version__)


@db_app.command("upgrade")
def db_upgrade(
    ctx: typer.Context,
    revision: Annotated[str, typer.Argument(help="Target revision.")] = "head",
) -> None:
    """Apply database migrations."""
    settings = _settings(ctx)
    configure_logging(settings.logging.level, "console")
    migrate.upgrade(settings.database_url, revision)
    typer.echo(
        f"database at revision {asyncio.run(migrate.current_revision(settings.database_url))}"
    )


@db_app.command("current")
def db_current(ctx: typer.Context) -> None:
    """Show the current database revision."""
    settings = _settings(ctx)
    current = asyncio.run(migrate.current_revision(settings.database_url))
    head = migrate.head_revision()
    typer.echo(f"current: {current or '<none>'}  head: {head}")


def _run_db[T](settings: Settings, fn: Callable[[AsyncSession], Awaitable[T]]) -> T:
    """Migrate, then run ``fn`` in a transaction."""
    from electric_castle.db.engine import create_engine, create_session_factory

    migrate.upgrade(settings.database_url)

    async def runner() -> T:
        engine = create_engine(settings.database_url)
        try:
            async with create_session_factory(engine).begin() as session:
                return await fn(session)
        finally:
            await engine.dispose()

    return asyncio.run(runner())


@apikey_app.command("create")
def apikey_create(
    ctx: typer.Context,
    name: Annotated[str, typer.Option(help="Label for the key.")],
    scope: Annotated[
        list[str], typer.Option("--scope", "-s", help="read, write or admin (repeatable).")
    ],
) -> None:
    """Create an API key and print its token (shown only once)."""
    from electric_castle.db.repo import ApiKeyRepo
    from electric_castle.security import SCOPE_LEVELS

    unknown = sorted(set(scope) - set(SCOPE_LEVELS))
    if unknown:
        typer.echo(f"error: unknown scope(s): {', '.join(unknown)}", err=True)
        raise typer.Exit(code=2)
    settings = _settings(ctx)

    async def create(session: AsyncSession) -> tuple[str, str, list[str]]:
        key, token = ApiKeyRepo(session).create(name, scope, datetime.now(UTC))
        return key.id, token, key.scopes

    key_id, token, scopes = _run_db(settings, create)
    typer.echo(f"id:     {key_id}\nscopes: {', '.join(scopes)}\ntoken:  {token}")
    typer.echo("Store the token now; it cannot be shown again.", err=True)


@apikey_app.command("list")
def apikey_list(ctx: typer.Context) -> None:
    """List API keys."""
    from electric_castle.db.repo import ApiKeyRepo

    async def fetch(session: AsyncSession) -> list[tuple[str, str, str, str, str]]:
        return [
            (
                k.id,
                k.prefix,
                k.name,
                ",".join(k.scopes),
                "revoked" if k.revoked_at else "active",
            )
            for k in await ApiKeyRepo(session).list_all()
        ]

    rows = _run_db(_settings(ctx), fetch)
    if not rows:
        typer.echo("no API keys")
        return
    for key_id, prefix, name, scopes, state in rows:
        typer.echo(f"{key_id}  {prefix}  {state:<8}{scopes:<18}{name}")


@apikey_app.command("revoke")
def apikey_revoke(
    ctx: typer.Context,
    key: Annotated[str, typer.Argument(help="Key id or token prefix.")],
) -> None:
    """Revoke an API key."""
    from electric_castle.db.repo import ApiKeyRepo

    async def revoke(session: AsyncSession) -> bool:
        row = await ApiKeyRepo(session).resolve(key)
        if row is None:
            return False
        if row.revoked_at is None:
            row.revoked_at = datetime.now(UTC)
        return True

    if not _run_db(_settings(ctx), revoke):
        typer.echo(f"error: no API key {key!r}", err=True)
        raise typer.Exit(code=1)
    typer.echo("revoked")
