"""Locate and read a Hugging Face hub cache without importing ``huggingface_hub``.

Layout: ``<cache>/models--<org>--<name>/{blobs,refs,snapshots}``. Snapshot files are symlinks
into ``blobs/``, so sizes are summed over blobs to count shared files once.
"""

from __future__ import annotations

import os
import stat
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

CacheSource = Literal["HF_HUB_CACHE", "HF_HOME", "XDG_CACHE_HOME", "default"]

MODEL_PREFIX = "models--"


class CachedRevision(BaseModel):
    commit: str
    refs: list[str] = Field(description='Refs pointing at this commit, such as "main".')
    last_modified: datetime


class CachedModel(BaseModel):
    repo_id: str
    size_bytes: int = Field(description="On-disk size, counting files shared by revisions once.")
    last_modified: datetime
    revisions: list[CachedRevision]


def resolve_hub_cache(env: Mapping[str, str]) -> tuple[Path, CacheSource]:
    """Hub cache directory for ``env``, in the order ``huggingface_hub`` resolves it."""
    if value := env.get("HF_HUB_CACHE"):
        return Path(value).expanduser(), "HF_HUB_CACHE"
    if value := env.get("HF_HOME"):
        return Path(value).expanduser() / "hub", "HF_HOME"
    if value := env.get("XDG_CACHE_HOME"):
        return Path(value).expanduser() / "huggingface" / "hub", "XDG_CACHE_HOME"
    home = Path(env["HOME"]) if env.get("HOME") else Path.home()
    return home / ".cache" / "huggingface" / "hub", "default"


def _mtime(st: os.stat_result) -> datetime:
    return datetime.fromtimestamp(st.st_mtime, UTC)


def _regular_files(directory: Path) -> list[os.stat_result]:
    """``lstat`` of every regular file below ``directory``; symlinks are never followed."""
    found = []
    for root, _dirs, files in os.walk(directory, followlinks=False):
        for name in files:
            try:
                st = os.lstat(os.path.join(root, name))
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode):
                found.append(st)
    return found


def _refs(refs_dir: Path) -> dict[str, list[str]]:
    by_commit: dict[str, list[str]] = {}
    if not refs_dir.is_dir() or refs_dir.is_symlink():
        return by_commit
    for root, _dirs, files in os.walk(refs_dir, followlinks=False):
        for name in files:
            path = Path(root, name)
            if path.is_symlink():
                continue
            try:
                commit = path.read_text().strip()
            except (OSError, UnicodeDecodeError):
                continue
            if commit:
                by_commit.setdefault(commit, []).append(path.relative_to(refs_dir).as_posix())
    return by_commit


def _scan_repo(repo_dir: Path) -> CachedModel:
    repo_id = repo_dir.name.removeprefix(MODEL_PREFIX).replace("--", "/")
    refs = _refs(repo_dir / "refs")

    revisions = []
    snapshots = repo_dir / "snapshots"
    if snapshots.is_dir() and not snapshots.is_symlink():
        for snap in snapshots.iterdir():
            st = os.lstat(snap)
            if not stat.S_ISDIR(st.st_mode):
                continue
            revisions.append(
                CachedRevision(
                    commit=snap.name,
                    refs=sorted(refs.get(snap.name, [])),
                    last_modified=_mtime(st),
                )
            )
    revisions.sort(key=lambda r: r.last_modified, reverse=True)

    # Regular files in snapshots/ appear when the cache was written without symlinks.
    files = _regular_files(repo_dir / "blobs") + _regular_files(snapshots)
    newest = max([_mtime(os.lstat(repo_dir)), *(_mtime(f) for f in files)])
    return CachedModel(
        repo_id=repo_id,
        size_bytes=sum(f.st_size for f in files),
        last_modified=newest,
        revisions=revisions,
    )


def scan_models(cache_dir: Path) -> list[CachedModel]:
    """Models in ``cache_dir`` sorted by repo id; empty when the directory does not exist."""
    if not cache_dir.is_dir():
        return []
    models = []
    for entry in cache_dir.iterdir():
        if not entry.name.startswith(MODEL_PREFIX) or entry.is_symlink() or not entry.is_dir():
            continue
        try:
            models.append(_scan_repo(entry))
        except OSError:
            continue
    return sorted(models, key=lambda m: m.repo_id)
