from __future__ import annotations

import os
from pathlib import Path

import pytest

from electric_castle.runtime.hf_cache import resolve_hub_cache, scan_models


@pytest.mark.parametrize(
    ("env", "expected", "source"),
    [
        (
            {"HF_HUB_CACHE": "/c", "HF_HOME": "/h", "XDG_CACHE_HOME": "/x", "HOME": "/u"},
            "/c",
            "HF_HUB_CACHE",
        ),
        ({"HF_HOME": "/h", "XDG_CACHE_HOME": "/x", "HOME": "/u"}, "/h/hub", "HF_HOME"),
        ({"XDG_CACHE_HOME": "/x", "HOME": "/u"}, "/x/huggingface/hub", "XDG_CACHE_HOME"),
        ({"HOME": "/u"}, "/u/.cache/huggingface/hub", "default"),
        ({"HF_HOME": "", "HOME": "/u"}, "/u/.cache/huggingface/hub", "default"),
    ],
)
def test_resolve_hub_cache(env: dict[str, str], expected: str, source: str) -> None:
    assert resolve_hub_cache(env) == (Path(expected), source)


def test_resolve_hub_cache_without_home() -> None:
    path, source = resolve_hub_cache({})
    assert path == Path.home() / ".cache" / "huggingface" / "hub"
    assert source == "default"


def _repo(cache: Path, repo_id: str) -> Path:
    repo = cache / ("models--" + repo_id.replace("/", "--"))
    (repo / "blobs").mkdir(parents=True)
    (repo / "refs").mkdir()
    (repo / "snapshots").mkdir()
    return repo


def _snapshot(repo: Path, commit: str, files: dict[str, str]) -> None:
    snap = repo / "snapshots" / commit
    snap.mkdir()
    for name, blob in files.items():
        (snap / name).symlink_to(Path("..", "..", "blobs", blob))


def test_scan_models(tmp_path: Path) -> None:
    cache = tmp_path / "hub"
    repo = _repo(cache, "Qwen/Qwen2.5-0.5B")
    (repo / "blobs" / "aaa").write_bytes(b"x" * 100)
    (repo / "blobs" / "bbb").write_bytes(b"y" * 10)
    (repo / "blobs" / "ccc").write_bytes(b"z" * 1)
    _snapshot(repo, "c1", {"model.safetensors": "aaa", "config.json": "bbb"})
    _snapshot(repo, "c2", {"model.safetensors": "aaa", "config.json": "ccc"})
    os.utime(repo / "snapshots" / "c1", (1_000, 1_000))
    (repo / "refs" / "main").write_text("c2\n")
    (repo / "refs" / "pr").mkdir()
    (repo / "refs" / "pr" / "1").write_text("c1")

    other = _repo(cache, "acme/tiny")
    (other / "snapshots" / "c9").mkdir()
    (other / "snapshots" / "c9" / "config.json").write_bytes(b"q" * 7)  # no-symlink cache

    (cache / "datasets--acme--data").mkdir()
    (cache / "version.txt").write_text("1")
    (cache / "models--linked").symlink_to(repo)

    models = scan_models(cache)
    assert [m.repo_id for m in models] == ["Qwen/Qwen2.5-0.5B", "acme/tiny"]
    qwen, tiny = models
    assert qwen.size_bytes == 111  # the shared blob counts once
    assert [(r.commit, r.refs) for r in qwen.revisions] == [("c2", ["main"]), ("c1", ["pr/1"])]
    assert tiny.size_bytes == 7
    assert [(r.commit, r.refs) for r in tiny.revisions] == [("c9", [])]


def test_scan_models_missing_dir(tmp_path: Path) -> None:
    assert scan_models(tmp_path / "absent") == []


def test_scan_models_does_not_follow_blob_symlinks(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.write_bytes(b"o" * 1000)
    repo = _repo(tmp_path / "hub", "acme/tiny")
    (repo / "blobs" / "evil").symlink_to(outside)
    assert scan_models(tmp_path / "hub")[0].size_bytes == 0
