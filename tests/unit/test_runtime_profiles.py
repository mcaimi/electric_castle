from __future__ import annotations

import shlex
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from electric_castle.config import RuntimeProfile, RuntimeSettings, Settings
from electric_castle.runtime.profiles import probe_profile
from electric_castle.runtime.subprocess import tail_lines

FAKE_VLLM = Path(__file__).parent.parent / "fixtures" / "fake_vllm.py"


def _script(path: Path, body: str) -> Path:
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(0o755)
    return path


def test_probe_reports_version(tmp_path: Path) -> None:
    exe = _script(tmp_path / "vllm", f'exec {shlex.quote(sys.executable)} {FAKE_VLLM} "$@"')
    status = probe_profile("default", RuntimeProfile(vllm_executable=exe))
    assert (status.version, status.error) == ("0.0.0+fake", None)


def test_probe_missing_executable(tmp_path: Path) -> None:
    status = probe_profile("p", RuntimeProfile(vllm_executable=tmp_path / "nope"))
    assert status.error == "executable not found"


def test_probe_failing_executable(tmp_path: Path) -> None:
    exe = _script(tmp_path / "vllm", "echo 'ImportError: no torch' >&2; exit 1")
    status = probe_profile("p", RuntimeProfile(vllm_executable=exe))
    assert status.version is None
    assert status.error == "exit code 1: ImportError: no torch"


def test_profile_rejects_reserved_env() -> None:
    with pytest.raises(ValidationError, match="CUDA_VISIBLE_DEVICES"):
        RuntimeProfile(vllm_executable=Path("/x"), env={"CUDA_VISIBLE_DEVICES": "0"})


def test_profile_names_validated() -> None:
    with pytest.raises(ValidationError, match="invalid profile name"):
        RuntimeSettings(profiles={"bad name": {"vllm_executable": "/x"}})


def test_profiles_from_toml(tmp_path: Path) -> None:
    from electric_castle.config import load_settings

    cfg = tmp_path / "ec.toml"
    cfg.write_text(
        "[runtime.profiles.default]\n"
        'vllm_executable = "~/vllm/bin/vllm"\n'
        'env = { HF_HOME = "/models" }\n'
    )
    settings = load_settings(cfg)
    profile = settings.runtime.profiles["default"]
    assert not str(profile.vllm_executable).startswith("~")
    assert profile.env == {"HF_HOME": "/models"}
    assert Settings(data_dir=tmp_path).instances_dir == tmp_path / "instances"


def test_tail_lines(tmp_path: Path) -> None:
    f = tmp_path / "log"
    f.write_text("".join(f"line {i}\n" for i in range(5000)))
    assert tail_lines(f, 3) == ["line 4997", "line 4998", "line 4999"]
    assert tail_lines(f, 0) == []
    assert len(tail_lines(f, 10_000)) == 5000
    assert tail_lines(tmp_path / "missing", 5) == []
