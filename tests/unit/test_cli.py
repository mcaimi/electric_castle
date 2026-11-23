from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from electric_castle import __version__
from electric_castle.cli import app
from electric_castle.db import migrate

runner = CliRunner()


def _config(tmp_path: Path) -> Path:
    cfg = tmp_path / "ec.toml"
    cfg.write_text(f'data_dir = "{tmp_path / "data"}"\n[gpu]\nprovider = "fake"\n')
    return cfg


def test_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == __version__


def test_openapi_to_stdout(tmp_path: Path) -> None:
    result = runner.invoke(app, ["-c", str(_config(tmp_path)), "openapi"])
    assert result.exit_code == 0
    assert "/readyz" in json.loads(result.stdout)["paths"]


def test_openapi_to_file(tmp_path: Path) -> None:
    out = tmp_path / "openapi.json"
    result = runner.invoke(app, ["-c", str(_config(tmp_path)), "openapi", "-o", str(out)])
    assert result.exit_code == 0
    assert json.loads(out.read_text())["openapi"].startswith("3.")


def test_db_upgrade_and_current(tmp_path: Path) -> None:
    cfg = str(_config(tmp_path))
    before = runner.invoke(app, ["-c", cfg, "db", "current"])
    assert before.exit_code == 0
    assert "current: <none>" in before.stdout

    up = runner.invoke(app, ["-c", cfg, "db", "upgrade"])
    assert up.exit_code == 0, up.output

    after = runner.invoke(app, ["-c", cfg, "db", "current"])
    assert f"current: {migrate.head_revision()}" in after.stdout


def test_missing_config_file_exits_with_error(tmp_path: Path) -> None:
    result = runner.invoke(app, ["-c", str(tmp_path / "missing.toml"), "version"])
    # `version` does not load settings; a command that does must fail cleanly.
    assert result.exit_code == 0
    result = runner.invoke(app, ["-c", str(tmp_path / "missing.toml"), "db", "current"])
    assert result.exit_code == 2
    assert "configuration file not found" in result.output


def test_gpus_table(tmp_path: Path) -> None:
    result = runner.invoke(app, ["-c", str(_config(tmp_path)), "gpus"])
    assert result.exit_code == 0, result.output
    assert "GPU-fake-0000" in result.stdout
    assert "0.0/80.0" in result.stdout


def test_gpus_json(tmp_path: Path) -> None:
    cfg = tmp_path / "auto.toml"
    cfg.write_text('[gpu]\nprovider = "fake"\n[logging]\nlevel = "debug"\n')
    result = runner.invoke(app, ["-c", str(cfg), "gpus", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)  # logs must stay on stderr
    assert data["vendor"] == "fake"
    assert [g["index"] for g in data["gpus"]] == [0, 1]
    assert data["gpus"][0]["telemetry"]["memory_used_bytes"] == 0


def test_gpus_explicit_vendor_unavailable(tmp_path: Path) -> None:
    cfg = tmp_path / "amd.toml"
    cfg.write_text('[gpu]\nprovider = "amd"\n')
    result = runner.invoke(app, ["-c", str(cfg), "gpus"])
    assert result.exit_code == 1
    assert "amdsmi" in result.output
