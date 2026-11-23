from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from electric_castle.config import ConfigError, Settings, load_settings


def test_defaults() -> None:
    s = Settings()
    assert s.server.port == 8800
    assert s.server.openapi_enabled is True
    assert s.logging.format == "json"
    assert s.database.auto_migrate is True
    assert not str(s.data_dir).startswith("~")


def test_default_database_url_lives_in_data_dir(tmp_path: Path) -> None:
    s = Settings(data_dir=tmp_path)
    assert s.database_url == f"sqlite+aiosqlite:///{tmp_path / 'ec.db'}"


def test_explicit_database_url_wins(tmp_path: Path) -> None:
    s = Settings(data_dir=tmp_path, database={"url": "sqlite+aiosqlite:///:memory:"})
    assert s.database_url == "sqlite+aiosqlite:///:memory:"


def test_toml_file_is_loaded(tmp_path: Path) -> None:
    cfg = tmp_path / "ec.toml"
    cfg.write_text('data_dir = "/srv/ec"\n[server]\nport = 9000\n[logging]\nformat = "console"\n')
    s = load_settings(cfg)
    assert s.server.port == 9000
    assert s.logging.format == "console"
    assert s.data_dir == Path("/srv/ec")


def test_env_overrides_toml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tmp_path / "ec.toml"
    cfg.write_text("[server]\nport = 9000\nhost = '127.0.0.1'\n")
    monkeypatch.setenv("EC_SERVER__PORT", "9100")
    s = load_settings(cfg)
    assert s.server.port == 9100
    assert s.server.host == "127.0.0.1"


def test_config_file_from_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tmp_path / "other.toml"
    cfg.write_text("[server]\nport = 9200\n")
    monkeypatch.setenv("EC_CONFIG_FILE", str(cfg))
    assert load_settings().server.port == 9200


def test_default_file_in_cwd_is_optional() -> None:
    assert load_settings().server.port == 8800


def test_default_file_in_cwd_is_read(tmp_path: Path) -> None:
    (tmp_path / "electric_castle.toml").write_text("[server]\nport = 9300\n")
    assert load_settings().server.port == 9300


def test_missing_explicit_file_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_settings(tmp_path / "missing.toml")


@pytest.mark.parametrize(
    "toml",
    [
        "[server]\nport = 0\n",
        "[logging]\nlevel = 'verbose'\n",
        "unknown_key = 1\n",
        "[server]\nbogus = true\n",
    ],
)
def test_invalid_config_rejected(tmp_path: Path, toml: str) -> None:
    cfg = tmp_path / "bad.toml"
    cfg.write_text(toml)
    with pytest.raises(ValidationError):
        load_settings(cfg)
