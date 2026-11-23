from __future__ import annotations

import json
import logging

import pytest

from electric_castle.logging import configure_logging


def test_json_logs_from_stdlib_loggers(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("info", "json")
    logging.getLogger("uvicorn.error").info("hello %s", "world", extra={"color_message": "x"})
    line = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert line["event"] == "hello world"
    assert line["level"] == "info"
    assert line["logger"] == "uvicorn.error"
    assert "timestamp" in line
    assert "color_message" not in line


def test_level_filtering(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("warning", "json")
    logging.getLogger("electric_castle.test").info("hidden")
    assert capsys.readouterr().err == ""
