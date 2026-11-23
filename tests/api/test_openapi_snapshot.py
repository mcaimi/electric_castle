"""Guards the public API contract. Regenerate with ``UPDATE_SNAPSHOTS=1 uv run pytest``."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from electric_castle.api.app import create_app
from electric_castle.config import Settings

SNAPSHOT = Path(__file__).parent / "openapi_snapshot.json"


def _normalized(schema: dict[str, Any]) -> dict[str, Any]:
    schema = json.loads(json.dumps(schema))
    schema["info"].pop("version", None)
    return schema


def test_openapi_matches_snapshot(tmp_path: Path) -> None:
    schema = _normalized(create_app(Settings(data_dir=tmp_path)).openapi())
    if os.environ.get("UPDATE_SNAPSHOTS") == "1" or not SNAPSHOT.exists():
        SNAPSHOT.write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n")
    expected = json.loads(SNAPSHOT.read_text())
    assert schema == expected, "OpenAPI schema changed; regenerate the snapshot if intended"
