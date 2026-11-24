"""Errors raised by the controller; the API maps them to HTTP responses."""

from __future__ import annotations

from typing import Any


class ManagerError(Exception):
    code = "error"

    def __init__(self, message: str, *, code: str | None = None, details: Any = None) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code
        self.details = details


class NotFound(ManagerError):
    code = "not_found"


class Conflict(ManagerError):
    code = "conflict"


class InvalidRequest(ManagerError):
    code = "invalid_request"
