"""Structured logging: human-readable console output plus machine-readable JSON lines.

Each JSON record carries ``ts`` (UTC ISO-8601), ``level``, ``component`` (logger name), ``event``,
``message``, and, when bound, ``run_id`` and ``experiment_id``. Extra fields whose names look like
secrets (token, secret, password, key material, signature, authorization, credential) are replaced
by ``"[REDACTED]"``, and ``key=value`` secrets inside messages are masked. File output rotates at a
fixed size (``RotatingFileHandler``).
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import logging.handlers
import re
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

__all__ = [
    "JsonFormatter",
    "RedactingFilter",
    "bind_context",
    "configure_logging",
    "get_logger",
    "log_event",
]

ROOT_LOGGER = "elliptic_gnn"
REDACTED = "[REDACTED]"
_SECRET_KEY = re.compile(
    r"(token|secret|passw(or)?d|signature|authorization|credential|api[_-]?key|private[_-]?key|key_material|hmac)",
    re.IGNORECASE,
)
_SECRET_IN_TEXT = re.compile(
    r"(?i)\b(token|secret|password|passwd|api[_-]?key|signature|hmac)\b(\s*[=:]\s*)(\"[^\"]*\"|'[^']*'|\S+)"
)
_STANDARD_ATTRS = set(vars(logging.LogRecord("x", 0, "x", 0, "x", None, None))) | {"message", "asctime"}

_run_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("run_id", default=None)
_experiment_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("experiment_id", default=None)


def redact_text(text: str) -> str:
    return _SECRET_IN_TEXT.sub(lambda m: f"{m.group(1)}{m.group(2)}{REDACTED}", text)


def redact_value(key: str, value: Any) -> Any:
    if _SECRET_KEY.search(key):
        return REDACTED
    if isinstance(value, dict):
        return {k: redact_value(str(k), v) for k, v in value.items()}
    if isinstance(value, str):
        return redact_text(value)
    return value


class RedactingFilter(logging.Filter):
    """Mask secrets in the message and in extra fields before any handler formats the record."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_text(record.msg)
        if record.args:
            record.args = tuple(redact_text(a) if isinstance(a, str) else a for a in record.args)
        for key in list(vars(record)):
            if key not in _STANDARD_ATTRS:
                setattr(record, key, redact_value(key, getattr(record, key)))
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "component": record.name,
            "event": getattr(record, "event", None),
            "message": record.getMessage(),
            "run_id": getattr(record, "run_id", None) or _run_id.get(),
            "experiment_id": getattr(record, "experiment_id", None) or _experiment_id.get(),
        }
        for key, value in vars(record).items():
            if key not in _STANDARD_ATTRS and key not in payload:
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str, sort_keys=True)


class _ConsoleFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        event = getattr(record, "event", None)
        prefix = f"[{record.levelname}] {record.name}"
        if event:
            prefix += f" {event}"
        return f"{prefix}: {record.getMessage()}"


def configure_logging(
    level: str = "INFO",
    *,
    json_log_path: Path | None = None,
    console: bool = True,
    max_bytes: int = 5_000_000,
    backup_count: int = 3,
) -> logging.Logger:
    """Configure the package logger. Idempotent: existing handlers of the package logger are replaced."""
    logger = logging.getLogger(ROOT_LOGGER)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    logger.setLevel(level)
    logger.propagate = False
    # Filters attached to a logger do not run for records propagated from child loggers, so the
    # redacting filter is attached to every handler instead.
    redactor = RedactingFilter()
    if console:
        stream = logging.StreamHandler()
        stream.setFormatter(_ConsoleFormatter())
        stream.addFilter(redactor)
        logger.addHandler(stream)
    if json_log_path is not None:
        json_log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(
            json_log_path, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8"
        )
        fh.setFormatter(JsonFormatter())
        fh.addFilter(redactor)
        logger.addHandler(fh)
    return logger


def get_logger(component: str) -> logging.Logger:
    return logging.getLogger(f"{ROOT_LOGGER}.{component}")


@contextlib.contextmanager
def bind_context(*, run_id: str | None = None, experiment_id: str | None = None) -> Iterator[None]:
    """Attach run and experiment IDs to every record logged inside the block."""
    tokens = (_run_id.set(run_id), _experiment_id.set(experiment_id))
    try:
        yield
    finally:
        _run_id.reset(tokens[0])
        _experiment_id.reset(tokens[1])


def log_event(
    logger: logging.Logger, event: str, message: str, *, level: int = logging.INFO, **fields: Any
) -> None:
    """Log ``message`` with an ``event`` type and structured fields (secrets are redacted)."""
    logger.log(level, message, extra={"event": event, **fields})
