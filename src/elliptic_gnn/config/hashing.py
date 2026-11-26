"""Canonical serialisation and SHA-256 hashing of configurations.

The hash of a configuration must not depend on meaningless serialisation details such as
dictionary key order, tuple-versus-list, set iteration order or ``-0.0`` versus ``0.0``. The
canonical form is JSON with sorted keys, no insignificant whitespace, UTF-8, and no NaN/Infinity.

Integers and floats stay distinct (``1`` and ``1.0`` hash differently) because a configuration
that changes a value's type is a different configuration.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from datetime import date, datetime
from enum import Enum
from pathlib import PurePath
from typing import Any

from pydantic import BaseModel

from elliptic_gnn.errors import HashingError

__all__ = ["canonical_json", "canonicalize", "config_hash", "sha256_hex"]


def canonicalize(obj: Any) -> Any:
    """Return a JSON-compatible structure with a single canonical representation."""
    if isinstance(obj, BaseModel):
        return canonicalize(obj.model_dump(mode="json"))
    if obj is None or isinstance(obj, bool | str):
        return obj
    if isinstance(obj, Enum):
        return canonicalize(obj.value)
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise HashingError(f"non-finite float {obj!r} cannot be hashed canonically")
        return 0.0 if obj == 0.0 else obj
    if isinstance(obj, PurePath):
        return obj.as_posix()
    if isinstance(obj, datetime | date):
        return obj.isoformat()
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for key, value in obj.items():
            if not isinstance(key, str):
                raise HashingError(f"mapping key {key!r} is not a string")
            out[key] = canonicalize(value)
        return out
    if isinstance(obj, list | tuple):
        return [canonicalize(v) for v in obj]
    if isinstance(obj, set | frozenset):
        items = [canonicalize(v) for v in obj]
        return sorted(items, key=lambda v: json.dumps(v, sort_keys=True, separators=(",", ":")))
    raise HashingError(f"type {type(obj).__name__} is not canonically serialisable")


def canonical_json(obj: Any) -> str:
    """Serialise ``obj`` to its canonical JSON string."""
    return json.dumps(
        canonicalize(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def sha256_hex(data: bytes | str) -> str:
    """SHA-256 hex digest of bytes, or of a string encoded as UTF-8."""
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def config_hash(obj: Any) -> str:
    """SHA-256 of the canonical JSON form of ``obj``."""
    return sha256_hex(canonical_json(obj))
