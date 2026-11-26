"""YAML loading with fail-closed validation.

* Duplicate mapping keys are rejected (plain ``yaml.safe_load`` silently keeps the last one).
* Only the safe YAML subset is accepted.
* Pydantic validation errors are converted into :class:`ConfigError` with a readable message.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ValidationError

from elliptic_gnn.config.protocol import ExperimentMatrixDocument, ProtocolDocument
from elliptic_gnn.config.schema import ResearchConfig
from elliptic_gnn.errors import ConfigError

__all__ = [
    "format_validation_error",
    "load_matrix",
    "load_protocol",
    "load_research_config",
    "load_yaml",
    "validate_model",
]


class _UniqueKeyLoader(yaml.SafeLoader):  # type: ignore[misc]  # PyYAML ships no type stubs
    """SafeLoader that raises on duplicate keys."""


def _construct_mapping(loader: yaml.SafeLoader, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping", node.start_mark, f"duplicate key {key!r}", key_node.start_mark
            )
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)


def load_yaml(path: Path) -> Any:
    """Parse a YAML file. Raises :class:`ConfigError` if missing, unreadable or malformed."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"configuration file not found: {path}")
    try:
        with path.open(encoding="utf-8") as fh:
            return yaml.load(fh, Loader=_UniqueKeyLoader)  # noqa: S506 - SafeLoader subclass
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: invalid YAML: {exc}") from exc


def format_validation_error(exc: ValidationError) -> str:
    lines = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err["loc"]) or "<root>"
        lines.append(f"  - {loc}: {err['msg']}")
    return "\n".join(lines)


def validate_model[M: BaseModel](
    model: type[M], data: Any, source: str, context: dict[str, Any] | None = None
) -> M:
    if not isinstance(data, dict):
        raise ConfigError(f"{source}: top level must be a mapping")
    try:
        return model.model_validate(data, context=context)
    except ValidationError as exc:
        raise ConfigError(f"{source}: validation failed\n{format_validation_error(exc)}") from exc


def load_research_config(path: Path) -> ResearchConfig:
    return validate_model(ResearchConfig, load_yaml(path), str(path))


def load_protocol(path: Path) -> ProtocolDocument:
    return validate_model(ProtocolDocument, load_yaml(path), str(path))


def load_matrix(path: Path) -> ExperimentMatrixDocument:
    return validate_model(ExperimentMatrixDocument, load_yaml(path), str(path))
