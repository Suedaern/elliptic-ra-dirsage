from __future__ import annotations

from pathlib import Path

import pytest

from elliptic_gnn.config.loader import load_protocol, load_research_config, load_yaml, validate_model
from elliptic_gnn.config.schema import StepRange
from elliptic_gnn.errors import ConfigError


def test_duplicate_keys_rejected(tmp_path: Path) -> None:
    p = tmp_path / "dup.yaml"
    p.write_text("a: 1\nb: 2\na: 3\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="duplicate key"):
        load_yaml(p)


def test_nested_duplicate_keys_rejected(tmp_path: Path) -> None:
    p = tmp_path / "dup.yaml"
    p.write_text("outer:\n  x: 1\n  x: 2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="duplicate key"):
        load_yaml(p)


def test_missing_and_malformed(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_yaml(tmp_path / "nope.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("a: [1, 2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_yaml(bad)


def test_unsafe_tags_rejected(tmp_path: Path) -> None:
    p = tmp_path / "unsafe.yaml"
    p.write_text("x: !!python/object/apply:os.system ['echo hi']\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_yaml(p)


def test_validate_model_messages() -> None:
    with pytest.raises(ConfigError, match="top level must be a mapping"):
        validate_model(StepRange, [1, 2], "src")
    with pytest.raises(ConfigError, match=r"start.*\n|validation failed"):
        validate_model(StepRange, {"start": 9, "end": 1}, "src")


def test_load_wrappers_report_validation_errors(tmp_path: Path, repo_root: Path) -> None:
    cfg = load_research_config(repo_root / "configs/project.yaml")
    assert cfg.project.phase == 1
    bad = tmp_path / "p.yaml"
    bad.write_text("status: DRAFT\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="validation failed"):
        load_protocol(bad)
