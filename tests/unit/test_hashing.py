from __future__ import annotations

import enum
import math
from datetime import date, datetime
from pathlib import PurePosixPath, PureWindowsPath

import pytest

from elliptic_gnn.config.hashing import canonical_json, canonicalize, config_hash, sha256_hex
from elliptic_gnn.config.schema import StepRange
from elliptic_gnn.errors import HashingError


class Color(enum.Enum):
    RED = "red"


def test_key_order_does_not_change_hash() -> None:
    a = {"b": 1, "a": {"y": [1, 2], "x": "s"}}
    b = {"a": {"x": "s", "y": [1, 2]}, "b": 1}
    assert config_hash(a) == config_hash(b)
    assert canonical_json(a) == '{"a":{"x":"s","y":[1,2]},"b":1}'


def test_tuple_and_list_are_equivalent_but_order_matters() -> None:
    assert config_hash({"k": (1, 2)}) == config_hash({"k": [1, 2]})
    assert config_hash([1, 2]) != config_hash([2, 1])


def test_sets_are_sorted() -> None:
    assert config_hash({"s": {3, 1, 2}}) == config_hash({"s": [1, 2, 3]})
    assert canonicalize(frozenset({"b", "a"})) == ["a", "b"]


def test_int_and_float_are_distinct_and_negative_zero_normalised() -> None:
    assert config_hash({"x": 1}) != config_hash({"x": 1.0})
    assert config_hash({"x": -0.0}) == config_hash({"x": 0.0})


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_floats_rejected(bad: float) -> None:
    with pytest.raises(HashingError):
        config_hash({"x": bad})


def test_special_types() -> None:
    assert canonicalize(PurePosixPath("a/b")) == "a/b"
    assert canonicalize(PureWindowsPath("a\\b")) == "a/b"
    assert canonicalize(Color.RED) == "red"
    assert canonicalize(date(2026, 1, 2)) == "2026-01-02"
    assert canonicalize(datetime(2026, 1, 2, 3, 4, 5)) == "2026-01-02T03:04:05"
    assert canonicalize(True) is True
    assert canonicalize(None) is None


def test_pydantic_models_hash_like_their_dump() -> None:
    model = StepRange(start=1, end=5)
    assert config_hash(model) == config_hash({"end": 5, "start": 1})


def test_rejects_non_string_keys_and_unknown_types() -> None:
    with pytest.raises(HashingError):
        canonicalize({1: "a"})
    with pytest.raises(HashingError):
        canonicalize(object())


def test_sha256_known_value() -> None:
    assert sha256_hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert sha256_hex(b"abc") == sha256_hex("abc")
