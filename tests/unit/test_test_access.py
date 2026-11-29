"""Synthetic tests of the locked-test guard. No real test data exists in Phase 1."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from elliptic_gnn.config.hashing import sha256_hex
from elliptic_gnn.errors import TestAccessDenied
from elliptic_gnn.infrastructure.test_access import (
    AUTHORIZATION_STATEMENT,
    REQUIRED_PHASE,
    AccessRequest,
    TestAccessGrant,
    TestAccessGuard,
    assert_test_access,
    generate_key_file,
    load_key,
    sign_authorization,
)
from tests.conftest import FakeClock

CFG_A, CFG_B, CFG_C = (sha256_hex(x) for x in ("a", "b", "c"))


class Setup:
    def __init__(self, tmp_path: Path, clock: FakeClock) -> None:
        self.repo = tmp_path / "repo"
        self.repo.mkdir()
        self.outside = tmp_path / "outside"
        self.key_path = self.outside / "test_access.key"
        generate_key_file(self.key_path, self.repo)
        self.key = load_key(self.key_path, self.repo)
        self.manifest = self.repo / "frozen_manifest.json"
        self.manifest.write_text(json.dumps({"frozen_config_hashes": [CFG_A, CFG_B], "protocol": "1.0.0"}))
        self.auth_path = self.repo / "artifacts" / "test_access" / "authorization.json"
        self.auth_path.parent.mkdir(parents=True)
        self.audit = self.repo / "artifacts" / "manifests" / "audit.jsonl"
        self.registry = self.repo / "artifacts" / "manifests" / "campaigns.json"
        self.clock = clock
        self.guard = TestAccessGuard(self.repo, self.audit, self.registry, clock=clock)

    def write_auth(self, key: bytes | None = None, **over: Any) -> None:
        unsigned = {
            "campaign_id": "C1",
            "approved_phase": REQUIRED_PHASE,
            "experiment_manifest_sha256": sha256_hex(self.manifest.read_bytes()),
            "frozen_config_hashes": [CFG_B, CFG_A],
            "authorized_by": "project owner",
            "authorized_at": self.clock().isoformat(),
            "expires_at": (self.clock() + timedelta(days=1)).isoformat(),
            "statement": AUTHORIZATION_STATEMENT,
        } | over
        self.auth_path.write_text(json.dumps(sign_authorization(unsigned, key or self.key)))

    def request(self, **over: Any) -> AccessRequest:
        base: dict[str, Any] = {
            "phase": REQUIRED_PHASE,
            "experiment_manifest_path": self.manifest,
            "config_hashes": (CFG_A,),
            "authorization_path": self.auth_path,
            "key_path": self.key_path,
        }
        return AccessRequest(**(base | over))

    def audit_entries(self) -> list[dict[str, Any]]:
        if not self.audit.exists():
            return []
        return [json.loads(line) for line in self.audit.read_text().splitlines()]


@pytest.fixture
def env(tmp_path: Path, clock: FakeClock) -> Setup:
    return Setup(tmp_path, clock)


def denied(env: Setup, code: str, request: AccessRequest | None = None) -> None:
    with pytest.raises(TestAccessDenied) as info:
        env.guard.request_access(request or env.request())
    assert info.value.reason_code == code, str(info.value)
    assert env.audit_entries()[-1]["outcome"] == "denied"
    assert env.audit_entries()[-1]["reason_code"] == code


def test_default_state_is_locked(env: Setup) -> None:
    st = env.guard.status()
    assert st["state"] == "LOCKED" and st["campaigns_executed"] == 0 and st["audit_entries"] == 0


def test_missing_authorization(env: Setup) -> None:
    denied(env, "MISSING_AUTHORIZATION")


def test_malformed_authorization(env: Setup) -> None:
    env.auth_path.write_text("{}")
    denied(env, "MALFORMED_AUTHORIZATION")
    env.auth_path.write_text("not json")
    denied(env, "MALFORMED_AUTHORIZATION")


def test_invalid_signature_other_key(env: Setup) -> None:
    env.write_auth(key=b"x" * 32)
    denied(env, "INVALID_SIGNATURE")


def test_tampered_authorization_content(env: Setup) -> None:
    env.write_auth()
    data = json.loads(env.auth_path.read_text())
    data["frozen_config_hashes"].append(CFG_C)  # add a configuration without re-signing
    env.auth_path.write_text(json.dumps(data))
    denied(env, "INVALID_SIGNATURE")


def test_wrong_phase(env: Setup) -> None:
    env.write_auth()
    denied(env, "WRONG_PHASE", env.request(phase="phase7_development"))


def test_env_var_or_flag_alone_does_not_unlock(env: Setup, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ELLIPTIC_GNN_TEST_UNLOCK", "1")
    monkeypatch.setenv("TEST_ACCESS", "granted")
    denied(env, "MISSING_AUTHORIZATION")


def test_modified_manifest(env: Setup) -> None:
    env.write_auth()
    env.manifest.write_text(json.dumps({"frozen_config_hashes": [CFG_A, CFG_B], "protocol": "1.0.1"}))
    denied(env, "MANIFEST_MISMATCH")


def test_unreadable_manifest(env: Setup) -> None:
    env.write_auth()
    env.manifest.unlink()
    denied(env, "MANIFEST_UNREADABLE")


def test_manifest_config_set_differs(env: Setup) -> None:
    env.manifest.write_text(json.dumps({"frozen_config_hashes": [CFG_A]}))
    env.write_auth()
    denied(env, "CONFIG_SET_MISMATCH")


def test_modified_configuration_hash(env: Setup) -> None:
    env.write_auth()
    denied(env, "CONFIG_HASH_NOT_FROZEN", env.request(config_hashes=(CFG_A, CFG_C)))
    denied(env, "NO_CONFIGURATIONS", env.request(config_hashes=()))


def test_expired_and_statement(env: Setup, clock: FakeClock) -> None:
    env.write_auth(statement="ok go")
    denied(env, "STATEMENT_MISSING")
    env.write_auth()
    clock.advance(2 * 86400)
    denied(env, "AUTHORIZATION_EXPIRED")


def test_key_must_be_outside_repo_and_valid(env: Setup) -> None:
    inside = env.repo / "key.txt"
    with pytest.raises(TestAccessDenied, match="KEY_INSIDE_REPOSITORY"):
        generate_key_file(inside, env.repo)
    inside.write_text("00" * 32)
    env.write_auth()
    denied(env, "KEY_INSIDE_REPOSITORY", env.request(key_path=inside))
    short = env.outside / "short.key"
    short.write_text("00" * 8)
    denied(env, "KEY_UNAVAILABLE", env.request(key_path=short))
    garbage = env.outside / "garbage.key"
    garbage.write_text("zz-not-hex")
    denied(env, "KEY_UNAVAILABLE", env.request(key_path=garbage))
    denied(env, "KEY_UNAVAILABLE", env.request(key_path=env.outside / "absent.key"))
    with pytest.raises(FileExistsError):
        generate_key_file(env.key_path, env.repo)


def test_valid_synthetic_authorization_and_single_campaign(env: Setup) -> None:
    env.write_auth()
    grant = env.guard.request_access(env.request(config_hashes=(CFG_B, CFG_A)))
    assert isinstance(grant, TestAccessGrant) and grant.campaign_id == "C1"
    assert grant.config_hashes == tuple(sorted((CFG_A, CFG_B)))
    assert_test_access(grant, CFG_A)
    with pytest.raises(TestAccessDenied, match="CONFIG_HASH_NOT_GRANTED"):
        assert_test_access(grant, CFG_C)
    st = env.guard.status()
    # v1.0.5 lock lifecycle (ERRATA E-17): the campaign is OPEN until closed; it is consumed (1/1)
    assert st["state"] == "OPEN" and st["campaign_ids"] == ["C1"] and st["campaigns_executed"] == 1
    # duplicate execution of the same campaign
    denied(env, "CAMPAIGN_ALREADY_EXECUTED")
    # a second, differently named campaign hits the limit of one
    env.write_auth(campaign_id="C2")
    denied(env, "CAMPAIGN_LIMIT_REACHED")
    entries = env.audit_entries()
    assert [e["outcome"] for e in entries] == ["granted", "denied", "denied"]
    st = env.guard.close_campaign("C1", "synthetic campaign complete")
    assert st["state"] == "LOCKED_CAMPAIGN_LIMIT_REACHED" and st["campaign_ids"] == ["C1"]
    denied(env, "CAMPAIGN_LIMIT_REACHED")
    raw = env.audit.read_text()
    assert "signature" not in raw and env.key.hex() not in raw


def test_unauthorized_evaluation_without_grant(env: Setup) -> None:
    with pytest.raises(TestAccessDenied, match="UNAUTHORIZED_EVALUATION"):
        assert_test_access(None)
    forged = TestAccessGrant("deadbeef", "C1", CFG_A, (CFG_A,), "2026-01-01T00:00:00+00:00")
    with pytest.raises(TestAccessDenied, match="UNAUTHORIZED_EVALUATION"):
        assert_test_access(forged)


def test_guard_default_clock(env: Setup) -> None:
    guard = TestAccessGuard(env.repo, env.audit, env.registry)  # real UTC clock
    env.write_auth(authorized_at="2020-01-01T00:00:00+00:00", expires_at="2020-01-02T00:00:00+00:00")
    with pytest.raises(TestAccessDenied, match="AUTHORIZATION_EXPIRED"):
        guard.request_access(env.request())


def test_corrupt_registry_fails_closed(env: Setup) -> None:
    env.registry.parent.mkdir(parents=True, exist_ok=True)
    env.registry.write_text(json.dumps({"campaigns": "everything"}))
    env.write_auth()
    with pytest.raises(TestAccessDenied, match="REGISTRY_CORRUPT"):
        env.guard.request_access(env.request())
