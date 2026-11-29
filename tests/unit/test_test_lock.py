"""Amendment v1.0.5: single-campaign test lock lifecycle (synthetic keys, registries and manifests only)."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from elliptic_gnn.errors import TestAccessDenied
from elliptic_gnn.infrastructure.test_access import (
    AUTHORIZATION_STATEMENT,
    REQUIRED_PHASE,
    AccessRequest,
    TestAccessGuard,
    assert_test_access,
    generate_key_file,
    load_key,
    sign_authorization,
)

NOW = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)


@pytest.fixture
def env(tmp_path: Path) -> dict[str, Any]:
    repo, outside = tmp_path / "repo", tmp_path / "keys"
    repo.mkdir()
    key_path = outside / "test.key"
    generate_key_file(key_path, repo)
    manifest = repo / "plan.json"
    manifest.write_text(json.dumps({"frozen_config_hashes": ["c" * 64]}), encoding="utf-8")
    guard = TestAccessGuard(repo, repo / "audit.jsonl", repo / "registry.json", clock=lambda: NOW)
    return {"repo": repo, "key": key_path, "manifest": manifest, "guard": guard}


def sign(env: dict[str, Any], campaign: str, name: str, **kw: Any) -> Path:
    body = {
        "campaign_id": campaign,
        "approved_phase": REQUIRED_PHASE,
        "experiment_manifest_sha256": hashlib.sha256(env["manifest"].read_bytes()).hexdigest(),
        "frozen_config_hashes": ["c" * 64],
        "authorized_by": "synthetic",
        "authorized_at": (NOW - timedelta(hours=1)).isoformat(),
        "expires_at": (NOW + timedelta(hours=1)).isoformat(),
        "statement": AUTHORIZATION_STATEMENT,
    } | kw
    path = env["repo"] / name
    path.write_text(json.dumps(sign_authorization(body, load_key(env["key"], env["repo"]))), encoding="utf-8")
    return path


def req(env: dict[str, Any], auth: Path, mode: str = "open") -> AccessRequest:
    return AccessRequest(REQUIRED_PHASE, env["manifest"], ("c" * 64,), auth, env["key"], mode=mode)  # type: ignore[arg-type]


def code(fn: Any) -> str:
    try:
        fn()
    except TestAccessDenied as exc:
        return exc.reason_code
    return "GRANTED"


def test_lifecycle_open_continue_close(env: dict[str, Any]) -> None:
    g: TestAccessGuard = env["guard"]
    assert g.status()["state"] == "LOCKED" and g.status()["campaigns_executed"] == 0
    a = sign(env, "T1", "a.json")
    assert code(lambda: g.request_access(req(env, a, "continue"))) == "CAMPAIGN_NOT_OPEN"
    grant = g.request_access(req(env, a))
    assert_test_access(grant)
    st = g.status()
    assert st["state"] == "OPEN" and st["open_campaign"] == "T1" and st["campaigns_executed"] == 1
    registry = env["repo"] / "registry.json"
    before = registry.read_bytes()
    g2 = g.request_access(req(env, a, "continue"))  # another process of the same campaign
    assert g2.campaign_id == "T1" and g2.grant_id != grant.grant_id and registry.read_bytes() == before
    renewed = sign(env, "T1", "a2.json")  # continuation under a new signed authorisation, same identity
    assert g.request_access(req(env, renewed, "continue")).campaign_id == "T1"
    assert code(lambda: g.request_access(req(env, a))) == "CAMPAIGN_ALREADY_EXECUTED"
    b = sign(env, "T2", "b.json")
    assert code(lambda: g.request_access(req(env, b))) == "CAMPAIGN_LIMIT_REACHED"  # no second campaign
    assert code(lambda: g.request_access(req(env, b, "continue"))) == "CAMPAIGN_NOT_OPEN"
    assert code(lambda: g.request_access(req(env, a, "resume"))) == "WRONG_MODE"
    st = g.close_campaign("T1", "synthetic campaign complete")
    assert st["state"] == "LOCKED_CAMPAIGN_LIMIT_REACHED" and st["campaign_states"] == {"T1": "CLOSED"}
    assert code(lambda: g.request_access(req(env, a, "continue"))) == "CAMPAIGN_CLOSED"
    assert code(lambda: g.close_campaign("T1", "again")) == "CAMPAIGN_NOT_OPEN"
    assert code(lambda: g.request_access(req(env, b))) == "CAMPAIGN_LIMIT_REACHED"
    events = [
        json.loads(line) for line in (env["repo"] / "audit.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert {e.get("outcome") for e in events if e["event"] == "test_access_request"} == {"granted", "denied"}
    assert any(e["event"] == "test_campaign_closed" for e in events)


def test_continuation_requires_same_manifest_and_valid_signature(env: dict[str, Any]) -> None:
    g: TestAccessGuard = env["guard"]
    a = sign(env, "T1", "a.json")
    g.request_access(req(env, a))
    expired = sign(
        env,
        "T1",
        "old.json",
        expires_at=(NOW - timedelta(minutes=1)).isoformat(),
        authorized_at=(NOW - timedelta(hours=2)).isoformat(),
    )
    assert code(lambda: g.request_access(req(env, expired, "continue"))) == "AUTHORIZATION_EXPIRED"
    forged = json.loads(a.read_text(encoding="utf-8"))
    forged["campaign_id"] = "T1X"
    (env["repo"] / "forged.json").write_text(json.dumps(forged), encoding="utf-8")
    assert (
        code(lambda: g.request_access(req(env, env["repo"] / "forged.json", "continue")))
        == "INVALID_SIGNATURE"
    )
    env["manifest"].write_text(json.dumps({"frozen_config_hashes": ["c" * 64], "x": 1}), encoding="utf-8")
    other = sign(env, "T1", "new.json")
    assert code(lambda: g.request_access(req(env, other, "continue"))) == "MANIFEST_MISMATCH"


def test_legacy_record_without_state_cannot_continue(env: dict[str, Any]) -> None:
    g: TestAccessGuard = env["guard"]
    (env["repo"] / "registry.json").write_text(
        json.dumps({"campaigns": [{"campaign_id": "T1", "manifest_sha256": "x"}]}), encoding="utf-8"
    )
    a = sign(env, "T1", "a.json")
    assert g.status()["campaign_states"] == {"T1": "CONSUMED"}
    assert code(lambda: g.request_access(req(env, a, "continue"))) == "CAMPAIGN_CLOSED"
