"""Amendment v1.0.5 (ERRATA E-16): historical-audit semantics vs active execution (real records read-only)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

import elliptic_gnn.experiments.cross_version as cv
from elliptic_gnn.experiments import historical_audit as ha

REPO = Path(__file__).resolve().parents[2]
HAS_REAL = (REPO / "configs/authorizations/FAZ7B-MAIN.json").is_file()


def link(changed: tuple[str, ...] = (), *, verified: bool = True, compatible: bool = True) -> dict[str, Any]:
    scope = {c: {"identical": c not in changed} for c in ha.USE_CRITICAL_CATEGORIES}
    return {
        "from": "1.0.3",
        "to": "1.0.4",
        "verified": verified,
        "from_manifest_sha256": "a",
        "to_manifest_sha256": "b",
        "record_body": {"compatible": compatible, "semantic_scope": scope},
    }


def test_compatible_for_use() -> None:
    assert ha.compatible_for_use([link()], {"a": {}}, "a") == []
    assert ha.compatible_for_use([], {"a": {}}, "a") == []  # the current freeze itself
    changed = ha.compatible_for_use([link(("training_objective_optimizer_loop",))], {"a": {}}, "a")
    assert changed and "training_objective_optimizer_loop" in changed[0]
    assert (
        "not a verified compatible link" in ha.compatible_for_use([link(verified=False)], {"a": {}}, "a")[0]
    )
    assert (
        "not a verified compatible link" in ha.compatible_for_use([link(compatible=False)], {"a": {}}, "a")[0]
    )
    assert ha.compatible_for_use([link()], {}, "a") == ["original freeze record missing"]


def _auth(name: str) -> Any:
    raw = json.loads((REPO / "configs/authorizations" / f"{name}.json").read_text(encoding="utf-8"))
    if raw["schema_id"] == "main-campaign-authorization/v1":
        from elliptic_gnn.training.main_authorization import MainCampaignAuthorization

        return MainCampaignAuthorization.model_validate(raw)
    from elliptic_gnn.training.operations_authorization import OperationsAuthorization

    return OperationsAuthorization.model_validate(raw)


def _hist(a: Any, **kw: Any) -> dict[str, Any]:
    fields = {
        "sealed": a.body_hash() == a.authorization_sha256,
        "protocol_freeze_sha256": a.protocol_freeze_sha256,
        "source_fingerprint": a.source_fingerprint,
        "environment_fingerprint": a.environment_fingerprint,
        "compatibility_chain_head_sha256": a.compatibility_chain_head_sha256,
        "revoked": a.revoked,
        "closed_at": a.closed_at,
    } | kw
    return ha.historical_binding(REPO, **fields)


@pytest.mark.skipif(not HAS_REAL, reason="needs the historical FAZ 7B / FAZ 8 authorisations")
@pytest.mark.parametrize("name", ["FAZ7B-MAIN", "FAZ8-GRAPH", "FAZ8-CTRL", "FAZ8-ROB"])
def test_valid_historical_authorizations(name: str) -> None:
    rep = _hist(_auth(name))
    assert rep["passed"], rep
    assert rep["mode"] == "historical" and rep["original_freeze_version"] in ("1.0.3", "1.0.4")


@pytest.mark.skipif(not HAS_REAL, reason="needs the historical FAZ 7B authorisation")
def test_historical_refusals(monkeypatch: pytest.MonkeyPatch) -> None:
    a = _auth("FAZ7B-MAIN")
    assert not _hist(a, protocol_freeze_sha256="0" * 64)["checks"]["original_freeze_present"]
    assert not _hist(a, source_fingerprint="0" * 64)["checks"]["source_matches_original_freeze"]
    assert not _hist(a, environment_fingerprint="0" * 64)["checks"]["environment_matches_original_freeze"]
    assert not _hist(a, compatibility_chain_head_sha256="0" * 64)["checks"]["chain_head_is_verified_link"]
    assert not _hist(a, revoked=False, closed_at=None)["checks"]["revoked_after_completion"]
    assert not _hist(a, sealed=False)["passed"]
    real = cv.compatibility_chain
    monkeypatch.setattr(cv, "compatibility_chain", lambda root, **kw: real(root, **kw) | {"passed": False})
    corrupted = _hist(a)  # a corrupted compatibility link fails the chain
    assert not corrupted["checks"]["original_freeze_in_verified_chain"] and not corrupted["passed"]


@pytest.mark.skipif(not HAS_REAL, reason="needs the historical authorisations")
def test_historical_authorizations_never_execute() -> None:
    """Revoked historical authorisations are refused for new execution before any job body runs."""
    from elliptic_gnn.experiments import main_campaign as mc
    from elliptic_gnn.experiments import phase8_campaign as p8

    def spy(*_: Any, **__: Any) -> Any:
        raise AssertionError("the job body must not be reached")

    main_job = mc.main_specs(REPO, "FAZ7B-MAIN")[0].job.job_id
    _, out = mc.run_main_job(REPO, "FAZ7B-MAIN", main_job, body=spy)
    assert out["status"] == "DENIED" and out["code"] in ("REVOKED", "PROTOCOL_HASH")
    op = p8.phase8_specs(REPO, "FAZ8-CTRL")[1].op_id
    _, out = p8.run_phase8_op(REPO, "FAZ8-CTRL", op, body=spy)
    assert out["status"] == "DENIED" and out["code"] in ("REVOKED", "PROTOCOL_HASH")
    assert datetime.now(tz=UTC) > _auth("FAZ8-CTRL").closed_at


def test_lock_consistent(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    st = {"state": "LOCKED", "campaigns_executed": 0, "campaigns_allowed": 1}
    assert ha.lock_consistent(tmp_path, st)
    assert not ha.lock_consistent(
        tmp_path, st | {"state": "LOCKED_CAMPAIGN_LIMIT_REACHED", "campaigns_executed": 2}
    )
    used = st | {"state": "LOCKED_CAMPAIGN_LIMIT_REACHED", "campaigns_executed": 1}
    monkeypatch.setattr(
        cv, "classify_ledger_attempts", lambda root: {"counts": {"UNAUTHORIZED": 0, "AUTHORIZED_TEST": 5}}
    )
    assert ha.lock_consistent(tmp_path, used)
    monkeypatch.setattr(
        cv, "classify_ledger_attempts", lambda root: {"counts": {"UNAUTHORIZED": 1, "AUTHORIZED_TEST": 5}}
    )
    assert not ha.lock_consistent(tmp_path, used)
    monkeypatch.setattr(
        cv, "classify_ledger_attempts", lambda root: {"counts": {"UNAUTHORIZED": 0, "AUTHORIZED_TEST": 0}}
    )
    assert not ha.lock_consistent(tmp_path, used)  # a used lock without any authorised test attempt
