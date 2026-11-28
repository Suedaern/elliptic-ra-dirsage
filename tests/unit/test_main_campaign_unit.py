"""Amendment v1.0.3 main campaign: configuration, guard, schema, chain refusals (no real data)."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

import elliptic_gnn.experiments.cross_version as cv
import elliptic_gnn.experiments.main_campaign as mc
from elliptic_gnn.config.hashing import config_hash
from elliptic_gnn.errors import IntegrityError
from elliptic_gnn.training.campaign_authorization import CampaignAuthorizationError
from elliptic_gnn.training.freeze_sentinels import NOW, fixture_main_context, main_fixture
from elliptic_gnn.training.main_authorization import MainCampaignGuard

ROOT = Path(__file__).resolve().parents[2]
SEL = ROOT / "artifacts" / "manifests" / "hpo" / "hpo_selection_FAZ7A-HPO.json"
needs_selection = pytest.mark.skipif(not SEL.is_file(), reason="real selection manifest not present")


@pytest.fixture(scope="module")
def selection() -> dict[str, Any]:
    return json.loads(SEL.read_text(encoding="utf-8"))


@needs_selection
def test_adapt_selected_config_only_feature_dim_and_seed(selection: dict[str, Any]) -> None:
    dims = {"TX": 21, "LOCAL": 93, "FULL": 165}
    for model, entry in selection["models"].items():
        same = mc.adapt_selected_config(model, entry, "TX", 42)
        assert same.config_hash() == entry["selected_configuration_hash"]  # the reuse identity
        for fs, d in dims.items():
            cfg = mc.adapt_selected_config(model, entry, fs, 123)
            dump = cfg.model_dump(mode="json")
            assert dump["seed"] == 123
            if "in_dim" in dump:
                assert dump["in_dim"] == d
            if "feature_set" in dump:
                assert dump["feature_set"] == fs
            changed = {k for k in dump if dump[k] != entry["selected_config"].get(k)}
            assert changed <= mc.ADAPTABLE_FIELDS
    gnn = selection["models"]["ra_dirsage"]["selected_config"]
    assert (gnn["hidden_dim"], gnn["training"]["lr"], gnn["dropout"], gnn["training"]["weight_decay"]) == (
        128,
        0.003,
        0.2,
        0.0,
    )
    assert (gnn["num_layers"], gnn["training"]["max_epochs"], gnn["training"]["patience"]) == (2, 300, 25)


@needs_selection
def test_unauthorised_configuration_changes_rejected(selection: dict[str, Any]) -> None:
    base = selection["models"]["ra_dirsage"]["selected_config"]
    ok = dict(base) | {"in_dim": 93, "feature_set": "LOCAL", "seed": 7}
    mc.verify_adaptation("ra_dirsage", base, ok, "LOCAL")
    for bad, match in (
        (dict(base) | {"hidden_dim": 64}, "hidden_dim"),
        (dict(base) | {"training": dict(base["training"]) | {"lr": 0.001}}, "training"),
        (dict(base) | {"dropout": 0.5}, "dropout"),
        (dict(base) | {"in_dim": 165, "feature_set": "LOCAL"}, "input dimension"),
        (dict(base) | {"in_dim": 93, "feature_set": "FULL"}, "feature set FULL is not LOCAL"),
    ):
        with pytest.raises(IntegrityError, match=match):
            mc.verify_adaptation("ra_dirsage", base, bad, "LOCAL")
    with pytest.raises(IntegrityError, match="feature set"):
        mc.verify_adaptation("ra_dirsage", base, dict(base) | {"in_dim": 93, "feature_set": "TX"}, "LOCAL")
    entry = dict(selection["models"]["rf"])
    with pytest.raises(IntegrityError, match="does not reproduce"):
        mc.adapt_selected_config("rf", entry | {"selected_configuration_hash": "0" * 64}, "TX", 42)
    with pytest.raises(IntegrityError, match="no selected configuration"):
        mc.adapt_selected_config("rf", entry | {"status": "SELECTION_FAILED"}, "TX", 42)


def test_load_selection_refusals(tmp_path: Path) -> None:
    with pytest.raises(IntegrityError, match="missing"):
        mc.load_selection(tmp_path, "FAZ7A-HPO")
    path = mc.selection_path(tmp_path, "FAZ7A-HPO")
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"schema_id": "other"}), encoding="utf-8")
    with pytest.raises(IntegrityError, match="unknown schema"):
        mc.load_selection(tmp_path, "FAZ7A-HPO")
    body = {"schema_id": "hpo-selection/v1", "models": {}}
    body["manifest_sha256"] = config_hash(body)
    path.write_text(json.dumps(body), encoding="utf-8")
    assert mc.load_selection(tmp_path, "FAZ7A-HPO")["models"] == {}
    path.write_text(json.dumps(body | {"models": {"rf": {}}}), encoding="utf-8")
    with pytest.raises(IntegrityError, match="self-hash"):
        mc.load_selection(tmp_path, "FAZ7A-HPO")


@needs_selection
def test_main_specs_and_reuse_specs_resolve_the_frozen_plan() -> None:
    specs = mc.main_specs(ROOT, "FAZ7B-MAIN")
    assert len(specs) == 98
    assert {s.job.experiment_id for s in specs} == {"E1-TX", "E7-FS"}
    assert sum(s.job.feature_set == "TX" for s in specs) == 28
    assert {s.job.seed for s in specs if s.job.feature_set != "TX"} == {42, 123, 2026, 3407, 5678}
    assert 42 not in {s.job.seed for s in specs if s.job.feature_set == "TX"}
    assert len({mc.destination(s) for s in specs}) == 98
    slots = mc.reuse_specs(ROOT)
    assert len(slots) == 7 and {s.seed for s in slots} == {42} and {s.feature_set for s in slots} == {"TX"}
    assert all(s.source_run_dir for s in slots)
    with pytest.raises(IntegrityError, match="not an active main-campaign kind"):
        mc.main_specs(ROOT, "x", "FAZ_7A")


def code(fn: Any) -> str:
    try:
        fn()
    except CampaignAuthorizationError as exc:
        return exc.code
    return "ALLOWED"


@pytest.fixture(scope="module")
def jobs() -> list[Any]:
    from elliptic_gnn.experiments.plan import load_plan

    return [j for j in load_plan(ROOT).jobs if j.experiment_id == "E7-FS" and j.model_id == "rf"][:3]


def g(auth: Any, **ctx: Any) -> MainCampaignGuard:
    return MainCampaignGuard(auth, fixture_main_context(**ctx), clock=lambda: NOW)


def test_main_guard_training(jobs: list[Any]) -> None:
    j, other, _ = jobs
    a = main_fixture([j])
    dest = a.job_destinations[j.job_id]
    deps = frozenset(j.depends_on)
    assert code(lambda: g(a, satisfied_dependencies=deps).authorize_train(j, "c" * 64, dest)) == "ALLOWED"
    cases = {
        "JOB": lambda: g(a, satisfied_dependencies=deps).authorize_train(other, "c" * 64, dest),
        "CONFIG_HASH": lambda: g(a, satisfied_dependencies=deps).authorize_train(j, "f" * 64, dest),
        "DEVICE": lambda: g(a, satisfied_dependencies=deps).authorize_train(
            replace(j, device="cuda"), "c" * 64, dest
        ),
        "JOB_BINDING": lambda: g(a, satisfied_dependencies=deps).authorize_train(
            replace(j, seed=1), "c" * 64, dest
        ),
        "DESTINATION": lambda: g(a, satisfied_dependencies=deps).authorize_train(j, "c" * 64, "elsewhere"),
        "DEPENDENCY": lambda: g(a).authorize_train(j, "c" * 64, dest),
        "DUPLICATE": lambda: g(
            a,
            satisfied_dependencies=deps,
            completed_job_ids=frozenset({j.job_id}),
            attempted_job_ids=frozenset({j.job_id}),
        ).authorize_train(j, "c" * 64, dest),
        "NOT_RETRIED": lambda: g(
            a, satisfied_dependencies=deps, attempted_job_ids=frozenset({j.job_id})
        ).authorize_train(j, "c" * 64, dest),
        "TRAINING_COUNT": lambda: g(a, satisfied_dependencies=deps, consumed_training_runs=1).authorize_train(
            j, "c" * 64, dest
        ),
        "SCOPE": lambda: g(a, satisfied_dependencies=deps).authorize_train(
            replace(j, stage="hpo"), "c" * 64, dest
        ),
    }
    for want, fn in cases.items():
        assert code(fn) == want, want
    assert code(lambda: g(a).authorize_request("final_test")) == "SCOPE"
    assert code(lambda: g(a).authorize_request("main_experiment")) == "ALLOWED"


def test_main_guard_bindings_and_lifecycle(jobs: list[Any]) -> None:
    j = jobs[0]
    a = main_fixture([j])
    for field, want in (
        ("protocol_freeze_sha256", "PROTOCOL_HASH"),
        ("compatibility_chain_head_sha256", "COMPATIBILITY"),
        ("plan_sha256", "PLAN_HASH"),
        ("matrix_sha256", "MATRIX_HASH"),
        ("selection_manifest_sha256", "SELECTION_MANIFEST"),
        ("selection_manifest_file_sha256", "SELECTION_MANIFEST"),
        ("source_fingerprint", "SOURCE_FINGERPRINT"),
        ("environment_fingerprint", "ENVIRONMENT"),
        ("dataset_manifest_sha256", "DATASET_HASH"),
        ("graph_index_sha256", "GRAPH_HASH"),
        ("scaler_manifest_sha256", "SCALER_MANIFEST"),
        ("proxy_scaler_manifest_sha256", "SCALER_MANIFEST"),
    ):
        assert code(lambda f=field: g(a, **{f: "9" * 64}).authorize_request("main_experiment")) == want, field
    assert (
        code(lambda: g(a, selected_config_hashes={"rf": "9" * 64}).authorize_request("main_experiment"))
        == "SELECTED_CONFIG"
    )
    assert (
        code(lambda: MainCampaignGuard(None, fixture_main_context()).authorize_request("x"))
        == "NO_CAMPAIGN_AUTHORIZATION"
    )
    assert (
        code(
            lambda: g(a.model_copy(update={"approval_statement": "edited after sealing"})).authorize_request(
                "main_experiment"
            )
        )
        == "TAMPERED"
    )
    assert code(lambda: g(main_fixture([j], revoked=True)).authorize_request("main_experiment")) == "REVOKED"
    assert code(lambda: g(main_fixture([j], closed_at=NOW)).authorize_request("main_experiment")) == "CLOSED"
    expired = main_fixture([j], issued_at=NOW - timedelta(hours=3), expires_at=NOW - timedelta(hours=1))
    assert code(lambda: g(expired).authorize_request("main_experiment")) == "EXPIRED"
    assert a.issued_hash() == a.authorization_sha256 == main_fixture([j], revoked=True).issued_hash()


def test_main_guard_reuse(jobs: list[Any]) -> None:
    a = main_fixture([jobs[0]], with_reuse=True)
    slot = a.reuse_slots[0].slot_id
    deps = frozenset({"selection:rf"})
    s, grant = g(a, satisfied_dependencies=deps).authorize_reuse(slot)
    assert s.slot_id == slot and grant.operation == "inference" and grant.fold == "F3"
    assert code(lambda: g(a, satisfied_dependencies=deps).authorize_reuse("nope")) == "REUSE_SLOT"
    assert (
        code(
            lambda: g(
                a, satisfied_dependencies=deps, registered_reuse_slots=frozenset({slot})
            ).authorize_reuse(slot)
        )
        == "DUPLICATE_REUSE"
    )
    assert (
        code(
            lambda: g(
                a, satisfied_dependencies=deps, registered_reuse_slots=frozenset({"other"})
            ).authorize_reuse(slot)
        )
        == "REUSE_COUNT"
    )
    assert code(lambda: g(a).authorize_reuse(slot)) == "DEPENDENCY"


def test_main_schema_consistency(jobs: list[Any]) -> None:
    j, k, _ = jobs
    with pytest.raises(ValueError, match="duplicate"):
        main_fixture([j, j])
    with pytest.raises(ValueError, match="max_training_runs"):
        main_fixture([j], max_training_runs=5)
    with pytest.raises(ValueError, match="max_reuse_registrations"):
        main_fixture([j], with_reuse=True, max_reuse_registrations=0)
    with pytest.raises(ValueError, match="cover exactly"):
        main_fixture([j], job_seeds={})
    with pytest.raises(ValueError, match="destinations must be unique"):
        main_fixture([j, k], job_destinations={j.job_id: "d", k.job_id: "d"})
    with pytest.raises(ValueError, match="at least one"):
        main_fixture([], max_training_runs=0)
    with pytest.raises(ValueError, match="unknown validation operation"):
        main_fixture([j], validation_operations=["final_test"])
    with pytest.raises(ValueError, match="selected configuration"):
        main_fixture([j], with_reuse=True, selected_config_hashes={"rf": "1" * 64})
    with pytest.raises(ValueError, match="expiry"):
        main_fixture([j], expires_at=NOW - timedelta(days=5))


def _fake_freeze(root: Path, name: str, sha: str, supersedes: dict[str, Any]) -> None:
    d = root / cv.FREEZE_DIR
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text(
        json.dumps({"manifest_sha256": sha, "supersedes": supersedes, "bound_files": {}}), encoding="utf-8"
    )


def _fake_link(root: Path, name: str, frm: str, to: str) -> None:
    body = {
        "from_version": {"manifest_sha256": frm, "protocol_version": "a"},
        "to_version": {"manifest_sha256": to, "protocol_version": "b"},
    }
    body["record_sha256"] = config_hash(body)
    (root / cv.FREEZE_DIR / name).write_text(json.dumps(body), encoding="utf-8")


def test_compatibility_chain_refusals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import elliptic_gnn.config.freeze as fz

    monkeypatch.setattr(fz, "FREEZE_MANIFEST", cv.FREEZE_DIR / "protocol_freeze_v9.0.3.json")
    monkeypatch.setattr(fz, "PREVIOUS_MANIFEST", "protocol_freeze_v9.0.2.json")
    rep = cv.compatibility_chain(tmp_path)
    assert not rep["passed"] and rep["problems"] == ["current freeze record missing"]
    _fake_freeze(tmp_path, "protocol_freeze_v9.0.1.json", "1" * 64, {})
    _fake_freeze(tmp_path, "protocol_freeze_v9.0.2.json", "2" * 64, {})
    _fake_freeze(tmp_path, "protocol_freeze_v9.0.3.json", "3" * 64, {})
    rep = cv.compatibility_chain(tmp_path)
    assert any("missing compatibility link" in p for p in rep["problems"])
    _fake_link(tmp_path, "compatibility_a.json", "2" * 64, "3" * 64)
    rep = cv.compatibility_chain(tmp_path)  # not committed in git, no amendment: the link does not verify
    assert not rep["passed"] and rep["links"][0]["verified"] is False
    monkeypatch.setattr(cv, "verify_link", lambda root, path, records, head_sha: [])
    _fake_link(tmp_path, "compatibility_b.json", "1" * 64, "2" * 64)
    rep = cv.compatibility_chain(tmp_path)
    assert (
        rep["passed"] and rep["accepted_freezes"] == ["3" * 64, "2" * 64, "1" * 64] and len(rep["links"]) == 2
    )
    _fake_link(tmp_path, "compatibility_c.json", "3" * 64, "1" * 64)  # cycle 3 <- 2 <- 1 <- 3
    rep = cv.compatibility_chain(tmp_path)
    assert "cyclic compatibility chain" in rep["problems"]
    (tmp_path / cv.FREEZE_DIR / "compatibility_c.json").unlink()
    _fake_link(tmp_path, "compatibility_d.json", "1" * 64, "3" * 64)  # two records end at the head
    rep = cv.compatibility_chain(tmp_path)
    assert any("ambiguous chain" in p for p in rep["problems"])
    (tmp_path / cv.FREEZE_DIR / "compatibility_d.json").write_text("{not json", encoding="utf-8")
    rep = cv.compatibility_chain(tmp_path)
    assert any("unreadable" in p for p in rep["problems"])
    assert cv.verify_compatibility(tmp_path)["passed"] is False


def test_verify_link_detects_corruption(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_freeze(tmp_path, "protocol_freeze_v9.0.2.json", "2" * 64, {})
    _fake_link(tmp_path, "compatibility_a.json", "2" * 64, "3" * 64)
    records = cv.freeze_records(tmp_path)
    path = tmp_path / cv.FREEZE_DIR / "compatibility_a.json"
    assert "missing" in cv.verify_link(tmp_path, path, records, head_sha="3" * 64)[0]
    path.write_text(path.read_text(encoding="utf-8").replace('"a"', '"z"'), encoding="utf-8")
    assert "self-hash" in cv.verify_link(tmp_path, path, records, head_sha="3" * 64)[0]
