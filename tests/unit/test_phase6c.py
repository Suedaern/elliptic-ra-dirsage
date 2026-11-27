"""FAZ 6C: final HPO candidates, selection policy, campaign authorisation, provenance, audit isolation,
XGBoost iteration diagnostics, the determinism decision rule and formerly excluded authorisation branches.
Synthetic fixtures only."""

from __future__ import annotations

import subprocess
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from elliptic_gnn.errors import IntegrityError
from elliptic_gnn.experiments import hpo_candidates as hc
from elliptic_gnn.experiments.determinism import DECISION_LIMITS, decide
from elliptic_gnn.experiments.hpo_selection import CandidateResult, select_configuration
from elliptic_gnn.experiments.plan import load_plan
from elliptic_gnn.infrastructure import provenance as pv
from elliptic_gnn.infrastructure.paths import AUDIT_LOG_ENV, AUDIT_REDIRECT_ROOT_ENV, audit_log_path
from elliptic_gnn.training.campaign_authorization import (
    CampaignAuthorizationError,
    CampaignGrant,
    CampaignGuard,
)
from elliptic_gnn.training.freeze_sentinels import NOW, campaign_fixture, fixture_campaign_context

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------- final HPO candidates
def test_final_candidate_lists() -> None:
    c = hc.final_candidate_lists()
    assert c == hc.final_candidate_lists()
    lists = c["lists"]
    assert {k: len(v["candidates"]) for k, v in lists.items()} == {
        "gnn_shared": 6,
        "mlp": 6,
        "rf": 6,
        "xgb": 8,
    }
    assert c["fits"]["total"] == 132 == 18 + 24 + 18 + 72
    for name in ("gnn_shared", "mlp"):
        anchors = [e for e in lists[name]["candidates"] if e["anchor"]]
        assert len(anchors) == 1 and anchors[0]["params"] == hc.ANCHOR
    assert lists["gnn_shared"]["models"] == ["sage", "dirsage", "dirsage_g", "ra_dirsage"]
    gnn = lists["gnn_shared"]["marginal_counts"]
    assert all(set(gnn[k].values()) == {2} for k in ("hidden_dim", "lr", "dropout"))
    assert lists["mlp"]["marginal_counts"]["lr"] == {
        "0.0003": 1,
        "0.001": 3,
        "0.003": 2,
    }  # anchor breaks balance
    rf = lists["rf"]["marginal_counts"]
    assert all(set(v.values()) == {3} for v in rf.values())
    draft = hc.candidate_lists()
    assert [e["params"] for e in lists["xgb"]["candidates"]] == draft["xgb"]
    ids = [e["id"] for v in lists.values() for e in v["candidates"]]
    assert len(ids) == len(set(ids)) == 26
    assert c["replacements"]["gnn_shared"]["replaced_draft_index"] == 5
    assert c["replacements"]["mlp"]["replaced_draft_index"] == 4


def test_candidate_configurations_fix_training_limits() -> None:
    cfg = hc.candidate_config("ra_dirsage", hc.ANCHOR)
    assert (cfg.training.max_epochs, cfg.training.patience, cfg.training.device) == (300, 25, "cuda")
    x = hc.candidate_config("xgb", hc.candidate_lists()["xgb"][0])
    assert (x.n_estimators, x.early_stopping_rounds, x.eval_metric, x.device) == (
        2000,
        50,
        "sklearn_ap",
        "cpu",
    )
    rf = hc.candidate_config("rf", {"max_features": 0.3, "min_samples_leaf": 5, "class_weight": None})
    assert rf.n_estimators == 500
    assert (
        hc.config_for_ref("hpo:sage:4").config_hash() == hc.candidate_config("sage", hc.ANCHOR).config_hash()
    )
    with pytest.raises(ValueError, match="not an HPO reference"):
        hc.config_for_ref("selected:sage")
    plan = load_plan(ROOT)
    refs = {j.config_ref for j in plan.jobs if j.stage == "hpo"}
    assert len(refs) == 44 and all(hc.config_for_ref(r) is not None for r in refs)


def test_candidate_count_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(hc.APPROVED_COUNTS, "rf", 5)
    with pytest.raises(ValueError, match="approved"):
        hc.final_candidate_lists()


def test_replace_nearest_tie_takes_lowest_index() -> None:
    rows = [dict(hc.ANCHOR, hidden_dim=32), dict(hc.ANCHOR, hidden_dim=128)]
    out, idx = hc.replace_nearest_with_anchor(rows)
    assert idx == 0 and out[0] == hc.ANCHOR and out[1] == rows[1]


# ---------------------------------------------------------------- selection policy
def _res(
    model: str,
    cid: str,
    aps: tuple[float | None, float | None, float | None],
    *,
    status: str = "COMPLETED",
    n_params: int | None = None,
    lr: float | None = None,
) -> list[CandidateResult]:
    return [
        CandidateResult(model, cid, f, status if ap is not None else "FAILED", ap, n_params, lr)
        for f, ap in zip(("F1", "F2", "F3"), aps, strict=True)
    ]


def test_selection_equal_weight_mean_and_ties() -> None:
    rows = (
        _res("sage", "GNN-C1", (0.6, 0.6, 0.6), n_params=100, lr=1e-3)
        + _res("sage", "GNN-C2", (0.601, 0.6, 0.6), n_params=50, lr=3e-3)
        + _res("sage", "GNN-C3", (0.5, 0.5, 0.5), n_params=10, lr=1e-3)
    )
    s = select_configuration("sage", rows)
    assert s["status"] == "SELECTED" and s["selected"] == "GNN-C2"  # tie within 0.002 -> fewer parameters
    assert s["tied_candidates"] == ["GNN-C1", "GNN-C2"] and s["tie_break"] is not None
    rows = _res("sage", "GNN-C1", (0.6,) * 3, n_params=50, lr=3e-3) + _res(
        "sage", "GNN-C2", (0.6,) * 3, n_params=50, lr=1e-3
    )
    assert select_configuration("sage", rows)["selected"] == "GNN-C2"  # then the lower learning rate
    rows = _res("rf", "RF-C2", (0.6,) * 3) + _res("rf", "RF-C1", (0.6,) * 3)
    assert select_configuration("rf", rows)["selected"] == "RF-C1"  # then the lower candidate number
    one = select_configuration("rf", _res("rf", "RF-C1", (0.7, 0.5, 0.6)))
    assert one["best_score"] == pytest.approx(0.6) and one["tie_break"] is None


def test_selection_failures() -> None:
    rows = _res("xgb", "XGB-C1", (0.9, 0.9, None)) + _res("xgb", "XGB-C2", (0.5, 0.5, 0.5))
    s = select_configuration("xgb", rows)
    assert s["selected"] == "XGB-C2"
    bad = next(e for e in s["candidates"] if e["candidate_id"] == "XGB-C1")
    assert not bad["eligible"] and bad["score"] is None and "F3: FAILED" in bad["reasons"]
    undefined = [CandidateResult("xgb", "XGB-C1", f, "COMPLETED", float("nan")) for f in ("F1", "F2", "F3")]
    assert select_configuration("xgb", undefined)["status"] == "SELECTION_FAILED"
    missing = _res("xgb", "XGB-C1", (0.5, 0.5, 0.5))[:2]
    assert select_configuration("xgb", missing)["candidates"][0]["reasons"] == ["F3: missing"]
    with pytest.raises(ValueError, match="validation folds"):
        select_configuration("xgb", [CandidateResult("xgb", "XGB-C1", "TEST", "COMPLETED", 0.5)])
    with pytest.raises(ValueError, match="duplicate"):
        select_configuration("xgb", _res("xgb", "XGB-C1", (0.5,) * 3) * 2)


# ---------------------------------------------------------------- campaign authorisation
def _job_and_hash() -> tuple[Any, str]:
    plan = load_plan(ROOT)
    job = next(j for j in plan.jobs if j.stage == "hpo")
    return job, hc.config_for_ref(job.config_ref).config_hash()


def _code(fn: Any) -> str:
    try:
        fn()
    except CampaignAuthorizationError as exc:
        return exc.code
    return "ALLOWED"


def test_campaign_guard_codes() -> None:
    job, h = _job_and_hash()
    auth = campaign_fixture(job, h)
    ctx = fixture_campaign_context()
    g = CampaignGuard(auth, ctx, clock=lambda: NOW)
    grant = g.authorize_job(job, h)
    assert isinstance(grant, CampaignGrant) and grant.allows_fold(
        job.fold, job.feature_set, "d" * 64, "artifacts/graphs/synthetic"
    )
    assert not grant.allows_fold("F9", job.feature_set, "d" * 64, "artifacts/graphs/synthetic")
    g.authorize_request("hpo")
    cases = {
        "NO_CAMPAIGN_AUTHORIZATION": lambda: CampaignGuard(None, ctx).authorize_job(job, h),
        "CLOSED": lambda: CampaignGuard(
            campaign_fixture(job, h, closed_at=NOW), ctx, clock=lambda: NOW
        ).authorize_job(job, h),
        "PLAN_HASH": lambda: CampaignGuard(
            auth, replace(ctx, plan_sha256="0" * 64), clock=lambda: NOW
        ).authorize_job(job, h),
        "DATASET_HASH": lambda: CampaignGuard(
            auth, replace(ctx, dataset_manifest_sha256="0" * 64), clock=lambda: NOW
        ).authorize_job(job, h),
        "GRAPH_HASH": lambda: CampaignGuard(
            auth, replace(ctx, graph_index_sha256="0" * 64), clock=lambda: NOW
        ).authorize_job(job, h),
        "FOLD": lambda: CampaignGuard(
            campaign_fixture(job, h, allowed_folds=["F9"]), ctx, clock=lambda: NOW
        ).authorize_job(job, h),
        "FEATURE_SET": lambda: CampaignGuard(
            campaign_fixture(job, h, allowed_feature_sets=["FULL"]), ctx, clock=lambda: NOW
        ).authorize_job(job, h),
        "MODEL": lambda: CampaignGuard(
            campaign_fixture(job, h, allowed_models=["xx"]), ctx, clock=lambda: NOW
        ).authorize_job(job, h),
        "SEED": lambda: CampaignGuard(
            campaign_fixture(job, h, allowed_seeds=[1]), ctx, clock=lambda: NOW
        ).authorize_job(job, h),
        "INFERENCE_COUNT": lambda: g.authorize_job(replace(job, operation="inference"), h),
        "REUSE_NOT_A_RUN": lambda: CampaignGuard(
            campaign_fixture(job, h, max_inference_evals=1), ctx, clock=lambda: NOW
        ).authorize_job(replace(job, operation="reuse_checkpoint"), h),
        "SCOPE": lambda: g.authorize_request("final_test"),
    }
    assert {k: _code(f) for k, f in cases.items()} == {k: k for k in cases}
    with pytest.raises(CampaignAuthorizationError):
        CampaignGuard(None, ctx).authorize_request("hpo")


def test_campaign_schema_validation() -> None:
    job, h = _job_and_hash()
    with pytest.raises(ValueError, match="scope"):
        campaign_fixture(job, h, approved_phase="FAZ_7B")
    with pytest.raises(ValueError, match="configuration hash"):
        campaign_fixture(job, h, job_config_hashes={})
    with pytest.raises(ValueError, match="duplicate"):
        campaign_fixture(job, h, allowed_job_ids=[job.job_id, job.job_id])
    with pytest.raises(ValueError, match="expiry"):
        campaign_fixture(job, h, expires_at=NOW - timedelta(days=3))
    main = campaign_fixture(job, h, approved_phase="FAZ_8", scope="main_experiment")
    assert main.scope == "main_experiment"


def test_campaign_grant_drives_fold_guard() -> None:
    from elliptic_gnn.models.data import FoldData, make_synthetic_fold
    from elliptic_gnn.training.authorization import (
        TrainingNotAuthorizedError,
        active_grant,
        assert_fold_allowed,
    )

    syn = make_synthetic_fold(seed=1)
    dev = FoldData("F3", "TX", syn.snapshots, "development", "development:x", "d" * 64, "artifacts/graphs/s")
    grant = CampaignGrant("j", "train", "F3", "TX", "rf", 42, "d" * 64, "artifacts/graphs/s", "f" * 64)
    with pytest.raises(TrainingNotAuthorizedError):
        assert_fold_allowed(dev)
    with active_grant(grant):
        assert_fold_allowed(dev)
        assert_fold_allowed(dev, inference=True)
    odd = replace(grant, operation="reuse_checkpoint")
    with active_grant(odd), pytest.raises(TrainingNotAuthorizedError, match="inference"):
        assert_fold_allowed(dev, inference=True)


def test_executor_authorized_branch(monkeypatch: pytest.MonkeyPatch) -> None:
    import elliptic_gnn.experiments.executor as ex

    job, _ = _job_and_hash()
    assert ex._decision(job, None) == (False, "HPO_NOT_AUTHORIZED")
    monkeypatch.setattr(ex, "assert_authorized", lambda request: None)
    assert ex._decision(job, None) == (True, "AUTHORIZED")


# ---------------------------------------------------------------- provenance
def _git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    for d in ("src/pkg", "configs", "docs", "artifacts/manifests"):
        (repo / d).mkdir(parents=True)
    (repo / "src/pkg/a.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "configs/c.yaml").write_text("a: 1\n", encoding="utf-8")
    (repo / "docs/d.md").write_text("doc\n", encoding="utf-8")
    (repo / "artifacts/manifests/test_access_audit.jsonl").write_text("{}\n", encoding="utf-8")
    run = lambda *a: subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True)  # noqa: E731
    run("init", "-q")
    run("-c", "user.email=t@example.invalid", "-c", "user.name=t", "add", "-A")
    run("-c", "user.email=t@example.invalid", "-c", "user.name=t", "commit", "-q", "-m", "init")
    return repo


def test_provenance_blocks_source_and_config_changes(tmp_path: Path) -> None:
    repo = _git_repo(tmp_path)
    clean = pv.require_clean_for_campaign(repo)
    assert clean.git_head and not clean.source_dirty and clean.to_dict()["source_clean"]
    fp = clean.source_fingerprint
    (repo / "artifacts/manifests/test_access_audit.jsonl").write_text("{}\n{}\n", encoding="utf-8")
    (repo / "docs/d.md").write_text("doc 2\n", encoding="utf-8")
    ok = pv.require_clean_for_campaign(repo)  # runtime audit and documentation do not block
    assert ok.runtime_changes == ["artifacts/manifests/test_access_audit.jsonl"] and ok.other_changes == [
        "docs/d.md"
    ]
    (repo / "artifacts/manifests/other.json").write_text("{}", encoding="utf-8")
    with pytest.raises(pv.ProvenanceError, match="unexpected artifact"):
        pv.require_clean_for_campaign(repo)
    (repo / "artifacts/manifests/other.json").unlink()
    (repo / "configs/c.yaml").write_text("a: 2\n", encoding="utf-8")
    with pytest.raises(pv.ProvenanceError, match="configuration"):
        pv.require_clean_for_campaign(repo)
    (repo / "src/pkg/a.py").write_text("x = 2\n", encoding="utf-8")
    with pytest.raises(pv.ProvenanceError, match="source"):
        pv.require_clean_for_campaign(repo)
    assert pv.collect_provenance(repo).source_fingerprint != fp
    subprocess.run(["git", "mv", "docs/d.md", "docs/e.md"], cwd=repo, check=True, capture_output=True)
    assert "docs/e.md" in pv.collect_provenance(repo).other_changes


def test_provenance_without_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_bytes(b"x = 1\r\n")
    (tmp_path / "configs").mkdir()
    monkeypatch.setattr(pv.shutil, "which", lambda name: None)
    prov = pv.collect_provenance(tmp_path)
    assert not prov.git_available and prov.source_fingerprint
    with pytest.raises(pv.ProvenanceError, match="unavailable"):
        pv.require_clean_for_campaign(tmp_path)
    crlf = prov.source_fingerprint
    (tmp_path / "src" / "a.py").write_bytes(b"x = 1\n")
    assert pv.collect_provenance(tmp_path).source_fingerprint == crlf  # line-ending independent


def test_git_failure_is_reported(tmp_path: Path) -> None:
    assert pv._git(tmp_path, "rev-parse", "HEAD") is None  # not a repository


# ---------------------------------------------------------------- audit isolation
def test_audit_log_redirect_only_for_the_redirected_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "audit.jsonl"
    monkeypatch.setenv(AUDIT_LOG_ENV, str(target))
    monkeypatch.setenv(AUDIT_REDIRECT_ROOT_ENV, str(ROOT))
    assert audit_log_path(ROOT, "artifacts/manifests/test_access_audit.jsonl") == target
    assert audit_log_path(tmp_path, "x.jsonl") == tmp_path / "x.jsonl"
    monkeypatch.delenv(AUDIT_LOG_ENV)
    assert audit_log_path(ROOT, "a.jsonl") == ROOT / "a.jsonl"


def test_session_isolation_is_active() -> None:
    import os

    assert os.environ.get(AUDIT_REDIRECT_ROOT_ENV) == str(ROOT)
    assert (
        Path(os.environ[AUDIT_LOG_ENV]).resolve()
        != (ROOT / "artifacts/manifests/test_access_audit.jsonl").resolve()
    )


def test_protected_hash_snapshot_detects_changes(tmp_path: Path) -> None:
    from tests.conftest import protected_hashes

    (tmp_path / "configs").mkdir()
    f = tmp_path / "configs" / "a.yaml"
    f.write_text("a: 1\n", encoding="utf-8")
    before = protected_hashes(tmp_path)
    f.write_text("a: 2\n", encoding="utf-8")
    assert protected_hashes(tmp_path) != before


# ---------------------------------------------------------------- XGBoost iteration diagnostics
def test_xgb_iteration_diagnostics(tmp_path: Path) -> None:
    from elliptic_gnn.models.baselines import make_baseline, xgb_iteration_diagnostics
    from elliptic_gnn.models.config import config_for
    from elliptic_gnn.models.data import make_synthetic_fold
    from elliptic_gnn.training.checkpoints import load_checkpoint, save_checkpoint

    fold = make_synthetic_fold(seed=5, nodes=60)
    model: Any = make_baseline(config_for("xgb", n_estimators=300, early_stopping_rounds=10, n_jobs=1))
    with pytest.raises(IntegrityError):
        xgb_iteration_diagnostics(model, *fold.labeled_xy("val"))
    model.fit(fold)
    meta = save_checkpoint(
        model, tmp_path, "m", feature_set="TX", fold="SYN", synthetic=True, preprocessing_hash="none"
    )
    reloaded, _ = load_checkpoint(meta, expected={"model_id": "xgb"})
    x, y = fold.labeled_xy("val")
    d = xgb_iteration_diagnostics(model, x, y, reloaded)
    assert d["passed"] and d["best_within_boosted_rounds"] and d["exact_ap_consistent"]
    assert d["trees_used"] == d["best_iteration"] + 1 and d["rounds_after_best"] >= 0
    assert d["roundtrip_best_iteration_equal"] and d["roundtrip_predictions_equal"]
    empty: Any = make_baseline(config_for("xgb"))
    with pytest.raises(IntegrityError):
        xgb_iteration_diagnostics(model, x, y, empty)


# ---------------------------------------------------------------- determinism decision rule
def _mode(wall: float, reserved: int, identical: bool, supported: bool = True) -> dict[str, Any]:
    r = {
        "supported": supported,
        "params_identical": identical,
        "max_abs_prediction_diff": 0.0 if identical else 1e-5,
        "median_wall_s": wall,
        "peak_reserved_bytes": reserved,
    }
    return {"results": {"m/h64": r if supported else {"supported": False, "error": "RuntimeError: x"}}}


def test_determinism_decision_rule() -> None:
    base = _mode(1.0, 100, False)
    assert decide(base, _mode(1.1, 100, True))["decision"] == "ENABLE_DETERMINISTIC_MODE"
    assert decide(base, _mode(1.5, 100, True))["decision"] == "USER_REVIEW_REQUIRED"
    big = DECISION_LIMITS["peak_reserved_bytes"] + 1
    assert decide(base, _mode(1.0, big, True))["decision"] == "USER_REVIEW_REQUIRED"
    assert decide(base, _mode(1.0, 100, False))["decision"] == "KEEP_EXISTING_POLICY"
    unsupported = decide(base, _mode(1.0, 100, True, supported=False))
    assert unsupported["decision"] == "KEEP_EXISTING_POLICY" and not unsupported["all_supported"]


def test_seed_reset_in_deterministic_fit_restores_original() -> None:
    import elliptic_gnn.models.baselines as bl
    from elliptic_gnn.experiments.determinism import _fit_deterministic

    class Dummy:
        def fit(self, fold: Any) -> None:
            bl.seed_everything(1)

    original = bl.seed_everything
    import torch

    _fit_deterministic(Dummy(), None)
    assert bl.seed_everything is original and torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(False)
    np.testing.assert_equal(1, 1)


def test_fingerprint_independent_of_commit_state(tmp_path: Path) -> None:
    """ERRATA E-08: an untracked new source file is covered, and committing it does not change the value."""
    repo = _git_repo(tmp_path)
    before = pv.tree_fingerprint(repo, "src")
    (repo / "src/pkg/new_module.py").write_text("y = 2\n", encoding="utf-8")
    untracked = pv.tree_fingerprint(repo, "src")
    assert untracked != before
    run = lambda *a: subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True)  # noqa: E731
    run("-c", "user.email=t@example.invalid", "-c", "user.name=t", "add", "-A")
    run("-c", "user.email=t@example.invalid", "-c", "user.name=t", "commit", "-q", "-m", "add")
    assert pv.tree_fingerprint(repo, "src") == untracked
    (repo / ".gitignore").write_text("src/pkg/ignored.py\n", encoding="utf-8")
    (repo / "src/pkg/ignored.py").write_text("z = 3\n", encoding="utf-8")
    assert pv.tree_fingerprint(repo, "src") == untracked  # git-ignored files are excluded


# ---------------------------------------------------------------- amendment v1.0.1
def test_v2_schema_requires_every_binding() -> None:
    from elliptic_gnn.training.campaign_authorization import V2_REQUIRED

    job, h = _job_and_hash()
    for field in V2_REQUIRED:
        with pytest.raises(ValueError, match="schema v2 requires"):
            campaign_fixture(job, h, **{field: None})
    with pytest.raises(ValueError, match="cover exactly"):
        campaign_fixture(job, h, job_seeds={"other": 42})
    legacy = campaign_fixture(job, h, schema_id="campaign-authorization/v1")
    with pytest.raises(CampaignAuthorizationError) as e:
        CampaignGuard(legacy, fixture_campaign_context(), clock=lambda: NOW).authorize_job(job, h)
    assert e.value.code == "LEGACY_SCHEMA"


def test_freeze_record_comparison() -> None:
    import copy
    import json

    from elliptic_gnn.config.freeze import compare_freeze_records

    old = json.loads(
        (ROOT / "artifacts/manifests/protocol_freeze/protocol_freeze_v1.0.0_r2.json").read_text()
    )
    same = compare_freeze_records(old, copy.deepcopy(old))
    assert same["scientifically_equivalent"] and not same["implementation_only"]["source_fingerprint_changed"]
    changed = copy.deepcopy(old)
    changed["policy_section_hashes"]["hpo_selection"] = "0" * 64
    changed["model_architecture"]["specifications"]["ra_dirsage"]["trainable_parameters_tx_h64"] = 1
    rep = compare_freeze_records(old, changed)
    assert not rep["scientifically_equivalent"]
    assert not rep["policy_sections"]["hpo_selection"] and not rep["semantic"]["model_parameter_counts"]
    removed = copy.deepcopy(old)
    removed["bound_files"].pop("dataset_manifest")
    assert compare_freeze_records(old, removed)["implementation_only"]["removed_bound_files"] == [
        "dataset_manifest"
    ]


def test_ledger_campaign_context_is_append_only(tmp_path: Path) -> None:
    import sqlite3

    from elliptic_gnn.config.schema import Stage
    from elliptic_gnn.infrastructure.ledger import Ledger, RunIdentity

    with Ledger(tmp_path / "l.sqlite") as led:
        a = led.plan(
            RunIdentity(
                experiment_id="HPO-B",
                stage=Stage.HPO,
                model_id="rf",
                feature_set="TX",
                fold="F1",
                seed=42,
                config_hash="c" * 64,
            )
        )
        led.record_context(a.attempt_id, {"campaign_id": "X"})
        ev = led.events(a.attempt_id)
        assert (
            ev[-1]["detail"] == {"campaign_context": {"campaign_id": "X"}}
            and ev[-1]["to_status"] == "PLANNED"
        )
        with pytest.raises(sqlite3.DatabaseError):
            led._conn.execute("UPDATE events SET detail = '{}'")
