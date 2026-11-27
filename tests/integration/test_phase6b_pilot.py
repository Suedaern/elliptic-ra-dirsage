"""Phase 6B pilot runner: full rehearsal on SYNTHETIC fixtures (no real data, no real authorisation).

A fake "development" artifact source wraps a synthetic fold, so the whole job path (authorisation, preflight,
ledger, adapter in ``pilot`` mode, fit, checkpoint, thresholds, metrics, round trip, gate diagnostics, SP
permutation hashes, perturbation evaluation, audit) runs in a temporary repository copy. Real development
artifacts are never touched; the temporary ledger and authorisation live under ``tmp_path``.
"""

from __future__ import annotations

import json
import shutil
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import pytest

import elliptic_gnn.experiments.pilot_analysis as analysis_mod
import elliptic_gnn.experiments.pilot_audit as audit_mod
import elliptic_gnn.experiments.pilot_runner as pr
import elliptic_gnn.models.pipeline_source as ps_mod
from elliptic_gnn.errors import IntegrityError
from elliptic_gnn.experiments.pilot import load_pilot_plan
from elliptic_gnn.graphs.permutation import permutation_hash, sp_permutation
from elliptic_gnn.graphs.perturb import delete_edges, perturbation_rng, rewire_edges
from elliptic_gnn.infrastructure.ledger import Ledger
from elliptic_gnn.models.adapter import (
    AdapterRequest,
    ExpectedIdentity,
    SyntheticArtifactSource,
    build_fold,
)
from elliptic_gnn.models.data import edge_index_sha256, make_synthetic_fold
from elliptic_gnn.models.proxy_inputs import attach_proxies
from elliptic_gnn.training.authorization import TrainingNotAuthorizedError, active_grant
from elliptic_gnn.training.pilot_authorization import PilotAuthorizationError, PilotGrant, PilotGuard

ROOT = Path(__file__).resolve().parents[2]
DS = "a" * 64
GR = "artifacts/graphs/fake0000"
GI = "c" * 64


def _fold() -> Any:
    from dataclasses import replace

    base = make_synthetic_fold(seed=3, dim=21, feature_set="TX", n_train=6, n_val=3, nodes=60)
    return attach_proxies(replace(base, fold="F3"))


class FakePipe:
    def __init__(self, syn: SyntheticArtifactSource) -> None:
        self.syn = syn
        recs, conds = [], []
        for ptype in ("P1", "P2"):
            ratios = []
            for s in syn.fold.split("val"):
                rng = perturbation_rng(101, ptype, 0.25, s.step)  # type: ignore[arg-type]
                res = (
                    delete_edges(s.edge_index, 0.25, rng)
                    if ptype == "P1"
                    else rewire_edges(s.edge_index, s.n_nodes, 0.25, rng)
                )
                ratios.append(res.achieved)
                recs.append(
                    {
                        "ptype": ptype,
                        "level": 0.25,
                        "seed": 101,
                        "step": s.step,
                        "realised_ratio": res.achieved,
                        "target_reached": True,
                        "edge_hash": edge_index_sha256(res.edge_index),
                    }
                )
            conds.append(
                {
                    "ptype": ptype,
                    "level": 0.25,
                    "seed": 101,
                    "status": "ACHIEVED",
                    "pooled_realised_ratio": float(np.mean(ratios)),
                    "min_realised_ratio": min(ratios),
                    "max_realised_ratio": max(ratios),
                }
            )
        self.manifest = {"records": recs, "conditions": conds}

    def _read(self, name: str) -> dict[str, Any]:
        assert name == "perturbation_manifest.json"
        return self.manifest

    def load_topology(self, step: int) -> Any:
        return self.syn.topology(step)


class FakeDevSource:
    """Synthetic fold presented with development provenance (tests only)."""

    instances: ClassVar[list[FakeDevSource]] = []

    def __init__(self, root: Path, *, purpose: str) -> None:
        fold = _fold()
        self._syn = SyntheticArtifactSource(
            fold,
            provenance="development",
            provenance_id="development:fake",
            dataset_manifest_sha256=DS,
            graph_artifact_root=GR,
        )
        self.provenance = "development"
        self.provenance_id = "development:fake"
        self.dataset_manifest_sha256 = DS
        self.graph_artifact_root = GR
        self.purpose = purpose
        self._proxy_scalers = {("F3", "TX"): {"proxy_scaler_hash": fold.proxy_scaler_hash}}
        self._sp = {
            (42, s.step): {"permutation_sha256": permutation_hash(sp_permutation(42, s.step, s.n_nodes)[0])}
            for s in fold.snapshots
        }
        self.pipe = FakePipe(self._syn)
        self.closed = False
        FakeDevSource.instances.append(self)

    def __getattr__(self, name: str) -> Any:
        if name in (
            "fold_steps",
            "feature_scaler_hash",
            "proxy_scaler",
            "topology",
            "features",
            "proxies",
            "perturbation",
            "sp_permutation",
        ):
            return getattr(self._syn, name)
        raise AttributeError(name)

    def feature_scaler(self, fold: str, fs: str) -> Any:
        fm = json.loads((ROOT / "data" / "manifests" / "feature_mapping.json").read_text(encoding="utf-8"))
        cols = next(f["included_csv_columns"] for f in fm["feature_sets"] if f["name"] == "TX")
        return SimpleNamespace(columns=tuple(cols), train_steps=(1, 6))

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def fake_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    return make_fake_repo(tmp_path, monkeypatch)


def make_fake_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    shutil.copytree(ROOT / "configs", tmp_path / "configs", ignore=shutil.ignore_patterns("authorizations"))
    (tmp_path / "data" / "manifests").mkdir(parents=True)
    shutil.copy(ROOT / "data" / "manifests" / "feature_mapping.json", tmp_path / "data" / "manifests")
    (tmp_path / "data" / "manifests" / "dataset_manifest.json").write_text(
        json.dumps({"manifest_sha256": DS}), encoding="utf-8"
    )
    plan_sha = load_pilot_plan(tmp_path).plan_sha256

    def fake_hashes(root: Path) -> dict[str, str]:
        return {
            "pilot_plan_sha256": plan_sha,
            "dataset_manifest_sha256": DS,
            "graph_artifact_root": GR,
            "graph_index_sha256": GI,
        }

    monkeypatch.setattr(pr, "_hashes", fake_hashes)
    monkeypatch.setattr(audit_mod, "_hashes", fake_hashes)
    monkeypatch.setattr(analysis_mod, "_hashes", fake_hashes)
    monkeypatch.setattr(ps_mod, "PipelineArtifactSource", FakeDevSource)
    return tmp_path


def test_jobs_and_configurations() -> None:
    jobs = pr.pilot_jobs(ROOT)
    pilot = load_pilot_plan(ROOT)
    assert [j.number for j in jobs] == [f"run-{i:02d}" for i in range(1, 11)] + ["eval-1", "eval-2"]
    assert sum(j.job.operation == "train" for j in jobs) == 10
    assert [j.job.perturbation for j in jobs[10:]] == [("P2", 0.25, 101), ("P1", 0.25, 101)]
    cfg = {j.number: pr.job_config(pilot, j) for j in jobs}
    assert cfg["run-07"].config_hash() == cfg["run-10"].config_hash() == cfg["eval-1"].config_hash()
    ids = {j.number: pr.run_identity(j, cfg[j.number].config_hash(), DS) for j in jobs}
    assert ids["run-07"].experiment_id == "PIL" and ids["run-10"].experiment_id == "PIL-REPEAT"
    assert len({i.run_key() for i in ids.values()}) == 12  # the repeat is a distinct run
    rf, xgb, mlp = cfg["run-01"], cfg["run-02"], cfg["run-03"]
    assert (rf.n_estimators, rf.max_features, rf.min_samples_leaf, rf.class_weight) == (500, "sqrt", 1, None)
    assert (xgb.max_depth, xgb.learning_rate, xgb.n_estimators, xgb.early_stopping_rounds) == (
        6,
        0.05,
        2000,
        50,
    )
    assert xgb.scale_pos_weight_policy == "none" and xgb.eval_metric == "sklearn_ap" and xgb.device == "cpu"
    t = mlp.training
    assert (mlp.hidden_dim, mlp.dropout, t.lr, t.weight_decay, t.max_epochs, t.patience) == (
        64,
        0.2,
        1e-3,
        5e-4,
        200,
        20,
    )
    assert all(cfg[f"run-{i:02d}"].training.device == "cuda" for i in range(3, 11))


def test_adapter_pilot_purpose_requires_matching_grant() -> None:
    syn = SyntheticArtifactSource(
        _fold(),
        provenance="development",
        provenance_id="development:fake",
        dataset_manifest_sha256=DS,
        graph_artifact_root=GR,
    )
    exp = ExpectedIdentity(DS, syn.fold.preprocessing_hash, syn.fold.proxy_scaler_hash)
    req = AdapterRequest("F3", "TX", purpose="pilot")
    with pytest.raises(TrainingNotAuthorizedError):
        build_fold(syn, req, exp)
    assert syn.accessed == []  # refused before any artifact access
    grant = PilotGrant("j", "train", "F3", "TX", "rf", 42, DS, GR, "f" * 64)
    with active_grant(replace_grant(grant, fold="F1")), pytest.raises(TrainingNotAuthorizedError):
        build_fold(syn, req, exp)
    with active_grant(grant):
        fold = build_fold(syn, req, exp)
    assert fold.provenance == "development" and fold.fold == "F3"


def replace_grant(g: PilotGrant, **kw: Any) -> PilotGrant:
    from dataclasses import replace

    return replace(g, **kw)


def test_full_rehearsal(fake_repo: Path) -> None:
    root = fake_repo
    jobs = pr.pilot_jobs(root)
    # no authorisation -> denied, nothing recorded
    code, out = pr.run_job(root, "run-01")
    assert code == pr.EXIT_SYSTEMIC and out["code"] == "NO_PILOT_AUTHORIZATION"
    pr.create_authorization(root, "SYNTHETIC TEST FIXTURE - rehearsal only", expected_plan_prefix="")
    with pytest.raises(IntegrityError):
        pr.create_authorization(root, "SYNTHETIC TEST FIXTURE - second", expected_plan_prefix="")
    auth = pr.load_authorization(root)
    assert auth is not None and auth.allowed_job_ids == [j.job.job_id for j in jobs]
    # dependent evaluation before its source run -> integrity failure is avoided by the campaign order
    for number in [f"run-{i:02d}" for i in range(1, 11)] + ["eval-1", "eval-2"]:
        code, out = pr.run_job(root, number)
        assert code == pr.EXIT_COMPLETED, out
    # no retry, budget exhausted
    code, out = pr.run_job(root, "run-01")
    assert code == pr.EXIT_SYSTEMIC and out["code"] == "DUPLICATE"
    summary = pr.summarise_pilot(root)
    assert summary["consumed_training_runs"] == 10 and summary["consumed_inference_evals"] == 2
    recs = {}
    for pj in jobs:
        d = next((root / pr.PILOT_ROOT / pj.slug).iterdir())
        recs[pj.number] = json.loads((d / "run_record.json").read_text(encoding="utf-8"))
    r7, r10 = recs["run-07"], recs["run-10"]
    assert r7["pilot_only"] and r7["gates"]["validation"]["passed"]
    assert r7["gates"]["extras"]["mask_equals_active_graph_availability"]
    assert recs["run-09"]["gates"]["sp_permutation_hashes_equal_manifest"] is True
    assert r7["training"]["initial_parameter_sha256"] == r10["training"]["initial_parameter_sha256"]
    assert recs["run-02"]["extra"]["xgb"]["iteration_diagnostics"]["passed"]
    assert recs["run-01"]["extra"]["rf"]["fitted_trees"] == 500
    rts = [r["roundtrip"] for k, r in recs.items() if k.startswith("run")]
    assert all(rt["max_abs_score_diff"] <= pr.ROUNDTRIP_ATOL for rt in rts)
    assert all(rt["parameters_bitwise_equal"] in (True, None) for rt in rts)
    assert recs["run-01"]["roundtrip"]["max_abs_score_diff"] == 0.0  # CPU tabular models: exact
    assert all(
        r["correctness"]["prediction_alignment"]["node_ids_equal"]
        for k, r in recs.items()
        if k.startswith("run")
    )
    p2, p1 = recs["eval-1"], recs["eval-2"]
    assert p2["graph_checks"]["in_out_degrees_preserved_all_steps"] is True
    assert p1["graph_checks"]["in_out_degrees_preserved_all_steps"] is False
    assert (
        p2["graph_checks"]["proxies_recomputed_on_active_graph"]
        and p2["graph_checks"]["proxy_scaler_reused_training_fit"]
    )
    assert p2["metrics"]["pooled_ap"]["clean"] == pytest.approx(r7["metrics"]["pooled_ap"])
    assert all(p2["alignment"].values()) and p2["gates"]["validation"]["passed"]
    rep = audit_mod.audit_pilot(root)
    failing = {k: v for k, v in rep["checks"].items() if not v["passed"]}
    # the fake repository is not a git repository and has no test-lock registry: only those may differ
    assert set(failing) <= {"restricted_artifacts_gitignored", "final_test_lock"}, failing
    paths = analysis_mod.write_summaries(root)
    det = json.loads(paths["determinism"].read_text(encoding="utf-8"))
    assert (
        det["status"] == "ASSESSED"
        and det["all_identity_checks_equal"]
        and det["initial_parameter_sha256_equal"]
    )
    assert det["outcome"] in ("bitwise identical", "numerically different", "trajectory diverged")
    table = json.loads(paths["table"].read_text(encoding="utf-8"))
    assert len(table) == 10 and all(r["status"] == "COMPLETED" for r in table)
    proj = json.loads(paths["projection"].read_text(encoding="utf-8"))
    assert (
        proj["models_without_pilot_measurement"] == []
        and proj["total_s"]["lower_s"] <= proj["total_s"]["central_s"]
    )
    assert proj["total_s"]["central_s"] <= proj["total_s"]["conservative_s"]
    assert analysis_mod.determinism({})["status"] == "NOT_ASSESSABLE"
    closed = pr.close_authorization(root, "rehearsal complete")
    assert closed.revoked and closed.closed_at is not None
    rep2 = audit_mod.audit_pilot(root)
    assert rep2["checks"]["records_reference_authorization"]["passed"]
    guard = PilotGuard(closed, pr.ledger_context(root, Ledger(root / pr.LEDGER_FILE), jobs))
    with pytest.raises(PilotAuthorizationError) as e:
        guard.authorize_job(jobs[0].job)
    assert e.value.code == "REVOKED"


def test_guard_narrowing_codes(fake_repo: Path) -> None:
    root = fake_repo
    jobs = pr.pilot_jobs(root)
    pr.create_authorization(root, "SYNTHETIC TEST FIXTURE - narrowing", expected_plan_prefix="")
    auth = pr.load_authorization(root)
    assert auth is not None
    with Ledger(root / pr.LEDGER_FILE) as ledger:
        ctx = pr.ledger_context(root, ledger, jobs)
    guard = PilotGuard(auth, ctx)
    from dataclasses import replace

    with pytest.raises(PilotAuthorizationError) as e:
        guard.authorize_job(replace(jobs[0].job, job_id="PIL:rf:TX:F3:s42:other:clean:pilot"))
    assert e.value.code == "JOB"
    with pytest.raises(PilotAuthorizationError) as e:
        guard.authorize_job(replace(jobs[0].job, device="cuda"))
    assert e.value.code == "DEVICE"
    with pytest.raises(PilotAuthorizationError) as e:
        guard.check_config_hash(jobs[0].job, "0" * 64)
    assert e.value.code == "CONFIG_HASH"
    with pytest.raises(PilotAuthorizationError):
        PilotGuard(None, ctx).check_config_hash(jobs[0].job, "0" * 64)
    expired = PilotGuard(auth, ctx, clock=lambda: datetime.now(tz=UTC) + timedelta(days=30))
    with pytest.raises(PilotAuthorizationError) as e:
        expired.authorize_job(jobs[0].job)
    assert e.value.code == "EXPIRED"
    closed = pr.close_authorization(root, "closed without revocation", revoke=False)
    with pytest.raises(PilotAuthorizationError) as e:
        PilotGuard(closed, ctx).authorize_job(jobs[0].job)
    assert e.value.code == "CLOSED"


def test_campaign_timeout_and_dependency(fake_repo: Path) -> None:
    root = fake_repo
    pr.create_authorization(root, "SYNTHETIC TEST FIXTURE - timeout", expected_plan_prefix="")
    sleeper = [sys.executable, "-c", "import time; time.sleep(30)"]
    res = pr.execute_pilot(root, timeout_s=1.0, command=sleeper, log=lambda m: None)
    assert res[0]["status"] == "FAILED_TIMEOUT"
    # run 7 never completed -> the evaluations are skipped, nothing retried
    assert {r["status"] for r in res[10:]} == {"SKIPPED_DEPENDENCY_NOT_COMPLETED"}
    assert not (root / pr.PILOT_ROOT / pr.LOCK_NAME).exists()
    again = pr.execute_pilot(root, timeout_s=1.0, command=sleeper, log=lambda m: None)
    assert again[0]["status"] in ("NOT_RETRIED", "FAILED_TIMEOUT")


def test_preflight_and_lock(tmp_path: Path) -> None:
    jobs = pr.pilot_jobs(ROOT)
    out = pr.preflight(tmp_path, jobs[2], tmp_path / "absent")
    assert out["expected_device"] == "cuda" and "ram_available_bytes" in out
    (tmp_path / "exists").mkdir()
    assert (
        "output directory already exists" in pr.preflight(tmp_path, jobs[0], tmp_path / "exists")["problems"]
    )
    lock = tmp_path / "l" / ".lock"
    with pr._Lock(lock), pytest.raises(IntegrityError):
        pr._Lock(lock).__enter__()
    assert not lock.exists()
    assert pr._clean({"a": float("nan"), "b": (np.int64(2), np.float32(1.5)), "c": np.bool_(True)}) == {
        "a": None,
        "b": [2, 1.5],
        "c": True,
    }
