"""Amendment v1.0.4 acceptance: a synthetic FAZ 8 campaign through the production runner and the CLI.

The synthetic repository (real Phase 2/3 pipelines on synthetic raw data) runs a small HPO campaign in the
"1.0.1"
era, moves through the "1.0.2" and "1.0.3" eras, runs a TX main campaign ``FAZ7B-MAIN`` (seed-42 reuses and
seed-123
training) in the "1.0.3" era and is then frozen in the current "1.0.4" era, which binds the main manifests.
FAZ 8 then
runs as three separately authorised operations campaigns: the E2-TOPO graph construction (with an infeasible
rewiring
on some snapshots), controlled training (E2-TOPO, RI, SP, uniform) and robustness / cost inference with frozen
thresholds; everything is aggregated, audited and closed. Real Elliptic data, the real ledger and the real
authorisations are never touched; synthetic jobs do not count toward the research budget.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from elliptic_gnn.cli.main import EXIT_FAILED, EXIT_OK
from elliptic_gnn.errors import IntegrityError
from tests.integration.test_campaign_synthetic import cli, commit
from tests.integration.test_main_campaign_synthetic import build_chain, next_era
from tests.unit.test_data_phase2 import lic_root, synth_repo  # noqa: F401 - fixtures
from tests.unit.test_graphs_phase3 import graph_repo  # noqa: F401 - fixture

MAIN = "FAZ7B-MAIN"  # the checkpoint campaign the FAZ_8 kind reads (isolated synthetic repository)
GRAPH, CTRL, ROB = "SYN8-GRAPH", "SYN8-CTRL", "SYN8-ROB"


@pytest.fixture
def p8_repo(graph_repo: Path, monkeypatch: pytest.MonkeyPatch) -> Path:  # noqa: F811
    import elliptic_gnn.experiments.main_campaign as mc

    root = build_chain(graph_repo, monkeypatch, "1.0.3")
    specs = [s for s in mc.main_specs(root, MAIN) if s.job.feature_set == "TX" and s.job.seed == 123]
    slots = [s.slot_id for s in mc.reuse_specs(root)]
    mc.create_main_authorization(
        root,
        MAIN,
        approval_statement="SYNTHETIC TEST FIXTURE - main campaign for FAZ 8",
        approval_reference="s",
        job_ids=[s.job.job_id for s in specs],
        reuse_slot_ids=slots,
    )
    commit(root, "main authorisation")
    for slot in slots:
        assert mc.register_reuse(root, MAIN, slot)[1]["status"] == "REGISTERED"
    for s in specs:
        code, out = mc.run_main_job(root, MAIN, s.job.job_id)
        assert code == 0, out
    mc.write_main_manifests(root, MAIN)
    mc.close_main_authorization(root, MAIN)
    commit(root, "main manifests (TX, seeds 42 and 123)")
    next_era(root, monkeypatch, "1.0.4")
    next_era(root, monkeypatch, "1.0.5")
    next_era(root, monkeypatch, "1.0.6")  # v1.0.6: the current era (child processes see the real constants)
    return root


def ops(root: Path, pred: Any) -> list[str]:
    from elliptic_gnn.experiments.phase8_campaign import phase8_specs

    return [s.op_id for s in phase8_specs(root, "x") if pred(s)]


def _json(capsys: pytest.CaptureFixture[str]) -> Any:
    return json.loads(capsys.readouterr().out)


def _authorize(root: Path, campaign: str, op_ids: list[str]) -> None:
    code = cli(
        root,
        "phase8-authorize",
        "--campaign",
        campaign,
        "--ops",
        ",".join(op_ids),
        "--statement",
        "SYNTHETIC TEST FIXTURE - FAZ 8 acceptance",
        "--reference",
        "synthetic",
    )
    assert code == EXIT_OK
    commit(root, f"authorisation {campaign}")


def _no_swaps_late(monkeypatch: pytest.MonkeyPatch) -> None:
    """Snapshots 30-34 get an infeasible rewiring (no admissible swap within the budget)."""
    import elliptic_gnn.graphs.perturb as perturb

    real = perturb.rewire_edges
    calls = {"n": 0}

    def gen(ei: np.ndarray, n: int, rho: float, rng: Any, **kw: Any) -> Any:
        calls["n"] += 1
        return real(ei, n, rho, rng, attempt_factor=0 if calls["n"] >= 30 else 100)

    monkeypatch.setattr(perturb, "rewire_edges", gen)


ROB_PICK = {
    ("sage", 42, ("P1", 0.1, 101)),
    ("sage", 42, ("P2", 0.5, 303)),
    ("ra_dirsage", 123, ("P1", 0.25, 202)),
    ("dirsage_g", 42, ("P2", 0.25, 202)),
    ("ri_dirsage_g", 42, ("P2", 0.1, 101)),
    ("sp_dirsage", 42, ("P1", 0.5, 101)),
}


@pytest.mark.gpu
def test_synthetic_phase8_end_to_end(
    p8_repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from elliptic_gnn.config.freeze import BOUND_FILES
    from elliptic_gnn.experiments.cross_version import classify_ledger_attempts, historical_inventory
    from elliptic_gnn.experiments.e2_topo import load_e2_manifest
    from elliptic_gnn.graphs.pipeline import GraphPipeline, _pert_path
    from elliptic_gnn.models.data import edge_index_sha256

    root = p8_repo
    capsys.readouterr()
    assert cli(root, "freeze-verify") == EXIT_OK
    capsys.readouterr()
    assert cli(root, "phase8-plan-validate", "--json") in (EXIT_OK, EXIT_FAILED)
    ready = _json(capsys)
    assert (
        ready["graph_builds"],
        ready["training_specs"],
        ready["robustness_specs"],
        ready["cost_specs"],
    ) == (1, 25, 540, 9)
    assert ready["schema_representable"] and ready["unique_destinations"] == 575
    # only the seeds without a synthetic main checkpoint lack a source
    assert ready["problems"] and all(
        "no checkpoint source" in p and ":s42" not in p and ":s123:" not in p for p in ready["problems"]
    )
    before = historical_inventory(root)

    # 1. graph construction (in-process production CLI: snapshots 30-34 infeasible)
    graph = ops(root, lambda s: s.operation == "graph_build")
    _authorize(root, GRAPH, graph)
    _no_swaps_late(monkeypatch)
    capsys.readouterr()
    assert cli(root, "phase8-dry-run", "--campaign", GRAPH, "--json") == EXIT_OK
    assert _json(capsys)["graph_build"] == {"WOULD_EXECUTE": 1}
    assert cli(root, "phase8-run", "--campaign", GRAPH, "--op", graph[0]) == EXIT_OK
    monkeypatch.undo()
    body = load_e2_manifest(root)
    assert body is not None and body["status"] == "COMPLETE"
    late = [r for r in body["snapshots"] if r["snapshot"] >= 30]
    assert all(
        r["status"] == "BELOW_TARGET" and r["achieved_ratio"] == 0.0 for r in late
    )  # reported, not hidden
    assert body["pooled_edge_weighted_achieved_ratio"] < 1.0
    capsys.readouterr()
    assert cli(root, "e2-verify") == EXIT_OK

    # 2. controlled training (child processes)
    ctrl = ops(
        root,
        lambda s: (
            s.operation == "train"
            and (
                (
                    s.job.experiment_id == "E2-TOPO"
                    and (s.job.model_id, s.job.seed) in {("sage", 42), ("dirsage", 123)}
                )
                or (s.job.experiment_id != "E2-TOPO" and s.job.seed == 42)
            )
        ),
    )
    assert len(ctrl) == 5
    _authorize(root, CTRL, ctrl)
    capsys.readouterr()
    assert cli(root, "phase8-execute", "--campaign", CTRL) == EXIT_OK
    out = capsys.readouterr().out
    assert out.count('"status": "COMPLETED"') == 5, out[-3000:]
    recs = {
        r["model_id"] + "/" + r["experiment_id"]: r
        for r in (
            json.loads(p.read_text(encoding="utf-8"))
            for p in (root / "artifacts/campaigns" / CTRL).glob("*/*/run_record.json")
        )
    }
    assert set(recs) == {
        "sage/E2-TOPO",
        "dirsage/E2-TOPO",
        "ri_dirsage_g/E4-REL",
        "sp_dirsage/E4-SP",
        "dirsage_uniform/E-UNI",
    }
    e2rec = recs["sage/E2-TOPO"]
    assert (
        e2rec["graph_variant"] == "p2_max_rewired"
        and e2rec["graph_treatment"]["e2_manifest_sha256"] == body["manifest_sha256"]
    )
    by_step = {str(r["snapshot"]): r["rewired_sha256"] for r in body["snapshots"]}
    assert e2rec["graph_treatment"]["active_graph_sha256"] == by_step
    assert recs["sp_dirsage/E4-SP"]["sp_permutations"]["matches_sp_manifest"] is True
    assert recs["ri_dirsage_g/E4-REL"]["graph_treatment"] is None
    sel = json.loads(
        (root / "artifacts/manifests/hpo/hpo_selection_FAZ7A-HPO.json").read_text(encoding="utf-8")
    )
    ra = sel["models"]["ra_dirsage"]["selected_config"]
    for child in ("ri_dirsage_g", "sp_dirsage"):
        cfg = next(r for r in recs.values() if r["model_id"] == child)["config"]
        assert {k for k in ra if ra[k] != cfg.get(k)} <= {"model_id", "proxy_mode"}
    assert all(r["device_actual"] == "cuda" and r["roundtrip"]["decision"] for r in recs.values())

    # 3. robustness and cost inference with frozen thresholds (child processes)
    rob = ops(
        root,
        lambda s: (
            s.operation == "inference"
            and (
                (s.job.experiment_id == "E5-ROB" and (s.job.model_id, s.job.seed, s.perturbation) in ROB_PICK)
                or (s.job.experiment_id == "S-COST" and s.job.model_id in ("rf", "sp_dirsage"))
            )
        ),
    )
    assert len(rob) == 8
    _authorize(root, ROB, rob)
    capsys.readouterr()
    assert cli(root, "phase8-dry-run", "--campaign", ROB, "--json") == EXIT_OK
    assert _json(capsys)["inference"] == {"WOULD_EXECUTE": 8}
    assert cli(root, "phase8-execute", "--campaign", ROB) == EXIT_OK
    out = capsys.readouterr().out
    assert out.count('"status": "COMPLETED"') == 8, out[-3000:]
    irecs = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in (root / "artifacts/campaigns" / ROB).glob("*/*/run_record.json")
    ]
    thr = json.loads(
        (root / "artifacts/manifests/main" / f"validation_threshold_manifest_{MAIN}.json").read_text(
            encoding="utf-8"
        )
    )
    main_thr = {(t["model_id"], t["seed"]): t for t in thr["slots"]}
    pm = json.loads((root / BOUND_FILES["perturbation_manifest"]).read_text(encoding="utf-8"))
    pipe = GraphPipeline(root)
    for r in irecs:
        assert r["counts_as_training_fit"] is False
        if r["checkpoint_source"] == "main":
            t = main_thr[(r["model_id"], r["seed"])]
            assert (
                r["thresholds"]["f1_opt"] == t["f1_opt"] and r["checkpoint_sha256"] == t["checkpoint_sha256"]
            )
        else:
            assert r["model_id"] in ("ri_dirsage_g", "sp_dirsage")
            ctrl_rec = next(c for c in recs.values() if c["model_id"] == r["model_id"])
            assert r["checkpoint_sha256"] == ctrl_rec["checkpoint"]["sha256"]
            assert r["thresholds"]["f1_opt"] == ctrl_rec["metrics"]["thresholds"]["f1_opt"]
        if r["perturbation"]:
            ptype, level, seed = r["perturbation"]
            cond = r["perturbation_condition"]
            assert cond["frozen_status"] in ("ACHIEVED", "PARTIAL", "FAILED_REWIRING")
            steps = sorted(
                x["step"]
                for x in pm["records"]
                if (x["ptype"], x["level"], x["seed"]) == (ptype, level, seed)
            )
            want = {}
            for t in (
                steps
            ):  # the shared perturbed graphs of the store, verified against the manifest by the adapter
                key = pipe._key(
                    "perturbation",
                    snapshot=t,
                    perturbation_type=ptype,
                    perturbation_level=level,
                    perturbation_seed=seed,
                )
                want[str(t)] = edge_index_sha256(
                    pipe.store.load(_pert_path(ptype, level, seed, t), key)["edge_index"]
                )
            assert r["active_graph_sha256"] == want
            assert (
                r["perturbation_checks"]["passed"] and r["perturbation_checks"]["ptype"] == ptype
            )  # the shared perturbed graphs of the manifest
            if r["model_id"] in ("dirsage_g", "ra_dirsage", "ri_dirsage_g", "sp_dirsage"):
                assert r["gates"]["validation"]
        else:
            assert r["resources"]["inference_benchmark"]

    # 4. aggregation, audits, classification, closure
    for campaign in (GRAPH, CTRL, ROB):
        capsys.readouterr()
        assert cli(root, "phase8-aggregate", "--campaign", campaign, "--json") == EXIT_OK
        agg = _json(capsys)
        assert agg["exactly_one_result_per_operation"] is True
    assert cli(root, "phase8-aggregate", "--campaign", ROB) == EXIT_FAILED  # manifests are never overwritten
    summary = json.loads(
        (root / "artifacts/manifests/phase8" / f"phase8_summary_{ROB}.json").read_text(encoding="utf-8")
    )
    assert summary["summary"]["status_counts"] == {"inference": {"COMPLETED": 8}}
    assert (
        summary["summary"]["robustness_by_seed"]["sage/s42/P1"]["status"] == "INCOMPLETE"
    )  # partial grid only
    ctrl_manifest = json.loads(
        (root / "artifacts/manifests/phase8" / f"controlled_checkpoint_manifest_{CTRL}.json").read_text(
            encoding="utf-8"
        )
    )
    assert len(ctrl_manifest["slots"]) == 5 and all(s["eligible"] for s in ctrl_manifest["slots"])
    commit(root, "FAZ 8 manifests")
    for campaign in (GRAPH, CTRL, ROB):
        capsys.readouterr()
        assert cli(root, "phase8-audit", "--campaign", campaign) == EXIT_OK, capsys.readouterr().out
    capsys.readouterr()
    assert cli(root, "campaign-audit", "--campaign", "FAZ7A-HPO") == EXIT_OK, capsys.readouterr().out
    cls = classify_ledger_attempts(root)["counts"]
    assert cls["AUTHORIZED_OPERATIONS"] == 14 and cls["AUTHORIZED_MAIN"] == 7 and cls["UNAUTHORIZED"] == 0
    for campaign in (GRAPH, CTRL, ROB):
        assert cli(root, "phase8-close", "--campaign", campaign) == EXIT_OK
    capsys.readouterr()
    assert cli(root, "phase8-dry-run", "--campaign", ROB, "--json") == EXIT_OK
    assert _json(capsys)["inference"] == {"REVOKED": 8}
    after = historical_inventory(root)
    changed = [k for k, h in before["files"].items() if after["files"].get(k) != h]
    assert changed == [], (
        changed
    )  # historical HPO and main artifacts untouched; FAZ 8 artifacts are new files


def _spy(*_: Any, **__: Any) -> Any:
    raise AssertionError("the operation body must not be reached")


def _fail(*_: Any, **__: Any) -> Any:
    raise IntegrityError("injected systemic failure (synthetic)")


@pytest.mark.gpu
def test_synthetic_phase8_negative_paths(p8_repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from datetime import UTC, datetime

    import elliptic_gnn.experiments.phase8_campaign as p8
    import elliptic_gnn.graphs.perturb as perturb
    from elliptic_gnn.experiments.e2_topo import verify_e2_graphs

    root = p8_repo
    graph = ops(root, lambda s: s.operation == "graph_build")[0]
    e2_train = ops(root, lambda s: s.operation == "train" and s.job.experiment_id == "E2-TOPO")[0]
    ri = ops(
        root, lambda s: s.operation == "train" and s.job.model_id == "ri_dirsage_g" and s.job.seed == 42
    )[0]
    ri_inf = ops(
        root, lambda s: s.operation == "inference" and s.job.model_id == "ri_dirsage_g" and s.job.seed == 42
    )[0]
    main_inf = ops(
        root,
        lambda s: (
            s.operation == "inference"
            and s.job.model_id == "sage"
            and s.job.seed == 42
            and s.job.experiment_id == "E5-ROB"
        ),
    )[:2]
    # no authorisation; operations of another kind's authorisation
    assert p8.run_phase8_op(root, "SYN8-NONE", graph, body=_spy)[1]["code"] == "NO_CAMPAIGN_AUTHORIZATION"
    assert p8.run_phase8_op(root, MAIN, graph, body=_spy)[1]["code"] == "CAMPAIGN_TYPE"
    # dependencies must exist at authorisation time
    with pytest.raises(IntegrityError, match="dependencies not satisfied"):
        p8.create_phase8_authorization(
            root, "SYN8-E2", approval_statement="x" * 12, approval_reference="s", op_ids=[e2_train]
        )
    with pytest.raises(IntegrityError, match="dependencies not satisfied"):
        p8.create_phase8_authorization(
            root, "SYN8-RI", approval_statement="x" * 12, approval_reference="s", op_ids=[ri_inf]
        )
    # graph construction: generator error -> FAILED, no fallback, never retried
    p8.create_phase8_authorization(
        root,
        GRAPH,
        approval_statement="SYNTHETIC TEST FIXTURE - negatives",
        approval_reference="s",
        op_ids=[graph],
    )
    with pytest.raises(IntegrityError, match="never overwritten"):
        p8.create_phase8_authorization(
            root, GRAPH, approval_statement="x" * 12, approval_reference="s", op_ids=[graph]
        )
    commit(root, "graph authorisation (negatives)")
    assert p8.run_phase8_op(root, GRAPH, e2_train, body=_spy)[1]["code"] == "JOB"
    assert p8.run_phase8_op(root, GRAPH, "not-an-op", body=_spy)[1]["code"] == "JOB"

    def broken(*_: Any, **__: Any) -> Any:
        raise RuntimeError("injected generator error")

    monkeypatch.setattr(perturb, "rewire_edges", broken)
    code, out = p8.run_phase8_op(root, GRAPH, graph)
    monkeypatch.undo()
    assert code != 0 and out["status"] == "FAILED"
    assert not verify_e2_graphs(root)["passed"]
    assert p8.run_phase8_op(root, GRAPH, graph, body=_spy)[1]["code"] == "NOT_RETRIED"
    with pytest.raises(IntegrityError, match="dependencies not satisfied"):
        p8.create_phase8_authorization(
            root, "SYN8-E2", approval_statement="x" * 12, approval_reference="s", op_ids=[e2_train]
        )
    # controlled training: an injected failure is recorded once and never retried
    p8.create_phase8_authorization(
        root,
        CTRL,
        approval_statement="SYNTHETIC TEST FIXTURE - negatives",
        approval_reference="s",
        op_ids=[ri],
    )
    commit(root, "training authorisation (negatives)")
    code, out = p8.run_phase8_op(root, CTRL, ri, body=_fail)
    assert code != 0 and out["status"] == "FAILED"
    assert p8.run_phase8_op(root, CTRL, ri, body=_spy)[1]["code"] == "NOT_RETRIED"
    with pytest.raises(
        IntegrityError, match="dependencies not satisfied"
    ):  # the failed control has no checkpoint
        p8.create_phase8_authorization(
            root, "SYN8-RI", approval_statement="x" * 12, approval_reference="s", op_ids=[ri_inf]
        )
    # inference: expired authorisation, changed checkpoint, changed perturbation manifest
    p8.create_phase8_authorization(
        root,
        "SYN8-OLD",
        approval_statement="SYNTHETIC TEST FIXTURE - expired",
        approval_reference="s",
        op_ids=main_inf[:1],
        valid_hours=1,
        now=datetime(2020, 1, 1, tzinfo=UTC),
    )
    commit(root, "expired authorisation")
    assert p8.run_phase8_op(root, "SYN8-OLD", main_inf[0], body=_spy)[1]["code"] == "EXPIRED"
    p8.create_phase8_authorization(
        root,
        ROB,
        approval_statement="SYNTHETIC TEST FIXTURE - negatives",
        approval_reference="s",
        op_ids=main_inf,
    )
    commit(root, "inference authorisation (negatives)")
    spec = next(s for s in p8.phase8_specs(root, ROB) if s.op_id == main_inf[0])
    src = p8.resolve_checkpoint(root, ROB, spec.checkpoint_ref or "")
    assert src is not None
    ck = src["run_dir"] / src["record"]["checkpoint"]["artifact_file"]
    original = ck.read_bytes()
    ck.write_bytes(original + b"tampered")
    # the live checkpoint no longer verifies: refused by the bound checkpoint hash before any model code
    assert p8.run_phase8_op(root, ROB, main_inf[0], body=_spy)[1]["code"] == "CHECKPOINT"
    ck.write_bytes(original)
    pm = root / "artifacts/manifests/graphs/perturbation_manifest.json"
    pm_bytes = pm.read_bytes()
    pm.write_bytes(pm_bytes + b"\n")
    assert p8.run_phase8_op(root, ROB, main_inf[0], body=_spy)[1]["code"] == "PERTURBATION_MANIFEST"
    pm.write_bytes(pm_bytes)
    guard, *_ = p8.guard_for(root, ROB)
    with pytest.raises(Exception, match="cannot authorise final_test"):
        guard.authorize_request("final_test")
    # a valid inference still runs after the refusals; the audits record the failures as preserved negatives
    code, out = p8.run_phase8_op(root, ROB, main_inf[1])
    assert code == 0, out
    assert p8.audit_phase8(root, CTRL)["checks"]["artifacts_and_provenance"]["passed"]
    st = p8.phase8_status(root, CTRL)
    assert st["counts"]["train"]["failed"] == 1
