"""Amendment v1.0.5 acceptance: a synthetic final test campaign through the production runner and the CLI.

The synthetic repository (real Phase 2/3 pipelines on synthetic raw data, steps 1-49) runs a small HPO
campaign
("1.0.1" era), a main campaign ``FAZ7B-MAIN`` over TX, LOCAL and FULL (seed-42 reuses and seed-123 training,
"1.0.3"
era), FAZ 8 graphs and controls ("1.0.4" era; E2-TOPO, RI, SP, uniform), writes the final test plan and is
frozen in
the current "1.0.5" era. The final campaign then uses a synthetic HMAC key outside the repository, a signed
test-access
authorisation and a final-test authorisation: test graphs, E2 test graphs and P1/P2 test perturbations,
clean and
perturbed inference across all seven primary families and the controls on CPU and CUDA, an interruption and a
continuation, aggregation, audit, closure of the authorisation and the lock, historical audits after closure
and the
refusal of a second campaign. Real data, the real ledger, the real lock and real authorisations are never
touched.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from elliptic_gnn.cli.main import EXIT_FAILED, EXIT_OK
from elliptic_gnn.errors import IntegrityError, TestAccessDenied
from tests.integration.test_campaign_synthetic import cli, commit
from tests.integration.test_main_campaign_synthetic import build_chain, next_era
from tests.unit.test_data_phase2 import lic_root, synth_repo  # noqa: F401 - fixtures
from tests.unit.test_graphs_phase3 import graph_repo  # noqa: F401 - fixture

MAIN, TEST = "FAZ7B-MAIN", "SYN-FT"
AUTH_ID = "SYN-FT-A1"


@pytest.fixture
def ft_repo(
    graph_repo: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, Any]:
    import elliptic_gnn.experiments.main_campaign as mc
    import elliptic_gnn.experiments.phase8_campaign as p8
    from elliptic_gnn.infrastructure.test_access import generate_key_file

    root = build_chain(graph_repo, monkeypatch, "1.0.3")
    specs = [s for s in mc.main_specs(root, MAIN) if s.job.seed == 123]
    slots = [s.slot_id for s in mc.reuse_specs(root)]
    mc.create_main_authorization(
        root,
        MAIN,
        approval_statement="SYNTHETIC TEST FIXTURE - main for final test",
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
    commit(root, "main manifests")
    next_era(root, monkeypatch, "1.0.4")
    all8 = p8.phase8_specs(root, "x")
    graph = [s.op_id for s in all8 if s.operation == "graph_build"]
    p8.create_phase8_authorization(
        root,
        "FAZ8-GRAPH",
        approval_statement="SYNTHETIC TEST FIXTURE - E2 graphs",
        approval_reference="s",
        op_ids=graph,
    )
    commit(root, "FAZ8-GRAPH")
    assert p8.run_phase8_op(root, "FAZ8-GRAPH", graph[0])[0] == 0
    p8.close_phase8_authorization(root, "FAZ8-GRAPH")
    commit(root, "close FAZ8-GRAPH")
    ctrl = [s.op_id for s in all8 if s.operation == "train" and s.job.seed == 42]
    p8.create_phase8_authorization(
        root,
        "FAZ8-CTRL",
        approval_statement="SYNTHETIC TEST FIXTURE - controls",
        approval_reference="s",
        op_ids=ctrl,
    )
    commit(root, "FAZ8-CTRL")
    for op in ctrl:
        code, out = p8.run_phase8_op(root, "FAZ8-CTRL", op)
        assert code == 0, out
    p8.write_phase8_manifests(root, "FAZ8-CTRL")
    p8.close_phase8_authorization(root, "FAZ8-CTRL")
    commit(root, "FAZ 8 controls")
    assert (
        cli(root, "final-plan-write", "--allow-incomplete") == EXIT_OK
    )  # synthetic: subset of the 130 slots
    commit(root, "final test plan")
    next_era(root, monkeypatch, "1.0.5")  # binds the final checkpoint manifest and plan
    next_era(root, monkeypatch, "1.0.6")  # v1.0.6: the current era (child processes see the real constants)
    key = tmp_path_factory.mktemp("outside-keys") / "synthetic.key"  # outside the repository
    generate_key_file(key, root)
    return {"root": root, "key": key, "test_auth": root / "artifacts/test_access/authorization.json"}


def chosen_ops(root: Path) -> list[str]:
    from elliptic_gnn.finaltest.plan import final_specs

    specs = final_specs(root, TEST)
    want_clean = {
        ("rf", "TX", 123),
        ("xgb", "TX", 42),
        ("mlp", "TX", 123),
        ("sage", "TX", 42),
        ("dirsage", "TX", 123),
        ("dirsage_g", "TX", 123),
        ("ra_dirsage", "TX", 42),
        ("ra_dirsage", "LOCAL", 123),
        ("dirsage", "FULL", 123),
        ("xgb", "LOCAL", 123),
        ("ri_dirsage_g", "TX", 42),
        ("sp_dirsage", "TX", 42),
        ("dirsage_uniform", "TX", 42),
    }
    ops = [s.op_id for s in specs if s.operation == "test_graph_build"]
    ops += [
        s.op_id
        for s in specs
        if s.experiment_id == "TEST-CLEAN"
        and s.checkpoint_sha256
        and ((s.model_id, s.feature_set, s.seed) in want_clean or s.graph_condition == "p2_max_rewired")
    ]
    want_rob = {
        "TEST-ROB:ra_dirsage:TX:F3:s42:P1-100-s101",
        "TEST-ROB:sp_dirsage:TX:F3:s42:P2-500-s303",
        "TEST-ROB:sage:TX:F3:s123:P2-250-s202",
    }
    ops += [s.op_id for s in specs if s.op_id in want_rob]
    return ops


def _sign(r: dict[str, Any], campaign: str, path: Path | None = None) -> None:
    args = ["final-sign", "--campaign", campaign, "--key", str(r["key"]), "--authorized-by", "synthetic test"]
    if path is not None:
        args += ["--test-authorization", str(path)]
    assert cli(r["root"], *args) == EXIT_OK


@pytest.mark.gpu
def test_synthetic_final_test_campaign(ft_repo: dict[str, Any], capsys: pytest.CaptureFixture[str]) -> None:
    from elliptic_gnn.experiments.cross_version import classify_ledger_attempts, historical_inventory
    from elliptic_gnn.finaltest.campaign import lock_status

    r = ft_repo
    root, key = r["root"], str(r["key"])
    capsys.readouterr()
    assert cli(root, "freeze-verify") == EXIT_OK
    capsys.readouterr()
    assert cli(root, "final-plan-validate", "--json") == EXIT_FAILED  # synthetic: a subset of the 130 slots
    rep = json.loads(capsys.readouterr().out)
    man0 = json.loads(
        (root / "artifacts/manifests/finaltest/final_checkpoint_manifest.json").read_text(encoding="utf-8")
    )
    assert (
        rep["clean_specs"] == len(man0["slots"]) == man0["eligible_slots"] and rep["robustness_specs"] == 540
    )
    assert rep["test_data_access"] == "none" and rep["model_execution"] == "none"
    assert lock_status(root)["state"] == "LOCKED"
    before = historical_inventory(root)
    ops = chosen_ops(root)
    n_clean = sum(o.startswith("TEST-CLEAN") for o in ops)
    assert n_clean >= 15 and len(ops) == 3 + n_clean + 3
    _sign(r, TEST)
    commit(root, "signed test authorisation (git-ignored)")
    assert (
        cli(
            root,
            "final-authorize",
            "--authorization",
            AUTH_ID,
            "--campaign",
            TEST,
            "--ops",
            ",".join(ops),
            "--statement",
            "SYNTHETIC TEST FIXTURE - final test acceptance",
            "--reference",
            "synthetic",
        )
        == EXIT_OK
    )
    commit(root, "final-test authorisation")
    capsys.readouterr()
    assert cli(root, "final-dry-run", "--authorization", AUTH_ID, "--json") == EXIT_OK
    dry = json.loads(capsys.readouterr().out)
    assert dry["lock"] == "LOCKED" and dry["test_inference"] == {
        "WOULD_EXECUTE_AFTER_LOCK_OPEN": len(ops) - 3
    }
    # interrupted campaign: the lock opens, eight operations run, then the operator stops
    assert (
        cli(root, "final-execute", "--authorization", AUTH_ID, "--key", key, "--stop-after", "8") == EXIT_OK
    )
    out = capsys.readouterr().out
    assert out.count('"status": "COMPLETED"') == 8 and "INTERRUPTED" in out, out[-2000:]
    st = lock_status(root)
    assert st["state"] == "OPEN" and st["open_campaign"] == TEST and st["campaigns_executed"] == 1
    # continuation: same campaign identity and plan; only never-attempted operations run
    assert cli(root, "final-execute", "--authorization", AUTH_ID, "--key", key) == EXIT_OK
    out = capsys.readouterr().out
    assert out.count("ALREADY_COMPLETED") == 8 and out.count('"status": "COMPLETED"') == len(ops) - 8, out[
        -2000:
    ]
    assert cli(root, "final-status", "--authorization", AUTH_ID, "--json") == EXIT_OK
    status = json.loads(capsys.readouterr().out)
    assert status["counts"]["test_inference"]["completed"] == len(ops) - 3
    assert status["counts"]["test_graph_build"]["completed"] == 3
    recs = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in (root / "artifacts/finaltest" / TEST / "runs").glob("*/*/run_record.json")
    ]
    inf = [x for x in recs if x["operation"] == "test_inference"]
    assert {(x["model_id"], x["header"]["context"]["device_requested"]) for x in inf} >= {
        ("rf", "cpu"),
        ("xgb", "cpu"),
        ("mlp", "cuda"),
        ("ra_dirsage", "cuda"),
    }
    assert {x["feature_set"] for x in inf} == {"TX", "LOCAL", "FULL"} and {x["seed"] for x in inf} == {
        42,
        123,
    }
    man = json.loads(
        (root / "artifacts/manifests/finaltest/final_checkpoint_manifest.json").read_text(encoding="utf-8")
    )
    by_slot = {s["slot_id"]: s for s in man["slots"]}
    for x in inf:
        slot = by_slot[x["slot_id"]]
        assert x["checkpoint_sha256"] == slot["checkpoint_sha256"]
        assert x["thresholds"]["f1_opt"] == slot["thresholds"]["f1_opt"]  # frozen, never retuned
        assert x["evaluation_period"] == "locked test steps 35-49" and x["training_mode"] is False
        assert set(x["graph"]["active_graph_sha256"]) == {str(t) for t in range(35, 50)}
        assert all(
            k in x["metrics"]["at_threshold"]["f1_opt"] for k in ("tp", "fp", "tn", "fn", "fpr", "mcc")
        )
        if x["graph_condition"] == "p2_max_rewired":
            assert x["graph"]["graph_status"]["e2_manifest_sha256"]
        if x["perturbation"]:
            assert x["graph"]["graph_status"]["condition"]["status"] in (
                "ACHIEVED",
                "PARTIAL",
                "FAILED_REWIRING",
            )
        if x["model_id"] == "sp_dirsage":
            assert x["sp_permutations"]["steps"] == 15
        if x["model_id"] in ("dirsage_g", "ra_dirsage", "ri_dirsage_g", "sp_dirsage"):
            assert x["gates"]["validation"]["passed"]
    graphs = json.loads(
        (root / "artifacts/finaltest" / TEST / "graphs/test_graph_manifest.json").read_text(encoding="utf-8")
    )
    assert graphs["fitted_on_test"] is False and graphs["steps"] == list(range(35, 50))
    # aggregation, audit, closure
    assert cli(root, "final-aggregate", "--authorization", AUTH_ID) == EXIT_OK
    assert cli(root, "final-aggregate", "--authorization", AUTH_ID) == EXIT_FAILED  # write-once
    metrics = json.loads(
        (root / f"artifacts/manifests/finaltest/final_metric_manifest_{AUTH_ID}.json").read_text(
            encoding="utf-8"
        )
    )
    assert metrics["exactly_one_result_per_operation"] is True and len(metrics["rows"]) == len(ops)
    commit(root, "final test manifests")
    capsys.readouterr()
    assert cli(root, "final-audit", "--authorization", AUTH_ID) == EXIT_OK, capsys.readouterr().out
    cls = classify_ledger_attempts(root)["counts"]
    assert cls["AUTHORIZED_TEST"] == len(ops) and cls["UNAUTHORIZED"] == 0 and cls["UNKNOWN"] == 0
    assert cli(root, "final-close", "--authorization", AUTH_ID) == EXIT_OK
    assert (
        cli(root, "final-lock-close", "--campaign", TEST, "--reason", "synthetic campaign complete")
        == EXIT_OK
    )
    assert lock_status(root)["state"] == "LOCKED_CAMPAIGN_LIMIT_REACHED"
    commit(root, "closure")
    # historical audits after closure (E-16 semantics)
    capsys.readouterr()
    for args in (
        ("final-audit", "--authorization", AUTH_ID),
        ("main-audit", "--campaign", MAIN),
        ("phase8-audit", "--campaign", "FAZ8-CTRL"),
        ("campaign-audit", "--campaign", "FAZ7A-HPO"),
    ):
        assert cli(root, *args) == EXIT_OK, (args, capsys.readouterr().out)
    # a second, independent campaign is refused
    second = root / "artifacts/test_access/second.json"
    _sign(r, "SYN-FT-2", second)
    from elliptic_gnn.finaltest.campaign import create_final_authorization, execute_final

    create_final_authorization(
        root,
        "SYN-FT-B1",
        "SYN-FT-2",
        op_ids=ops[:1],
        test_auth=second,
        approval_statement="SYNTHETIC TEST FIXTURE - second campaign",
        approval_reference="s",
    )
    commit(root, "second campaign authorisation")
    from elliptic_gnn.training.campaign_authorization import CampaignAuthorizationError

    with pytest.raises(CampaignAuthorizationError) as refused:
        execute_final(root, "SYN-FT-B1", second, r["key"])
    assert refused.value.code == "LOCK_CLOSED"
    after = historical_inventory(root)
    changed = [k for k, h in before["files"].items() if after["files"].get(k) != h]
    assert changed == [], changed


def _spy(*_: Any, **__: Any) -> Any:
    raise AssertionError("the operation body must not be reached")


@pytest.mark.gpu
def test_synthetic_final_test_negative_paths(
    ft_repo: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    import elliptic_gnn.finaltest.campaign as fc
    from elliptic_gnn.finaltest.data import build_test_graphs, load_test_view
    from elliptic_gnn.training.authorization import TrainingNotAuthorizedError, active_grant

    r = ft_repo
    root, key, ta = r["root"], r["key"], r["test_auth"]
    ops = chosen_ops(root)
    clean_ops = [o for o in ops if o.startswith("TEST-CLEAN")]
    # no signed test authorisation / no final-test authorisation / a historical authorisation
    assert (
        fc.run_final_op(root, AUTH_ID, ops[0], ta, key, body=_spy)[1]["code"] == "NO_CAMPAIGN_AUTHORIZATION"
    )
    assert fc.run_final_op(root, "FAZ8-CTRL", ops[0], ta, key, body=_spy)[1]["code"] == "CAMPAIGN_TYPE"
    with pytest.raises(TestAccessDenied):
        load_test_view(root, None, purpose="no grant")
    with pytest.raises(IntegrityError, match="signed test-access authorisation file missing"):
        fc.create_final_authorization(
            root, AUTH_ID, TEST, op_ids=ops, test_auth=ta, approval_statement="x" * 12, approval_reference="s"
        )
    _sign(r, TEST)
    with pytest.raises(IntegrityError, match="not in the final test plan"):
        fc.create_final_authorization(
            root,
            AUTH_ID,
            TEST,
            op_ids=["TRAIN:x"],
            test_auth=ta,
            approval_statement="x" * 12,
            approval_reference="s",
        )
    fc.create_final_authorization(
        root,
        AUTH_ID,
        TEST,
        op_ids=ops,
        test_auth=ta,
        approval_statement="SYNTHETIC TEST FIXTURE - negatives",
        approval_reference="s",
    )
    commit(root, "final-test authorisation (negatives)")
    # the lock is LOCKED: no operation runs before the campaign is opened
    assert fc.run_final_op(root, AUTH_ID, ops[0], ta, key, body=_spy)[1]["code"] == "LOCK_NOT_OPEN"
    # a replaced signed authorisation file no longer matches the bound hash
    original = ta.read_bytes()
    ta.write_bytes(original + b" ")
    assert (
        fc.run_final_op(root, AUTH_ID, ops[0], ta, key, body=_spy)[1]["code"] == "TEST_ACCESS_AUTHORIZATION"
    )
    ta.write_bytes(original)
    # open the lock, then refuse what must be refused
    fc.open_lock(root, ta, key)
    other = root / "artifacts/test_access/other.json"
    _sign(r, "SYN-OTHER", other)
    fc.create_final_authorization(
        root,
        "SYN-OTHER-A",
        "SYN-OTHER",
        op_ids=ops[:1],
        test_auth=other,
        approval_statement="SYNTHETIC TEST FIXTURE - wrong campaign",
        approval_reference="s",
    )
    commit(root, "wrong-campaign authorisation")
    assert (
        fc.run_final_op(root, "SYN-OTHER-A", ops[0], other, key, body=_spy)[1]["code"] == "CAMPAIGN_IDENTITY"
    )
    with pytest.raises(TestAccessDenied):
        fc.open_lock(root, other, key)  # no second campaign
    # dependencies: inference before the test graphs exist
    assert fc.run_final_op(root, AUTH_ID, clean_ops[0], ta, key, body=_spy)[1]["code"] == "DEPENDENCY"
    # no fitting on test data: scaler fitting and threshold selection are never called
    import elliptic_gnn.evaluation.thresholds as thr
    import elliptic_gnn.graphs.preprocessing as pre
    import elliptic_gnn.graphs.proxies as prox

    def forbidden(*_: Any, **__: Any) -> Any:
        raise AssertionError("fitting on test data")

    for mod, name in ((pre, "fit_feature_scaler"), (prox, "fit_proxy_scaler"), (thr, "select_thresholds")):
        monkeypatch.setattr(mod, name, forbidden)
    for op in ops[:3]:
        code, out = fc.run_final_op(root, AUTH_ID, op, ta, key)
        assert code == 0, out
    code, out = fc.run_final_op(root, AUTH_ID, clean_ops[0], ta, key)
    assert code == 0, out
    extra = [o for o in clean_ops if ":sp_dirsage:" in o][:1] + [
        o for o in ops if o.startswith("TEST-ROB:ra_dirsage")
    ][:1]
    assert len(extra) == 2
    for op in extra:  # SP permutations, gate diagnostics and a perturbed graph, in-process
        code, out = fc.run_final_op(root, AUTH_ID, op, ta, key)
        assert code == 0, out
    monkeypatch.undo()
    dry = fc.final_dry_run(root, AUTH_ID, ta)
    assert (
        dry["lock"] == "OPEN"
        and dry["test_inference"]["WOULD_EXECUTE"] >= 1
        and dry["test_inference"]["DUPLICATE"] == 3
    )
    st = fc.final_status(root, AUTH_ID)
    assert (
        st["counts"]["test_inference"]["completed"] == 3
        and st["counts"]["test_inference"]["never_attempted"] > 0
    )
    rows = fc.aggregate_final(root, AUTH_ID)["rows"]
    assert {r["status"] for r in rows} == {"COMPLETED", "NEVER_ATTEMPTED"}
    assert (
        fc.run_final_op(root, AUTH_ID, clean_ops[0], ta, key, body=_spy)[1]["code"] == "DUPLICATE"
    )  # no duplicate
    with pytest.raises(IntegrityError, match="built once"):
        build_test_graphs(root, TEST, fc.process_grant(root, ta, key))  # test artifacts are never overwritten
    # training is refused under the inference grant
    from elliptic_gnn.finaltest.data import test_fold
    from elliptic_gnn.models.baselines import make_baseline
    from elliptic_gnn.training.campaign_authorization import CampaignGrant

    grant = fc.process_grant(root, ta, key)
    fold, _ = test_fold(
        root, TEST, "TX", with_proxies=False, graph_condition="clean", perturbation=None, grant=grant
    )
    from elliptic_gnn.models.config import config_for

    model = make_baseline(config_for("mlp", in_dim=21, seed=1))
    cg = CampaignGrant(
        "x",
        "inference",
        "F3",
        "TX",
        "mlp",
        1,
        fold.dataset_manifest_sha256,
        fold.graph_artifact_root,
        "a" * 64,
    )
    with active_grant(cg), pytest.raises(TrainingNotAuthorizedError):
        model.fit(fold)
    # corrupted test graph artifact: the body fails, nothing is retried
    gfile = next((root / "artifacts/finaltest" / TEST / "graphs/topology").glob("snapshot_40.npz"))
    gbytes = gfile.read_bytes()
    gfile.write_bytes(gbytes + b"x")
    code, out = fc.run_final_op(root, AUTH_ID, clean_ops[1], ta, key)
    assert code != 0 and out["status"] == "FAILED"
    gfile.write_bytes(gbytes)
    assert fc.run_final_op(root, AUTH_ID, clean_ops[1], ta, key, body=_spy)[1]["code"] == "NOT_RETRIED"
    # corrupted checkpoint: the bound checkpoint hash refuses before any model code
    man = json.loads(
        (root / "artifacts/manifests/finaltest/final_checkpoint_manifest.json").read_text(encoding="utf-8")
    )
    op2 = clean_ops[2]
    slot = next(s for s in man["slots"] if f"TEST-CLEAN:{s['slot_id']}" == op2)
    rec = json.loads((root / slot["run_dir"] / "run_record.json").read_text(encoding="utf-8"))
    ck = root / slot["run_dir"] / rec["checkpoint"]["artifact_file"]
    cbytes = ck.read_bytes()
    ck.write_bytes(cbytes + b"x")
    assert fc.run_final_op(root, AUTH_ID, op2, ta, key, body=_spy)[1]["code"] == "CHECKPOINT"
    ck.write_bytes(cbytes)
    # continuation outside the predecessor's allowlist is refused; an unknown predecessor too
    with pytest.raises(IntegrityError, match=r"allowlist|predecessor"):
        fc.create_final_authorization(
            root,
            "SYN-FT-C1",
            TEST,
            op_ids=["TEST-ROB:dirsage:TX:F3:s42:P1-100-s101"],
            test_auth=ta,
            approval_statement="x" * 12,
            approval_reference="s",
            continuation_of=AUTH_ID,
        )
    # revoked authorisation: closure refuses every further operation
    fc.close_final(root, AUTH_ID)
    commit(root, "closed authorisation")
    assert fc.run_final_op(root, AUTH_ID, clean_ops[3], ta, key, body=_spy)[1]["code"] == "REVOKED"
    # expired authorisation (continuation of the same campaign with an expired window)
    from datetime import UTC, datetime

    fc.create_final_authorization(
        root,
        "SYN-FT-C2",
        TEST,
        op_ids=clean_ops[3:4],
        test_auth=ta,
        approval_statement="SYNTHETIC TEST FIXTURE - expired",
        approval_reference="s",
        continuation_of=AUTH_ID,
        valid_hours=1,
        now=datetime(2020, 1, 1, tzinfo=UTC),
    )
    commit(root, "expired continuation")
    assert fc.run_final_op(root, "SYN-FT-C2", clean_ops[3], ta, key, body=_spy)[1]["code"] == "EXPIRED"
    # the lock closes once and for all
    fc.close_lock(root, TEST, "synthetic negatives complete")
    with pytest.raises(TestAccessDenied):
        fc.process_grant(root, ta, key)
