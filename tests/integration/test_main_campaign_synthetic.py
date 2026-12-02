"""Amendment v1.0.3 acceptance: a synthetic main-development campaign through the production runner and the
CLI.

The synthetic repository (real Phase 2/3 pipelines on synthetic raw data; TX 21, LOCAL 93, FULL 165
features) runs a
small HPO campaign in the "1.0.1" era (one candidate per model, all seven models, F1-F3), writes its selection
manifest, then moves through the "1.0.2" and "1.0.3" eras with a compatibility record per transition. The main
campaign then resolves the selected configurations, registers the seed-42 F3 reuses from the 1.0.1 era
through the
two-link chain, trains new TX/LOCAL/FULL jobs (RF/XGBoost on CPU, neural models on CUDA), aggregates every
slot and is
audited and closed. Real Elliptic data, the real ledger and the real authorisations are never touched;
synthetic jobs
do not count toward the research budget.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from elliptic_gnn.cli.main import EXIT_FAILED, EXIT_OK
from elliptic_gnn.errors import IntegrityError
from elliptic_gnn.experiments import campaign_runner as cr
from tests.integration.synthetic_eras import era
from tests.integration.test_campaign_synthetic import REPO, cli, commit, git
from tests.unit.test_data_phase2 import lic_root, synth_repo  # noqa: F401 - fixtures
from tests.unit.test_graphs_phase3 import graph_repo  # noqa: F401 - fixture

HPO = "FAZ7A-HPO"  # the selection campaign the FAZ_7B kind reads (isolated synthetic repository)
MAIN = "SYNTH-MAIN"
MODELS = ("rf", "xgb", "mlp", "sage", "dirsage", "dirsage_g", "ra_dirsage")


def next_era(root: Path, monkeypatch: pytest.MonkeyPatch, version: str) -> None:
    marker = root / "src" / "elliptic_gnn" / "experiments" / "campaign_runner.py"
    marker.write_text(
        marker.read_text(encoding="utf-8") + f"\n# synthetic change for era {version}\n", "utf-8"
    )
    era(monkeypatch, version)
    assert cli(root, "freeze-build") == EXIT_OK
    commit(root, f"freeze {version}")
    assert cli(root, "compatibility-build") == EXIT_OK
    commit(root, f"compatibility record -> {version}")


@pytest.fixture
def chain_repo(graph_repo: Path, monkeypatch: pytest.MonkeyPatch) -> Path:  # noqa: F811
    root = build_chain(graph_repo, monkeypatch, "1.0.3")
    next_era(root, monkeypatch, "1.0.4")
    next_era(root, monkeypatch, "1.0.5")
    next_era(root, monkeypatch, "1.0.6")
    return root


def build_chain(repo: Path, monkeypatch: pytest.MonkeyPatch, last: str) -> Path:
    """Synthetic repository: HPO in the 1.0.1 era, selection, then one freeze and compatibility record per
    era up to
    ``last``."""
    from elliptic_gnn.experiments.campaign_runner import create_campaign_authorization
    from elliptic_gnn.experiments.hpo_campaign import hpo_specs
    from elliptic_gnn.graphs.pipeline import GraphPipeline

    root = repo
    GraphPipeline(root).build()
    shutil.copytree(REPO / "docs", root / "docs", dirs_exist_ok=True)
    shutil.copy2(REPO / ".gitignore", root / ".gitignore")
    shutil.copytree(REPO / "src", root / "src", ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
    shutil.rmtree(root / "configs" / "authorizations", ignore_errors=True)  # never carry real authorisations
    era(monkeypatch, "1.0.1")
    assert cli(root, "freeze-build") == EXIT_OK
    git(root, "init", "-q")
    commit(root, "synthetic repository, era 1.0.1")
    ids = [s.job.job_id for s in hpo_specs(root, HPO) if int(s.job.config_ref.split(":")[2]) < 1]
    create_campaign_authorization(
        root,
        HPO,
        "FAZ_7A",
        approval_statement="SYNTHETIC TEST FIXTURE - main campaign",
        approval_reference="s",
        job_ids=ids,
    )
    commit(root, "HPO authorisation")
    for jid in ids:
        code, out = cr.run_campaign_job(root, HPO, jid)
        assert code == cr.EXIT_COMPLETED, out
    assert cli(root, "hpo-select", "--campaign", HPO) == EXIT_OK
    assert cli(root, "campaign-close", "--campaign", HPO, "--reason", "synthetic HPO complete") == EXIT_OK
    commit(root, "HPO selection and closure")
    for version in ("1.0.2", "1.0.3", "1.0.4"):
        if version > last:
            break
        next_era(root, monkeypatch, version)
    return root


def subset(root: Path) -> list[str]:
    from elliptic_gnn.experiments.main_campaign import main_specs

    want = {("TX", 123), ("LOCAL", 42), ("LOCAL", 123), ("FULL", 42)}
    return [s.job.job_id for s in main_specs(root, MAIN) if (s.job.feature_set, s.job.seed) in want]


@pytest.mark.gpu
def test_synthetic_main_campaign_end_to_end(chain_repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from elliptic_gnn.experiments.cross_version import classify_ledger_attempts, historical_inventory

    root = chain_repo
    capsys.readouterr()
    assert cli(root, "compatibility-chain", "--json") == EXIT_OK
    chain = json.loads(capsys.readouterr().out)
    assert [(x["from"], x["to"], x["verified"]) for x in chain["links"]] == [
        ("1.0.5", "1.0.6", True),
        ("1.0.4", "1.0.5", True),
        ("1.0.3", "1.0.4", True),
        ("1.0.2", "1.0.3", True),
        ("1.0.1", "1.0.2", True),
    ]
    assert len(chain["accepted_freezes"]) == 6
    assert cli(root, "main-plan-validate", "--campaign", MAIN, "--json") == EXIT_OK
    ready = json.loads(capsys.readouterr().out)
    assert ready["training_specs"] == 98 and ready["reuse_eligible"] == 7 and ready["logical_slots"] == 105
    assert sorted(map(tuple, ready["input_dims"]), key=str) == sorted(
        [("FULL", 165), ("FULL", None), ("LOCAL", 93), ("LOCAL", None), ("TX", 21), ("TX", None)], key=str
    )
    jobs = subset(root)
    assert len(jobs) == 28
    before = historical_inventory(root)
    code = cli(
        root,
        "main-authorize",
        "--campaign",
        MAIN,
        "--jobs",
        ",".join(jobs),
        "--statement",
        "SYNTHETIC TEST FIXTURE - main campaign acceptance",
        "--reference",
        "synthetic",
    )
    assert code == EXIT_OK
    commit(root, "main authorisation")
    capsys.readouterr()
    assert cli(root, "main-dry-run", "--campaign", MAIN, "--json") == EXIT_OK
    dry = json.loads(capsys.readouterr().out)
    assert dry["training"] == {"WOULD_EXECUTE": 28} and dry["reuse"] == {"WOULD_REGISTER": 7}
    assert cli(root, "main-execute", "--campaign", MAIN) == EXIT_OK
    out = capsys.readouterr().out
    assert out.count('"status": "REGISTERED"') == 7 and out.count('"status": "COMPLETED"') == 28, out[-3000:]
    assert cli(root, "main-status", "--campaign", MAIN, "--json") == EXIT_OK
    st = json.loads(capsys.readouterr().out)
    assert (
        st["counts"]["completed"] == 28
        and st["reuse_registered"] == 7
        and st["counts"]["never_attempted"] == 0
    )
    recs = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in (root / "artifacts/campaigns" / MAIN).glob("*/*/run_record.json")
    ]
    assert len(recs) == 28
    assert {(r["model_id"], r["device_actual"]) for r in recs} == {
        ("rf", "cpu"),
        ("xgb", "cpu"),
        ("mlp", "cuda"),
        ("sage", "cuda"),
        ("dirsage", "cuda"),
        ("dirsage_g", "cuda"),
        ("ra_dirsage", "cuda"),
    }
    dims = {r["feature_set"]: r["config"]["in_dim"] for r in recs if r["model_id"] == "ra_dirsage"}
    assert dims == {"TX": 21, "LOCAL": 93, "FULL": 165}
    assert all(r["fold_checks"]["steps_match_frozen_policy"] and r["fold"] == "F3" for r in recs)
    assert all(r["metrics"]["thresholds"]["checkpoint_sha256"] == r["checkpoint"]["sha256"] for r in recs)
    assert cli(root, "main-aggregate", "--campaign", MAIN, "--json") == EXIT_OK
    agg = json.loads(capsys.readouterr().out)
    s = agg["summary"]
    assert s["eligible_slots"] == s["slots"] == 35 and s["slot_status_counts"] == {
        "COMPLETED": 28,
        "REUSED": 7,
    }
    g = s["per_group"]
    assert g["ra_dirsage/TX"]["seeds_eligible"] == [42, 123] and g["ra_dirsage/TX"]["complete"]
    assert (
        g["rf/LOCAL"]["summary"]["pooled_ap"]["n"] == 2 and g["rf/FULL"]["summary"]["pooled_ap"]["sd"] is None
    )
    assert s["paired_ra_dirsage"]["TX/ra_dirsage-sage"]["status"] == "OK"
    full = s["paired_ra_dirsage"]["FULL/ra_dirsage-sage"]  # one common seed (42): estimable, no SD
    assert full["status"] == "OK" and list(full["per_seed"]) == ["42"] and full["sd"] is None
    assert s["paired_ra_dirsage"]["FULL/ra_dirsage-rf"]["status"] == "OK"
    assert s["feature_set_sensitivity"]["kendall_tau"]["TX-LOCAL"]["tau"] is not None
    assert agg["exactly_one_result_per_logical_slot"] is True
    assert cli(root, "main-aggregate", "--campaign", MAIN) == EXIT_FAILED  # manifests are never overwritten
    manifests = sorted(p.name for p in (root / "artifacts/manifests/main").glob("*.json"))
    assert manifests == [
        f"main_checkpoint_manifest_{MAIN}.json",
        f"main_development_summary_{MAIN}.json",
        f"validation_threshold_manifest_{MAIN}.json",
    ]
    thr = json.loads(
        (root / "artifacts/manifests/main" / f"validation_threshold_manifest_{MAIN}.json").read_text(
            encoding="utf-8"
        )
    )
    assert len(thr["slots"]) == 35
    assert all(t["bound_checkpoint_sha256"] == t["checkpoint_sha256"] for t in thr["slots"])
    assert all(
        t["target_fpr"] == 0.01 and t["policy_section_sha256"] and t["f1_opt"] is not None
        for t in thr["slots"]
    )
    commit(root, "main manifests")
    capsys.readouterr()
    assert cli(root, "main-audit", "--campaign", MAIN) == EXIT_OK, capsys.readouterr().out
    assert cli(root, "campaign-audit", "--campaign", HPO) == EXIT_OK, (
        capsys.readouterr().out
    )  # historical audit
    cls = classify_ledger_attempts(root)["counts"]
    assert cls["AUTHORIZED_MAIN"] == 28 and cls["AUTHORIZED_HPO"] == 21 and cls["UNAUTHORIZED"] == 0
    assert cli(root, "main-close", "--campaign", MAIN) == EXIT_OK
    capsys.readouterr()
    assert cli(root, "main-dry-run", "--campaign", MAIN, "--json") == EXIT_OK
    assert json.loads(capsys.readouterr().out)["training"] == {"REVOKED": 28}
    after = historical_inventory(root)
    changed = [k for k, h in before["files"].items() if after["files"].get(k) != h]
    assert changed == [], changed  # historical HPO artifacts untouched; main artifacts are new files


def _spy(*_: Any, **__: Any) -> Any:
    raise AssertionError("the model body must not be reached")


def _fail(*_: Any, **__: Any) -> Any:
    raise IntegrityError("injected systemic failure (synthetic)")


@pytest.mark.gpu
def test_synthetic_main_campaign_negative_paths(chain_repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import elliptic_gnn.experiments.main_campaign as mc
    from elliptic_gnn.infrastructure.ledger import Ledger

    root = chain_repo
    specs = {s.job.job_id: s for s in mc.main_specs(root, MAIN)}
    rf = [j for j, s in specs.items() if s.job.model_id == "rf" and s.job.feature_set == "LOCAL"][:3]
    xgb = next(j for j, s in specs.items() if s.job.model_id == "xgb")
    # no authorisation, wrong campaign type
    assert mc.run_main_job(root, MAIN, rf[0], body=_spy)[1]["code"] == "NO_CAMPAIGN_AUTHORIZATION"
    assert mc.run_main_job(root, HPO, rf[0], body=_spy)[1]["code"] == "CAMPAIGN_TYPE"
    slot = "E1-TX:rf:TX:F3:s42:reuse"
    mc.create_main_authorization(
        root,
        MAIN,
        approval_statement="SYNTHETIC TEST FIXTURE - negatives",
        approval_reference="s",
        job_ids=rf,
        reuse_slot_ids=[slot],
    )
    with pytest.raises(IntegrityError, match="never overwritten"):
        mc.create_main_authorization(
            root, MAIN, approval_statement="x" * 12, approval_reference="s", job_ids=rf
        )
    commit(root, "main authorisation (negatives)")
    assert mc.run_main_job(root, MAIN, xgb, body=_spy)[1]["code"] == "JOB"
    assert mc.run_main_job(root, MAIN, "not-a-job", body=_spy)[1]["code"] == "JOB"
    assert mc.register_reuse(root, MAIN, "E1-TX:xgb:TX:F3:s42:reuse")[1]["code"] == "REUSE_SLOT"
    # incompatible historical checkpoint: the reuse source record is edited -> ineligible
    src = next(s for s in mc.reuse_specs(root) if s.slot_id == slot)
    rec_path = root / str(src.source_run_dir) / "run_record.json"
    original = rec_path.read_bytes()
    rec = json.loads(original)
    rec["config_hash"] = "0" * 64
    rec_path.write_text(json.dumps(rec), encoding="utf-8")
    assert mc.register_reuse(root, MAIN, slot)[1]["status"] == "REUSE_INELIGIBLE"
    rec_path.write_bytes(original)
    assert mc.register_reuse(root, MAIN, slot)[1]["status"] == "REGISTERED"
    assert mc.register_reuse(root, MAIN, slot)[1]["code"] == "DUPLICATE_REUSE"
    # duplicate training and no retry
    assert mc.run_main_job(root, MAIN, rf[0])[0] == cr.EXIT_COMPLETED
    assert mc.run_main_job(root, MAIN, rf[0], body=_spy)[1]["code"] == "DUPLICATE"
    assert mc.run_main_job(root, MAIN, rf[1], body=_fail)[1]["status"] == "FAILED"
    assert mc.run_main_job(root, MAIN, rf[1], body=_spy)[1]["code"] == "NOT_RETRIED"
    # interrupted campaign: only the never-attempted job runs
    res = mc.execute_main(root, MAIN, log=lambda m: None)
    assert [r.get("status") for r in res] == [
        "ALREADY_REGISTERED",
        "ALREADY_COMPLETED",
        "NOT_RETRIED",
        "COMPLETED",
    ]
    # aggregation: a failed seed is not a completed experiment
    agg = mc.aggregate_main(root, MAIN)
    grp = agg["summary"]["per_group"]["rf/LOCAL"]
    assert not grp["complete"] and len(grp["seeds_eligible"]) == 2
    assert agg["summary"]["slot_status_counts"] == {"COMPLETED": 2, "FAILED": 1, "REUSED": 1}
    # corrupted artifact and invalid threshold provenance
    row = next(r for r in agg["rows"] if r["slot_id"] == rf[0])
    run_dir = root / row["run_dir"]
    ck = next(p for p in run_dir.iterdir() if p.name.startswith("model") and not p.name.endswith(".json"))
    data = ck.read_bytes()
    ck.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    assert "artifact hash mismatch" in str(
        next(r for r in mc.aggregate_main(root, MAIN)["rows"] if r["slot_id"] == rf[0])["reasons"]
    )
    ck.write_bytes(data)
    rr = run_dir / "run_record.json"
    orig = rr.read_bytes()
    body = json.loads(orig)
    body["metrics"]["thresholds"]["checkpoint_sha256"] = "1" * 64
    rr.write_text(json.dumps(body), encoding="utf-8")
    reasons = next(r for r in mc.aggregate_main(root, MAIN)["rows"] if r["slot_id"] == rf[0])["reasons"]
    assert "threshold record is not bound to this checkpoint" in reasons
    rr.write_bytes(orig)
    # selection manifest: corrupted and missing
    sel = mc.selection_path(root, HPO)
    sel_bytes = sel.read_bytes()
    sel.write_text(sel_bytes.decode("utf-8").replace('"SELECTED"', '"SELECTION_FAILED"', 1), encoding="utf-8")
    with pytest.raises(IntegrityError, match="self-hash"):
        mc.run_main_job(root, MAIN, rf[2], body=_spy)
    deps, problems = mc.satisfied_dependencies(root, "FAZ_7B", mc.main_hashes(root), {"LOCAL"})
    assert not deps and "self-hash" in problems[0]
    sel.unlink()
    with pytest.raises(IntegrityError, match="missing"):
        mc.run_main_job(root, MAIN, rf[2], body=_spy)
    sel.write_bytes(sel_bytes)
    # missing compatibility links. Older link missing: the chain still verifies up to 1.0.2, but sources
    # trained in the 1.0.1 era are no longer accepted. Head link missing: the chain fails, execution refused.
    from elliptic_gnn.experiments.cross_version import compatibility_chain

    fdir = root / "artifacts/manifests/protocol_freeze"
    old_link, head_link = fdir / "compatibility_v1.0.1_v1.0.2.json", fdir / "compatibility_v1.0.5_v1.0.6.json"
    old_bytes, head_bytes = old_link.read_bytes(), head_link.read_bytes()
    old_link.unlink()
    chain = compatibility_chain(root)
    assert chain["passed"] and len(chain["accepted_freezes"]) == 5  # 1.0.6, 1.0.5, 1.0.4, 1.0.3, 1.0.2
    _, why = mc.verify_reuse_source(root, src, mc.main_hashes(root))
    assert "source freeze record is not in the verified compatibility chain" in why
    old_link.write_bytes(old_bytes)
    head_link.unlink()
    assert not compatibility_chain(root)["passed"]
    assert mc.run_main_job(root, MAIN, rf[2], body=_spy)[1]["code"] == "COMPATIBILITY"
    head_link.write_bytes(head_bytes)
    assert compatibility_chain(root)["passed"]
    # duplicate logical result: a second completed attempt of one slot makes the slot ineligible
    h = mc.main_hashes(root)
    with Ledger(root / "artifacts/manifests/ledger.sqlite") as ledger:
        extra = ledger.plan(
            cr.run_identity(specs[rf[0]], h), allow_rerun=True, rerun_reason="synthetic duplicate"
        )
        ledger.start(extra.attempt_id)
        ledger.complete(extra.attempt_id, [])
    row = next(r for r in mc.aggregate_main(root, MAIN)["rows"] if r["slot_id"] == rf[0])
    assert row["status"] == "INTEGRITY_FAILED" and row["reasons"] == ["more than one completed attempt"]
    # revoked, and no final test
    guard, *_ = mc.guard_for(root, MAIN)
    from elliptic_gnn.training.campaign_authorization import CampaignAuthorizationError

    with pytest.raises(CampaignAuthorizationError, match="SCOPE"):
        guard.authorize_request("final_test")
    mc.close_main_authorization(root, MAIN)
    assert mc.run_main_job(root, MAIN, rf[2], body=_spy)[1]["code"] == "REVOKED"
    with pytest.raises(IntegrityError, match="no main-campaign authorisation"):
        mc.close_main_authorization(root, "nope")
