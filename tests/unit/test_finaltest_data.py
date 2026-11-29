"""Amendment v1.0.5: locked-test data path on a synthetic repository (synthetic data, steps 1-49).

Real Elliptic data, the real lock and real authorisations are never touched.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from elliptic_gnn.errors import IntegrityError, TestAccessDenied
from elliptic_gnn.finaltest import data as fd
from tests.unit.test_data_phase2 import lic_root, synth_repo  # noqa: F401 - fixtures
from tests.unit.test_graphs_phase3 import graph_repo  # noqa: F401 - fixture

CAMPAIGN = "SYN-DATA"


@pytest.fixture
def granted(graph_repo: Path, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:  # noqa: F811
    from elliptic_gnn.graphs.pipeline import GraphPipeline
    from elliptic_gnn.infrastructure.test_access import (
        AUTHORIZATION_STATEMENT,
        REQUIRED_PHASE,
        AccessRequest,
        TestAccessGuard,
        generate_key_file,
        load_key,
        sign_authorization,
    )

    root = graph_repo
    GraphPipeline(root).build()
    outside = tmp_path_factory.mktemp("outside")
    key = outside / "k.key"
    generate_key_file(key, root)
    manifest = outside / "plan.json"
    manifest.write_text(json.dumps({"frozen_config_hashes": ["c" * 64]}), encoding="utf-8")
    from datetime import UTC, datetime, timedelta

    now = datetime.now(tz=UTC)
    auth = outside / "auth.json"
    auth.write_text(
        json.dumps(
            sign_authorization(
                {
                    "campaign_id": CAMPAIGN,
                    "approved_phase": REQUIRED_PHASE,
                    "experiment_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                    "frozen_config_hashes": ["c" * 64],
                    "authorized_by": "synthetic",
                    "authorized_at": (now - timedelta(minutes=1)).isoformat(),
                    "expires_at": (now + timedelta(hours=1)).isoformat(),
                    "statement": AUTHORIZATION_STATEMENT,
                },
                load_key(key, root),
            )
        ),
        encoding="utf-8",
    )
    guard = TestAccessGuard(root, outside / "audit.jsonl", outside / "registry.json")
    grant = guard.request_access(AccessRequest(REQUIRED_PHASE, manifest, ("c" * 64,), auth, key))
    return {"root": root, "grant": grant}


def test_no_grant_is_refused_and_audited(graph_repo: Path) -> None:  # noqa: F811
    with pytest.raises(TestAccessDenied):
        fd.load_test_view(graph_repo, None, purpose="no grant")
    log = graph_repo / "artifacts/manifests/test_access_audit.jsonl"
    events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert events[-1]["event"] == "final_test_data_access" and events[-1]["outcome"] == "denied"
    with pytest.raises(IntegrityError, match="test graphs missing"):
        fd.test_fold(
            graph_repo,
            CAMPAIGN,
            "TX",
            with_proxies=False,
            graph_condition="clean",
            perturbation=None,
            grant=_fake_live_grant(),
        )


def _fake_live_grant() -> Any:
    """A process grant registered as issued (only to reach the missing-graph branch)."""
    from elliptic_gnn.infrastructure import test_access as ta

    g = ta.TestAccessGrant("g" * 32, CAMPAIGN, "m" * 64, ("c" * 64,), "now")
    ta._ISSUED_GRANTS.add(g.grant_id)
    return g


def test_build_verify_and_folds(granted: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    root, grant = granted["root"], granted["grant"]
    view = fd.load_test_view(root, grant, purpose="synthetic view")
    assert set(view.features["c1"]) <= set(fd.TEST_STEPS) and len(view.features)
    g = fd.build_test_graphs(root, CAMPAIGN, grant)
    assert g["fitted_on_test"] is False and [s["step"] for s in g["snapshots"]] == list(fd.TEST_STEPS)
    assert set(g["feature_scalers"]) == {"TX", "LOCAL", "FULL"}
    with pytest.raises(IntegrityError, match="built once"):
        fd.build_test_graphs(root, CAMPAIGN, grant)
    with pytest.raises(IntegrityError, match="E2 test graphs missing or failed"):
        fd.test_fold(
            root,
            CAMPAIGN,
            "TX",
            with_proxies=False,
            graph_condition="p2_max_rewired",
            perturbation=None,
            grant=grant,
        )
    with pytest.raises(IntegrityError, match="test perturbations missing"):
        fd.test_fold(
            root,
            CAMPAIGN,
            "TX",
            with_proxies=False,
            graph_condition="P1-100-s101",
            perturbation=("P1", 0.1, 101),
            grant=grant,
        )
    e2 = fd.build_e2_test_graphs(root, CAMPAIGN, grant)
    assert e2["status"] == "COMPLETE" and len(e2["snapshots"]) == 15
    with pytest.raises(IntegrityError, match="built once"):
        fd.build_e2_test_graphs(root, CAMPAIGN, grant)
    pm = fd.build_test_perturbations(root, CAMPAIGN, grant)
    assert len(pm["conditions"]) == 18 and len(pm["records"]) == 18 * 15
    assert {c["status"] for c in pm["conditions"]} <= {"ACHIEVED", "PARTIAL", "FAILED_REWIRING"}
    with pytest.raises(IntegrityError, match="built once"):
        fd.build_test_perturbations(root, CAMPAIGN, grant)
    assert fd.verify_test_graphs(root, CAMPAIGN)["passed"]
    clean, info = fd.test_fold(
        root, CAMPAIGN, "LOCAL", with_proxies=True, graph_condition="clean", perturbation=None, grant=grant
    )
    assert clean.in_dim == 93 and clean.has_proxies and clean.provenance_id == f"finaltest:{CAMPAIGN}"
    assert {s.split for s in clean.snapshots} == {"val"} and [s.step for s in clean.snapshots] == list(
        fd.TEST_STEPS
    )
    _, info2 = fd.test_fold(
        root,
        CAMPAIGN,
        "TX",
        with_proxies=False,
        graph_condition="p2_max_rewired",
        perturbation=None,
        grant=grant,
    )
    assert info2["graph_status"]["e2_manifest_sha256"] == e2["manifest_sha256"]
    pert, info3 = fd.test_fold(
        root,
        CAMPAIGN,
        "FULL",
        with_proxies=True,
        graph_condition="P2-500-s303",
        perturbation=("P2", 0.5, 303),
        grant=grant,
    )
    assert info3["graph_status"]["condition"]["condition"] == "P2/rho=0.5/seed=303" and pert.in_dim == 165
    assert info["active_graph_sha256"] != info3["active_graph_sha256"]
    with pytest.raises(IntegrityError, match="unknown graph condition"):
        fd.test_fold(
            root, CAMPAIGN, "TX", with_proxies=False, graph_condition="weird", perturbation=None, grant=grant
        )
    # tampering: a changed artifact or manifest is detected; a scaler mismatch is refused
    base = root / fd.graph_root(CAMPAIGN)
    f = next((base / "features/TX").glob("snapshot_40.npz"))
    original = f.read_bytes()
    f.write_bytes(original + b"x")
    assert not fd.verify_test_graphs(root, CAMPAIGN)["passed"]
    with pytest.raises(IntegrityError, match="missing or changed"):
        fd.test_fold(
            root, CAMPAIGN, "TX", with_proxies=False, graph_condition="clean", perturbation=None, grant=grant
        )
    f.write_bytes(original)
    man = base / "test_perturbation_manifest.json"
    mbytes = man.read_bytes()
    body = json.loads(mbytes)
    body["tolerance"] = 0.5
    man.write_text(json.dumps(body), encoding="utf-8")
    assert not fd.verify_test_graphs(root, CAMPAIGN)["passed"]
    man.write_bytes(mbytes)
    gm = base / "test_graph_manifest.json"
    gbody = json.loads(gm.read_bytes())
    real = fd._scalers

    def wrong_scalers(r: Path) -> Any:
        fsc, psc = real(r)
        from dataclasses import replace

        return fsc, {k: replace(v, mean=np.asarray(v.mean) + 1.0) for k, v in psc.items()}

    monkeypatch.setattr(fd, "_scalers", wrong_scalers)
    with pytest.raises(IntegrityError, match="proxy scaler differs"):
        fd.test_fold(
            root, CAMPAIGN, "TX", with_proxies=True, graph_condition="clean", perturbation=None, grant=grant
        )
    assert gbody["proxy_scalers"]["TX"]


def test_e2_generator_failure_is_failed(granted: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    import elliptic_gnn.graphs.perturb as perturb

    root, grant = granted["root"], granted["grant"]
    fd.build_test_graphs(root, "SYN-E2F", grant)

    def broken(*_: Any, **__: Any) -> Any:
        raise RuntimeError("injected generator error")

    monkeypatch.setattr(perturb, "rewire_edges", broken)
    with pytest.raises(IntegrityError, match="FAILED"):
        fd.build_e2_test_graphs(root, "SYN-E2F", grant)
    man = fd.read_manifest(root, "SYN-E2F", "e2_test_manifest.json")
    assert man is not None and man["status"] == "FAILED" and len(man["failures"]) == 15
    monkeypatch.undo()
    with pytest.raises(IntegrityError, match="no fallback"):
        fd.test_fold(
            root,
            "SYN-E2F",
            "TX",
            with_proxies=False,
            graph_condition="p2_max_rewired",
            perturbation=None,
            grant=grant,
        )


def test_scaler_and_dataset_integrity_refusals(
    granted: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    import elliptic_gnn.data.manifest as dm

    root, grant = granted["root"], granted["grant"]
    monkeypatch.setattr(dm, "verify_manifest", lambda *a, **k: ["synthetic integrity problem"])
    with pytest.raises(IntegrityError, match="dataset integrity"):
        fd.load_test_view(root, grant, purpose="integrity")
    monkeypatch.undo()
    from elliptic_gnn.graphs.pipeline import GraphPipeline

    rec = GraphPipeline(root).store.base / "scalers" / "F3_TX.json"
    original = rec.read_bytes()
    body = json.loads(original)
    body["scaler_hash"] = "0" * 64
    rec.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(IntegrityError, match="differs from the scaler manifest"):
        fd._scalers(root)
    rec.write_bytes(original)
