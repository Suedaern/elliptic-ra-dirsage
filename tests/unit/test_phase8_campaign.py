"""Amendment v1.0.4: FAZ 8 inheritance, condition status and robustness aggregation (pure parts)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from elliptic_gnn.errors import IntegrityError
from elliptic_gnn.experiments import phase8_campaign as p8
from elliptic_gnn.statistics.robustness import rda_nominal

REPO = Path(__file__).resolve().parents[2]
SELECTION = REPO / "artifacts/manifests/hpo/hpo_selection_FAZ7A-HPO.json"


def test_condition_status_follows_frozen_policy() -> None:
    assert (
        p8.condition_status({"snapshots_missing_target": [], "pooled_realised_ratio": 0.5, "level": 0.5})
        == "ACHIEVED"
    )
    partial = {"snapshots_missing_target": [30], "pooled_realised_ratio": 0.485, "level": 0.5}
    assert p8.condition_status(partial) == "PARTIAL"
    failed = {"snapshots_missing_target": [30], "pooled_realised_ratio": 0.47, "level": 0.5}
    assert p8.condition_status(failed) == "FAILED_REWIRING"


def test_variant_names_are_ledger_identifiers() -> None:
    from elliptic_gnn.infrastructure.ledger import RunIdentity

    assert p8._variant(("P1", 0.1, 101), "robustness") == "P1-100-s101"
    assert p8._variant(("P2", 0.25, 303), "robustness") == "P2-250-s303"
    assert p8._variant(None, "cost") == "clean-timing"
    RunIdentity(
        experiment_id="E5-ROB",
        stage="dev",
        model_id="sage",
        feature_set="TX",
        fold="F3",
        seed=42,
        config_hash="c" * 64,
        dataset_hash="d" * 64,
        split_manifest_hash="e" * 64,
        graph_variant="P2-500-s202",
    )


@pytest.mark.skipif(not SELECTION.is_file(), reason="needs the immutable FAZ 7A selection manifest")
def test_inherited_configurations_differ_only_in_fixed_fields() -> None:
    sel = json.loads(SELECTION.read_text(encoding="utf-8"))["models"]
    policy = p8.inheritance_policy(REPO)
    assert policy == {
        "ri_dirsage_g": "ra_dirsage",
        "sp_dirsage": "ra_dirsage",
        "dirsage_uniform": "dirsage_g",
    }
    for child, parent in policy.items():
        cfg = p8.inherited_config(child, parent, sel[parent], 123, policy).model_dump(mode="json")
        base = sel[parent]["selected_config"] | {"seed": 123}
        assert cfg["model_id"] == child and cfg["seed"] == 123
        assert {k for k in base if base[k] != cfg.get(k)} <= set(p8.INHERITANCE_FIXED)
    with pytest.raises(IntegrityError, match="does not name"):
        p8.inherited_config("sp_dirsage", "dirsage_g", sel["dirsage_g"], 42, policy)
    unselected = dict(sel["ra_dirsage"], status="NO_ELIGIBLE_CANDIDATE")
    with pytest.raises(IntegrityError, match="no selected configuration"):
        p8.inherited_config("ri_dirsage_g", "ra_dirsage", unselected, 42, policy)


def _inf(
    model: str,
    seed: int,
    ptype: str,
    level: float,
    rseed: int,
    ap: float,
    *,
    clean: float,
    status: str = "ACHIEVED",
) -> dict[str, Any]:
    at = {
        name: {
            "f1_illicit": 0.5,
            "precision": 0.6,
            "recall": 0.4,
            "mcc": 0.3,
            "balanced_accuracy": 0.7,
            "fpr": 0.01,
            "fp_per_1000_licit": 10.0,
        }
        for name in ("default", "f1_opt", "low_fpr")
    }
    return {
        "op_id": f"{model}{seed}{ptype}{level}{rseed}",
        "operation": "inference",
        "experiment_id": "E5-ROB",
        "model_id": model,
        "seed": seed,
        "graph_variant": p8._variant((ptype, level, rseed), "r"),
        "perturbation": [ptype, level, rseed],
        "historical_attempts": ["COMPLETED"],
        "eligible": True,
        "status": "COMPLETED",
        "record": {
            "metrics": {"pooled_ap": ap, "macro_snapshot_ap": ap - 0.01, "roc_auc": 0.9, "at_threshold": at},
            "clean_pooled_ap": clean,
            "perturbation_condition": {"frozen_status": status},
        },
    }


def _grid(model: str, seeds: tuple[int, ...], clean: float, drop: float, **kw: Any) -> list[dict[str, Any]]:
    rows = []
    for seed in seeds:
        for ptype in ("P1", "P2"):
            for level in (0.1, 0.25, 0.5):
                for rseed in (101, 202, 303):
                    rows.append(
                        _inf(
                            model,
                            seed,
                            ptype,
                            level,
                            rseed,
                            clean - drop * level + rseed * 1e-5,
                            clean=clean,
                            **kw,
                        )
                    )
    return rows


def test_robustness_summary_rda_and_paired_effects() -> None:
    rows = _grid("ra_dirsage", (42, 123), 0.8, 0.2) + _grid("sage", (42, 123), 0.75, 0.4)
    train = {
        "op_id": "t",
        "operation": "train",
        "experiment_id": "E4-REL",
        "model_id": "ri_dirsage_g",
        "seed": 42,
        "graph_variant": "clean",
        "perturbation": None,
        "historical_attempts": ["COMPLETED"],
        "eligible": True,
        "status": "COMPLETED",
        "record": {"metrics": {"pooled_ap": 0.7}},
    }
    cost = {
        "op_id": "c",
        "operation": "inference",
        "experiment_id": "S-COST",
        "model_id": "rf",
        "seed": 42,
        "graph_variant": "clean-timing",
        "perturbation": None,
        "historical_attempts": ["COMPLETED"],
        "eligible": True,
        "status": "COMPLETED",
        "record": {"resources": {"inference_benchmark": {}}},
    }
    s = p8.summarize_phase8([*rows, train, cost])
    r = s["robustness_by_seed"]["ra_dirsage/s42/P1"]
    ap = {0.0: 0.8, **{lv: 0.8 - 0.2 * lv + 202e-5 for lv in (0.1, 0.25, 0.5)}}
    assert r["rda"] == pytest.approx(rda_nominal(ap)) and r["rda_status"] == "NOMINAL"
    assert r["worst_perturbed_ap"] == pytest.approx(ap[0.5])
    assert r["relative_degradation"]["0.5"] == pytest.approx((0.8 - ap[0.5]) / 0.8)
    summ = s["robustness_summary"]["ra_dirsage/P2"]
    assert summ["rda"]["n"] == 2 and summ["ap_0.25"]["n"] == 2
    paired = s["paired_ra_dirsage"]["P1/rda/ra_dirsage-sage"]
    assert paired["mean"] < 0 and paired["sign_agreement"] == 1.0
    assert s["controlled_training"]["E4-REL/ri_dirsage_g"]["n"] == 1
    assert s["status_counts"] == {"inference": {"COMPLETED": 73}, "train": {"COMPLETED": 1}}
    assert s["secondary_metrics_by_level"]["sage/P1/0.1"]["f1_opt/mcc"]["mean"] == pytest.approx(0.3)
    assert "rf" in s["s_cost"]


def test_failed_rewiring_makes_nominal_rda_not_estimable() -> None:
    rows = _grid("sage", (42,), 0.75, 0.4)
    rows[-1]["record"]["perturbation_condition"]["frozen_status"] = "FAILED_REWIRING"
    s = p8.summarize_phase8(rows)
    assert s["robustness_by_seed"]["sage/s42/P2"]["rda"] is None
    assert s["robustness_by_seed"]["sage/s42/P2"]["rda_status"] == "NOT_ESTIMABLE_NOMINAL"
    assert s["robustness_by_seed"]["sage/s42/P1"]["rda_status"] == "NOMINAL"


def test_incomplete_grid_reported() -> None:
    rows = _grid("sage", (42,), 0.75, 0.4)[:-1]
    s = p8.summarize_phase8(rows)
    assert s["robustness_by_seed"]["sage/s42/P2"]["status"] == "INCOMPLETE"


def test_finite_normalisation() -> None:
    assert p8._finite({"a": float("nan"), "b": [1.0, float("inf")], 3: (2.0,)}) == {
        "a": None,
        "b": [1.0, None],
        "3": [2.0],
    }


def _fold(edges: Any, proxies: Any = None, source: str | None = None) -> Any:
    from dataclasses import dataclass

    import numpy as np

    @dataclass(frozen=True)
    class Snap:
        step: int
        edge_index: Any
        n_nodes: int
        proxies: Any
        proxy_source_sha256: str | None

    @dataclass(frozen=True)
    class Fold:
        snaps: tuple[Any, ...]

        def split(self, _: str) -> tuple[Any, ...]:
            return self.snaps

    return Fold((Snap(29, np.asarray(edges), 4, proxies, source),))


def test_perturbation_checks_p1_p2_and_proxies() -> None:
    import numpy as np

    from elliptic_gnn.models.data import edge_index_sha256

    clean = np.array([[0, 1, 2, 3], [1, 2, 3, 0]])
    ref = {29: (clean, np.zeros((4, 4)))}
    p1 = np.array([[0, 1, 2], [1, 2, 3]])
    out = p8.perturbation_checks(_fold(p1), ref, ("P1", 0.25, 101))
    snap = out["snapshots"]["29"]
    assert out["passed"] and snap["clean_edges_replaced_or_removed"] == 0.25 and snap["edges_active"] == 3
    assert snap["incoming_available_active"] == 0.75
    p2 = np.array([[0, 1, 2, 3], [2, 3, 0, 1]])
    proxies = np.ones((4, 4))
    out = p8.perturbation_checks(_fold(p2, proxies, edge_index_sha256(p2)), ref, ("P2", 1.0, 101))
    assert out["snapshots"]["29"]["proxies_recomputed_on_active_graph"]
    assert out["snapshots"]["29"]["proxy_mean_active"] == [1.0] * 4
    with pytest.raises(IntegrityError, match="integrity failed"):  # stale proxies of the clean graph
        p8.perturbation_checks(_fold(p2, proxies, edge_index_sha256(clean)), ref, ("P2", 1.0, 101))
    with pytest.raises(IntegrityError, match="integrity failed"):  # P1 must only delete
        p8.perturbation_checks(_fold(p2), ref, ("P1", 0.5, 101))
    with pytest.raises(IntegrityError, match="integrity failed"):  # P2 must keep degrees
        p8.perturbation_checks(_fold(np.array([[0, 0, 2, 3], [1, 2, 3, 1]])), ref, ("P2", 0.5, 101))
