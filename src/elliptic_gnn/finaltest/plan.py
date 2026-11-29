"""Final test plan, final checkpoint manifest and readiness (amendment v1.0.5; FINAL_TEST_EXECUTION_GUIDE.md).

The frozen experiment matrix defines the locked-test evaluations (``phase9_test_evals``: clean 130,
perturbed 540):

* **clean / reference (130):** one evaluation per final checkpoint slot: the 105 FAZ 7B slots (TX, LOCAL,
  FULL; 7
  seed-42 HPO reuses included) and the 25 FAZ 8 controls. The graph condition is the slot's training graph
  condition: the clean test graph, except the 10 E2-TOPO checkpoints, which are evaluated on the test graph
  rewired
  with the frozen E2 rule (RQ1(b): "trained and evaluated on a maximally degree-preserving-rewired graph";
  SRP §13).
* **perturbed (540):** the E5-ROB pattern on the test period: GraphSAGE, Dir-SAGE, Dir-SAGE-G, RA-DirSAGE
  (FAZ 7B TX slots), RI-DirSAGE-G, SP-DirSAGE (FAZ 8 controls) × 5 seeds × P1/P2 × 0.10/0.25/0.50 × seeds
  101/202/303, frozen clean-validation thresholds.

Three graph-construction operations precede them: the clean test graphs (steps 35-49, features of
TX/LOCAL/FULL with
the F3 training scalers, proxies with the F3 training proxy scalers), the E2-TOPO test graphs and the 18
P1/P2 test
perturbation conditions. Nothing here reads test data: the plan resolves identities and dependencies only.

The final checkpoint manifest binds, per slot: model, feature set, seed, fold, training graph condition,
configuration source and hash, checkpoint and original prediction hashes, training run, historical
authorisation,
original freeze record and its chain status, the frozen thresholds (verified against the canonical validation
predictions) and the required final graph condition; every checkpoint is reloaded strictly (parameter and
buffer
integrity) before it is listed as eligible.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from elliptic_gnn.config.hashing import config_hash
from elliptic_gnn.errors import IntegrityError

__all__ = [
    "FINAL_DIR",
    "FinalSpec",
    "build_final_checkpoint_manifest",
    "final_plan_readiness",
    "final_specs",
    "load_final_manifest",
    "write_final_plan",
]

FINAL_DIR = Path("artifacts") / "manifests" / "finaltest"
CHECKPOINT_MANIFEST = "final_checkpoint_manifest.json"
PLAN_MANIFEST = "final_test_plan.json"
TEST_STEPS = tuple(range(35, 50))
ROB_MODELS = ("sage", "dirsage", "dirsage_g", "ra_dirsage", "ri_dirsage_g", "sp_dirsage")
LEVELS = (0.1, 0.25, 0.5)
REALISATIONS = (101, 202, 303)
SEEDS = (42, 123, 2026, 3407, 5678)
CPU_MODELS = ("rf", "xgb")
GRAPH_OPS = ("TEST-GRAPH:clean", "TEST-GRAPH:e2", "TEST-GRAPH:perturbations")


def _sha(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def _load(path: Path) -> dict[str, Any]:
    body = json.loads(path.read_text(encoding="utf-8"))
    if config_hash({k: v for k, v in body.items() if k != "manifest_sha256"}) != body.get("manifest_sha256"):
        raise IntegrityError(f"{path.name}: manifest self-hash mismatch")
    return dict(body)


def load_final_manifest(root: Path, name: str) -> dict[str, Any] | None:
    path = Path(root) / FINAL_DIR / name
    return _load(path) if path.is_file() else None


# ---------------------------------------------------------------- final checkpoint manifest
def _verify_slot(
    root: Path, run_dir: Path, rec: dict[str, Any], thr: dict[str, Any], expected: dict[str, Any]
) -> list[str]:
    from elliptic_gnn.evaluation.predictions import load_predictions
    from elliptic_gnn.evaluation.thresholds import _prediction_hash
    from elliptic_gnn.training.checkpoints import load_checkpoint

    reasons: list[str] = []
    for key, name in (("checkpoint", "artifact_file"), ("predictions", "file")):
        f = run_dir / rec[key][name]
        if _sha(f) != rec[key]["sha256"]:
            reasons.append(f"{key} artifact hash mismatch")
    if reasons:
        return reasons
    pred, _ = load_predictions(
        run_dir / rec["predictions"]["file"], expected_sha256=rec["predictions"]["sha256"]
    )
    if thr.get("validation_predictions_sha256") != _prediction_hash(pred):
        reasons.append("thresholds not bound to the canonical validation predictions")
    if thr.get("bound_checkpoint_sha256", thr.get("checkpoint_sha256")) != rec["checkpoint"]["sha256"]:
        reasons.append("thresholds not bound to this checkpoint")
    try:  # strict reload: parameter and buffer integrity under the existing serialisation policy
        load_checkpoint(run_dir / rec["checkpoint"]["meta_file"], expected=expected)
    except Exception as exc:
        reasons.append(f"strict reload failed: {type(exc).__name__}: {str(exc)[:120]}")
    return reasons


def build_final_checkpoint_manifest(root: Path) -> dict[str, Any]:
    """All final checkpoint slots with their bindings and eligibility (no test data)."""
    from elliptic_gnn.experiments.cross_version import compatibility_chain

    root = Path(root)
    main = _load(root / "artifacts/manifests/main/main_development_summary_FAZ7B-MAIN.json")
    mthr = _load(root / "artifacts/manifests/main/validation_threshold_manifest_FAZ7B-MAIN.json")
    ctrl = _load(root / "artifacts/manifests/phase8/controlled_checkpoint_manifest_FAZ8-CTRL.json")
    cthr = _load(root / "artifacts/manifests/phase8/controlled_threshold_manifest_FAZ8-CTRL.json")
    from elliptic_gnn.config.freeze import FREEZE_MANIFEST
    from elliptic_gnn.experiments.cross_version import previous_freeze_path

    # the manifest is written before the freeze record that binds it: verify the chain up to the
    # previous record
    pending = not (root / FREEZE_MANIFEST).is_file()
    chain = compatibility_chain(root, head=previous_freeze_path() if pending else None)
    accepted = set(chain["accepted_freezes"]) if chain["passed"] else set()
    mthr_by = {t["slot_id"]: t for t in mthr["slots"]}
    cthr_by = {t["op_id"]: t for t in cthr["slots"]}
    slots: list[dict[str, Any]] = []
    sources = [("FAZ7B-MAIN", s, mthr_by.get(s["slot_id"], {})) for s in main["slots"]]
    sources += [("FAZ8-CTRL", s, cthr_by.get(s["op_id"], {})) for s in ctrl["slots"]]
    for campaign, s, thr in sources:
        slot_id = s.get("slot_id") or s["op_id"]
        run_dir = root / str(s.get("run_dir") or "")
        rec = (
            json.loads((run_dir / "run_record.json").read_text(encoding="utf-8"))
            if (run_dir / "run_record.json").is_file()
            else None
        )
        reasons: list[str] = [] if s.get("eligible") else ["source slot ineligible"]
        if rec is None:
            reasons.append("run record missing")
            ctx: dict[str, Any] = {}
        else:
            ctx = rec.get("header", {}).get("context", {})
            fs = rec["feature_set"]
            expected = {
                "model_id": rec["model_id"],
                "feature_set": fs,
                "fold": rec["fold"],
                "config_hash": rec["config_hash"],
                "seed": rec["seed"],
            }
            reasons += _verify_slot(root, run_dir, rec, thr, expected)
        graph = (rec or {}).get("graph_variant", "clean") if campaign == "FAZ8-CTRL" else "clean"
        exp = s.get("experiment_id") or slot_id.split(":")[0]
        freeze = ctx.get("freeze_record_sha256")
        if freeze not in accepted:
            reasons.append("original freeze record not in the verified compatibility chain")
        slots.append(
            {
                "slot_id": slot_id,
                "source_campaign": campaign,
                "experiment_id": exp,
                "model_id": (rec or {}).get("model_id", s.get("model_id")),
                "feature_set": (rec or {}).get("feature_set", s.get("feature_set")),
                "seed": (rec or {}).get("seed", s.get("seed")),
                "fold": "F3",
                "training_graph_condition": graph,
                "final_graph_condition": graph,
                "configuration_source": {
                    "FAZ7B-MAIN": "selected (HPO selection manifest)"
                    if s.get("kind") != "reused"
                    else "selected; seed-42 HPO checkpoint reused",
                    "FAZ8-CTRL": "inherited (frozen inheritance policy)"
                    if exp in ("E4-REL", "E4-SP", "E-UNI")
                    else "selected",
                }[campaign],
                "config_hash": (rec or {}).get("config_hash"),
                "checkpoint_sha256": (rec or {}).get("checkpoint", {}).get("sha256"),
                "original_predictions_sha256": (rec or {}).get("predictions", {}).get("sha256"),
                "run_dir": s.get("run_dir"),
                "training_attempt_id": (rec or {}).get("attempt_id"),
                "historical_authorization_sha256": ctx.get("authorization_sha256"),
                "original_freeze_sha256": freeze,
                "original_freeze_in_verified_chain": freeze in accepted,
                "thresholds": {
                    k: thr.get(k)
                    for k in (
                        "default",
                        "f1_opt",
                        "low_fpr",
                        "low_fpr_status",
                        "target_fpr",
                        "validation_predictions_sha256",
                    )
                }
                | {
                    "bound_checkpoint_sha256": thr.get(
                        "bound_checkpoint_sha256", thr.get("checkpoint_sha256")
                    )
                },
                "device": "cpu" if (rec or {}).get("model_id") in CPU_MODELS else "cuda",
                "uses_proxies": bool(
                    (rec or {}).get("config", {}).get("proxy_mode", "none") not in ("none", None)
                ),
                "eligible": not reasons,
                "reasons": reasons,
            }
        )
    body = {
        "schema_id": "final-checkpoint-manifest/v1",
        "label": "final checkpoint slots for the locked test (no test data used)",
        "slots": slots,
        "eligible_slots": sum(s["eligible"] for s in slots),
        "design_slots": 130,
        "source_manifests": {
            "main_summary": main["manifest_sha256"],
            "main_thresholds": mthr["manifest_sha256"],
            "controlled_checkpoints": ctrl["manifest_sha256"],
            "controlled_thresholds": cthr["manifest_sha256"],
        },
        "compatibility_chain_head_sha256": chain.get("head_record_sha256"),
    }
    body["manifest_sha256"] = config_hash(body)
    return body


# ---------------------------------------------------------------- specs
@dataclass(frozen=True)
class FinalSpec:
    op_id: str
    operation: str  # test_graph_build | test_inference
    number: str
    experiment_id: str
    model_id: str
    feature_set: str
    seed: int
    device: str
    config_hash: str
    graph_condition: str  # clean | p2_max_rewired | P1-100-s101 ... | graphs
    perturbation: tuple[Any, ...] | None
    slot_id: str | None
    checkpoint_sha256: str | None
    depends_on: tuple[str, ...]
    campaign_id: str

    @property
    def slug(self) -> str:
        return f"{self.number}_{self.model_id}_{self.feature_set}_s{self.seed}_{self.graph_condition}"

    def destination(self) -> str:
        return f"artifacts/finaltest/{self.campaign_id}/runs/{self.slug}"

    def binding(self, graph_root: str) -> dict[str, Any]:
        return {
            "operation": self.operation,
            "experiment_id": self.experiment_id,
            "model_id": self.model_id,
            "feature_set": self.feature_set,
            "fold": "F3",
            "seed": self.seed,
            "device": self.device,
            "config_hash": self.config_hash,
            "graph_condition": self.graph_condition,
            "slot_id": self.slot_id,
            "destination": self.destination(),
            "perturbation": list(self.perturbation) if self.perturbation else None,
            "checkpoint_sha256": self.checkpoint_sha256,
            "graph_artifact_root": graph_root,
        }


def _variant(p: tuple[Any, ...]) -> str:
    return f"{p[0]}-{round(1000 * float(p[1]))}-s{int(p[2])}"


def final_specs(root: Path, campaign_id: str, manifest: dict[str, Any] | None = None) -> list[FinalSpec]:
    """3 graph operations + 130 clean + 540 perturbed inference operations, in frozen order."""
    root = Path(root)
    man = manifest or load_final_manifest(root, CHECKPOINT_MANIFEST) or build_final_checkpoint_manifest(root)
    graph_hash = config_hash({"test_steps": list(TEST_STEPS), "graph_ops": list(GRAPH_OPS)})
    specs = [
        FinalSpec(
            op,
            "test_graph_build",
            f"G{i:03d}",
            "TEST-GRAPH",
            op.split(":")[1].replace("perturbations", "perturb"),
            "TX",
            404 if op.endswith("e2") else 0,
            "cpu",
            graph_hash,
            "graphs",
            None,
            None,
            None,
            () if op.endswith("clean") else ("test_graph:TEST-GRAPH:clean",),
            campaign_id,
        )
        for i, op in enumerate(GRAPH_OPS, start=1)
    ]
    slots = man["slots"]
    for i, s in enumerate(slots, start=1):
        dep = ["test_graph:TEST-GRAPH:clean"] + (
            ["test_graph:TEST-GRAPH:e2"] if s["final_graph_condition"] == "p2_max_rewired" else []
        )
        specs.append(
            FinalSpec(
                f"TEST-CLEAN:{s['slot_id']}",
                "test_inference",
                f"C{i:03d}",
                "TEST-CLEAN",
                s["model_id"],
                s["feature_set"],
                int(s["seed"]),
                s["device"],
                s["config_hash"] or "0" * 64,
                s["final_graph_condition"],
                None,
                s["slot_id"],
                s["checkpoint_sha256"],
                (*dep, f"slot:{s['slot_id']}"),
                campaign_id,
            )
        )
    tx = {
        (s["model_id"], int(s["seed"])): s
        for s in slots
        if s["feature_set"] == "TX" and s["final_graph_condition"] == "clean"
    }
    n = 0
    for m in ROB_MODELS:
        for seed in SEEDS:
            s = tx.get((m, seed))
            for ptype in ("P1", "P2"):
                for lv in LEVELS:
                    for rs in REALISATIONS:
                        n += 1
                        p = (ptype, lv, rs)
                        specs.append(
                            FinalSpec(
                                f"TEST-ROB:{m}:TX:F3:s{seed}:{_variant(p)}",
                                "test_inference",
                                f"R{n:03d}",
                                "TEST-ROB",
                                m,
                                "TX",
                                seed,
                                "cuda",
                                (s or {}).get("config_hash") or "0" * 64,
                                _variant(p),
                                p,
                                (s or {}).get("slot_id") or f"missing:{m}:s{seed}",
                                (s or {}).get("checkpoint_sha256"),
                                (
                                    "test_graph:TEST-GRAPH:clean",
                                    "test_graph:TEST-GRAPH:perturbations",
                                    f"slot:{(s or {}).get('slot_id')}",
                                ),
                                campaign_id,
                            )
                        )
    return specs


def write_final_plan(root: Path, *, require_complete: bool = True) -> dict[str, Path]:
    """Write the final checkpoint manifest and the final test plan once (both bound by the freeze record)."""
    from elliptic_gnn.infrastructure.atomic import atomic_write_json

    root = Path(root)
    d = root / FINAL_DIR
    if (d / CHECKPOINT_MANIFEST).exists() or (d / PLAN_MANIFEST).exists():
        raise IntegrityError("final test plan manifests exist; they are written once")
    man = build_final_checkpoint_manifest(root)
    if require_complete and man["eligible_slots"] != man["design_slots"]:
        bad = [s["slot_id"] for s in man["slots"] if not s["eligible"]]
        raise IntegrityError(
            f"{man['design_slots'] - man['eligible_slots']} ineligible final checkpoint slots: {bad[:3]}"
        )
    specs = final_specs(root, "PLAN", man)
    plan = {
        "schema_id": "final-test-plan/v1",
        "matrix_phase9_test_evals": {"clean": 130, "perturbed": 540},
        "test_steps": list(TEST_STEPS),
        "graph_operations": list(GRAPH_OPS),
        "e2_test_graph_rule": "rewire_edges, perturbation_rng(404, 'P2', 1.0, t), target 1.0, "
        "100 x |E_t| attempts, "
        "one shared realisation, steps 35-49, BELOW_TARGET / FAILED reported",
        "perturbation_rule": "delete_edges / rewire_edges with perturbation_rng(seed, type, level, t); "
        "levels 0.10/0.25/0.50; "
        "seeds 101/202/303; ACHIEVED / PARTIAL / FAILED_REWIRING (classify_condition, tolerance 0.02)",
        "operations": [{k: v for k, v in s.__dict__.items() if k != "campaign_id"} for s in specs],
        "counts": {
            "graph_build": 3,
            "clean": sum(s.experiment_id == "TEST-CLEAN" for s in specs),
            "perturbed": sum(s.experiment_id == "TEST-ROB" for s in specs),
        },
        "frozen_config_hashes": sorted({s.config_hash for s in specs if s.operation == "test_inference"}),
        "final_checkpoint_manifest_sha256": man["manifest_sha256"],
    }
    plan = json.loads(json.dumps(plan, default=list))
    plan["manifest_sha256"] = config_hash(plan)
    d.mkdir(parents=True, exist_ok=True)
    atomic_write_json(d / CHECKPOINT_MANIFEST, man, overwrite=False)
    atomic_write_json(d / PLAN_MANIFEST, plan, overwrite=False)
    return {"checkpoint_manifest": d / CHECKPOINT_MANIFEST, "plan": d / PLAN_MANIFEST}


def final_plan_readiness(root: Path) -> dict[str, Any]:
    """Executable resolution of the whole final test plan; no test data, no model execution."""
    root = Path(root)
    man = load_final_manifest(root, CHECKPOINT_MANIFEST) or build_final_checkpoint_manifest(root)
    specs = final_specs(root, "READINESS", man)
    inf = [s for s in specs if s.operation == "test_inference"]
    clean = [s for s in inf if s.experiment_id == "TEST-CLEAN"]
    rob = [s for s in inf if s.experiment_id == "TEST-ROB"]
    eligible = {s["slot_id"] for s in man["slots"] if s["eligible"]}
    problems = [f"{s.op_id}: checkpoint slot missing or ineligible" for s in inf if s.slot_id not in eligible]
    thr_ok = sum(1 for s in man["slots"] if s["eligible"] and s["thresholds"]["f1_opt"] is not None)
    dests = {s.destination() for s in specs}
    if len(dests) != len(specs) or len({s.op_id for s in specs}) != len(specs):
        problems.append("operation IDs or destinations are not unique")
    by_cond: dict[str, int] = {}
    for s in clean:
        by_cond[s.graph_condition] = by_cond.get(s.graph_condition, 0) + 1
    devices: dict[str, int] = {}
    for s in inf:
        devices[s.device] = devices.get(s.device, 0) + 1
    fsets: dict[str, int] = {}
    for s in clean:
        fsets[s.feature_set] = fsets.get(s.feature_set, 0) + 1
    return {
        "graph_operations": len(specs) - len(inf),
        "clean_specs": len(clean),
        "robustness_specs": len(rob),
        "inference_specs": len(inf),
        "eligible_checkpoint_slots": len(eligible),
        "design_slots": man["design_slots"],
        "valid_threshold_dependencies": thr_ok,
        "clean_by_graph_condition": by_cond,
        "clean_by_feature_set": fsets,
        "inference_by_device": devices,
        "unique_destinations": len(dests),
        "problems": problems[:20],
        "future_artifacts": "test graphs, E2 test graphs and test perturbations are generation dependencies "
        "(not yet built)",
        "passed": not problems
        and len(clean) == 130
        and len(rob) == 540
        and len(eligible) == 130
        and thr_ok == 130,
        "model_execution": "none",
        "test_data_access": "none",
    }
