"""FAZ 8 operations campaign: E2-TOPO graphs, controlled training, robustness and S-COST inference
(amendment v1.0.4; PHASE8_CAMPAIGN_GUIDE in AMENDMENT_IMPLEMENTATION_v1.0.4.md).

One campaign kind (``campaign_kinds.CAMPAIGN_KINDS["FAZ_8"]``) with three operation types, all run by the
shared engine
(``campaign_runner.execute_authorized_job`` and ``launch_job_process``):

* ``graph_build``: the single E2-TOPO graph realisation (``experiments.e2_topo``);
* ``train``: the 25 controlled jobs (E2-TOPO SAGE/Dir-SAGE on rewired training and validation graphs; RI-
  DirSAGE-G,
  SP-DirSAGE and masked-uniform Dir-SAGE with the frozen inherited configurations) through the unchanged job
  body;
* ``inference``: the 540 E5-ROB P1/P2 evaluations and the 9 S-COST timing evaluations of frozen checkpoints
  with frozen
  clean-validation thresholds (no retraining, no threshold tuning, proxies recomputed on the active graph
  with the
  clean training proxy scaler).

Configurations come from the immutable selection manifest: ``selected:<model>`` (E2-TOPO) and
``inherits:<parent>``
(the parent's selected hyperparameters with the child's frozen architecture). Checkpoints and thresholds of
inference
come from the main checkpoint and threshold manifests (FAZ 7B) or from completed controlled-training
operations of the
same campaign. Aggregation writes immutable controlled checkpoint, threshold, robustness prediction and
summary
manifests (RDA with the frozen normalised trapezoid; condition status from the perturbation manifest).
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import numpy as np

from elliptic_gnn.config.hashing import config_hash
from elliptic_gnn.errors import IntegrityError
from elliptic_gnn.experiments.campaign_runner import (
    AUTH_DIR,
    CAMPAIGNS_ROOT,
    LEDGER_FILE,
    STAGES,
    attempt_dir,
    campaign_hashes,
    execute_authorized_job,
    launch_job_process,
    runtime_paths,
)
from elliptic_gnn.experiments.pilot_runner import EXIT_SYSTEMIC
from elliptic_gnn.experiments.plan import Job
from elliptic_gnn.infrastructure.ledger import Ledger, RunIdentity, RunStatus
from elliptic_gnn.training.campaign_authorization import CampaignAuthorizationError
from elliptic_gnn.training.operations_authorization import (
    OperationsAuthorization,
    OperationsContext,
    OperationsGuard,
    seal_operations,
)

__all__ = [
    "MAIN_CAMPAIGN",
    "OpSpec",
    "aggregate_phase8",
    "audit_phase8",
    "close_phase8_authorization",
    "create_phase8_authorization",
    "execute_phase8",
    "inference_job_body",
    "inherited_config",
    "load_phase8_authorization",
    "phase8_dry_run",
    "phase8_hashes",
    "phase8_plan_readiness",
    "phase8_specs",
    "phase8_status",
    "run_phase8_op",
    "write_phase8_manifests",
]

PHASE = "FAZ_8"
MAIN_CAMPAIGN = "FAZ7B-MAIN"
MANIFEST_DIR = Path("artifacts") / "manifests" / "phase8"
E2_DEP = "artifact:p2_max_rewired_graphs (deferred, D-61)"
E2_OP = "E2-TOPO:graphs:p2_max_rewired:seed404"
GATED = ("dirsage_g", "ra_dirsage", "ri_dirsage_g", "sp_dirsage", "dirsage_uniform")


# ---------------------------------------------------------------- specs
@dataclass(frozen=True)
class OpSpec:
    op_id: str
    operation: str  # graph_build | train | inference
    number: str
    job: Job
    config: Any = None
    candidate_id: str | None = None
    checkpoint_ref: str | None = None
    threshold_ref: str | None = None
    perturbation: tuple[Any, ...] | None = None
    graph_variant: str = "clean"
    depends_on: tuple[str, ...] = ()
    campaign_id: str = "FAZ8-CTRL"
    cfg_hash: str = ""

    @property
    def slug(self) -> str:
        tag = self.graph_variant if self.operation == "inference" else self.job.experiment_id
        return f"{self.number}_{self.job.model_id}_s{self.job.seed}_{tag}".replace(":", "_")

    @property
    def config_hash(self) -> str:
        return self.cfg_hash

    def destination(self) -> str:
        return f"{CAMPAIGNS_ROOT.as_posix()}/{self.campaign_id}/{self.slug}"

    def binding(self) -> dict[str, Any]:
        return {
            "operation": self.operation,
            "experiment_id": self.job.experiment_id,
            "model_id": self.job.model_id,
            "feature_set": self.job.feature_set,
            "fold": self.job.fold,
            "seed": self.job.seed,
            "device": self.job.device,
            "config_hash": self.cfg_hash,
            "graph_variant": self.graph_variant,
            "destination": self.destination(),
            "perturbation": list(self.perturbation) if self.perturbation else None,
        }


def condition_status(cond: dict[str, Any], tolerance: float = 0.02) -> str:
    """Frozen ``robustness_protocol.status`` of one perturbation condition from its manifest entry."""
    if not cond.get("snapshots_missing_target"):
        return "ACHIEVED"
    if float(cond["pooled_realised_ratio"]) >= float(cond["level"]) - tolerance:
        return "PARTIAL"
    return "FAILED_REWIRING"


def _variant(p: tuple[Any, ...] | None, tag: str) -> str:
    if p is None:
        return "clean-timing" if tag == "cost" else "clean"
    return f"{p[0]}-{round(1000 * float(p[1]))}-s{int(p[2])}"


def _graph_job() -> Job:
    return Job(
        job_id=E2_OP,
        experiment_id="E2-TOPO",
        operation=cast(Any, "graph_build"),  # graph construction is not a plan job operation
        stage="dev",
        model_id="e2_topo_graphs",
        feature_set="TX",
        fold="F3",
        seed=404,
        config_ref="protocol:e2_topo",
        graph_variant="p2_max_rewired",
        device="cpu",
        tag="graph",
        required_authorization="main_experiment",
        depends_on=(),
        expected_outputs=(),
        perturbation=None,
    )


def _e2_protocol_hash(root: Path) -> str:
    import yaml

    from elliptic_gnn.config.freeze import BOUND_FILES

    pol = yaml.safe_load((Path(root) / BOUND_FILES["protocol_policies"]).read_text(encoding="utf-8"))
    return config_hash(pol["e2_topo_protocol"])


#: Fields fixed by the child's model ID (DirectionalConfig validators); every other field is inherited.
INHERITANCE_FIXED = ("model_id", "proxy_mode", "fusion")


def inheritance_policy(root: Path) -> dict[str, str]:
    import yaml

    from elliptic_gnn.config.freeze import BOUND_FILES

    pol = yaml.safe_load((Path(root) / BOUND_FILES["protocol_policies"]).read_text(encoding="utf-8"))
    return dict(pol["hpo_selection"]["inheritance"])


def inherited_config(
    child: str, parent: str, parent_entry: dict[str, Any], seed: int, policy: dict[str, str]
) -> Any:
    """The parent's selected configuration (TX, this seed) under the child's model ID (frozen inheritance
    policy).

    Only the fields fixed by the model ID may differ; anything else is refused."""
    from elliptic_gnn.experiments.main_campaign import adapt_selected_config
    from elliptic_gnn.models.config import config_for

    if policy.get(child) != parent:
        raise IntegrityError(f"{child}: the frozen inheritance policy does not name {parent} as its parent")
    base = adapt_selected_config(parent, parent_entry, "TX", seed).model_dump(mode="json")
    cfg = config_for(child, **{k: v for k, v in base.items() if k not in INHERITANCE_FIXED})
    got = cfg.model_dump(mode="json")
    diff = sorted(k for k in set(base) | set(got) if k not in INHERITANCE_FIXED and base.get(k) != got.get(k))
    if diff:
        raise IntegrityError(
            f"{child}: inherited configuration differs from the parent's selected configuration {diff}"
        )
    return cfg


def _main_slots(root: Path) -> dict[tuple[str, int], dict[str, Any]]:
    path = Path(root) / "artifacts" / "manifests" / "main" / f"main_development_summary_{MAIN_CAMPAIGN}.json"
    if not path.is_file():
        return {}
    body = json.loads(path.read_text(encoding="utf-8"))
    if config_hash({k: v for k, v in body.items() if k != "manifest_sha256"}) != body.get("manifest_sha256"):
        raise IntegrityError("main development summary manifest self-hash mismatch")
    return {
        (r["model_id"], r["seed"]): r for r in body["slots"] if r["feature_set"] == "TX" and r["eligible"]
    }


def _main_slot_count(root: Path) -> int:
    path = Path(root) / "artifacts" / "manifests" / "main" / f"main_development_summary_{MAIN_CAMPAIGN}.json"
    if not path.is_file():
        return 0
    return sum(bool(r["eligible"]) for r in json.loads(path.read_text(encoding="utf-8"))["slots"])


def phase8_specs(root: Path, campaign_id: str = "FAZ8-CTRL") -> list[OpSpec]:
    """Graph, training and inference operations in frozen plan order (numbers G001, T001.., I001..)."""
    from elliptic_gnn.experiments.campaign_kinds import CAMPAIGN_KINDS
    from elliptic_gnn.experiments.main_campaign import adapt_selected_config, load_selection
    from elliptic_gnn.experiments.plan import load_plan

    kind = CAMPAIGN_KINDS[PHASE]
    assert kind.selection_campaign is not None
    sel = load_selection(root, kind.selection_campaign)
    plan = load_plan(root)
    policy = inheritance_policy(root)
    specs: list[OpSpec] = [
        OpSpec(
            E2_OP,
            "graph_build",
            "G001",
            _graph_job(),
            campaign_id=campaign_id,
            graph_variant="p2_max_rewired",
            cfg_hash=_e2_protocol_hash(root),
        )
    ]
    trains = [j for j in plan.jobs if j.experiment_id in kind.experiments and j.operation == "train"]
    control_ops: dict[tuple[str, int], str] = {}
    for i, j in enumerate(trains, start=1):
        kind_ref, parent = j.config_ref.split(":")
        entry = sel["models"][parent]
        if kind_ref == "selected":
            cfg = adapt_selected_config(parent, entry, "TX", j.seed)
        elif kind_ref == "inherits":
            cfg = inherited_config(j.model_id, parent, entry, j.seed, policy)
        else:  # pragma: no cover - the frozen plan has no other reference kind
            raise IntegrityError(f"{j.job_id}: unknown configuration reference {j.config_ref}")
        deps = tuple(d for d in j.depends_on)
        specs.append(
            OpSpec(
                j.job_id,
                "train",
                f"T{i:03d}",
                j,
                cfg,
                entry["selected_candidate"],
                depends_on=deps,
                graph_variant=j.graph_variant,
                campaign_id=campaign_id,
                cfg_hash=cfg.config_hash(),
            )
        )
        if j.graph_variant == "clean":
            control_ops[(j.model_id, j.seed)] = j.job_id
    main = _main_slots(root)
    infs = [j for j in plan.jobs if j.experiment_id in kind.experiments and j.operation == "inference"]
    for i, j in enumerate(infs, start=1):
        key = (j.model_id, j.seed)
        if key in control_ops:
            ref, cfg_h = (
                f"control:{control_ops[key]}",
                next(s.cfg_hash for s in specs if s.op_id == control_ops[key]),
            )
        elif key in main:
            ref, cfg_h = f"main:{main[key]['slot_id']}", main[key]["config_hash"]
        else:
            ref, cfg_h = f"missing:{j.model_id}:s{j.seed}", "0" * 64
        p = tuple(j.perturbation) if j.perturbation else None
        specs.append(
            OpSpec(
                j.job_id,
                "inference",
                f"I{i:03d}",
                j,
                None,
                None,
                ref,
                ref,
                p,
                _variant(p, j.tag),
                depends_on=(f"checkpoint:{ref}",),
                campaign_id=campaign_id,
                cfg_hash=cfg_h,
            )
        )
    return specs


def _identity(spec: OpSpec, h: dict[str, Any]) -> RunIdentity:
    return RunIdentity(
        experiment_id=spec.job.experiment_id,
        stage=STAGES["dev"],
        model_id=spec.job.model_id,
        feature_set=spec.job.feature_set,
        fold=spec.job.fold,
        seed=spec.job.seed,
        config_hash=spec.cfg_hash,
        dataset_hash=h["dataset_manifest_sha256"],
        split_manifest_hash=h["partition_manifest_sha256"],
        graph_variant=spec.graph_variant.replace("_", "-"),
    )


def operation_run_keys(root: Path) -> dict[str, str]:
    """Frozen ledger run key of every FAZ 8 operation (cross-version classification of DEV attempts)."""
    h = campaign_hashes(root, require_freeze=False)
    return {s.op_id: _identity(s, h).run_key() for s in phase8_specs(root, "provenance")}


# ---------------------------------------------------------------- live identity, checkpoints, dependencies
def _file_sha(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def phase8_hashes(root: Path, *, require_freeze: bool = True) -> dict[str, Any]:
    from elliptic_gnn.config.freeze import BOUND_FILES, FREEZE_MANIFEST
    from elliptic_gnn.experiments.cross_version import compatibility_chain, previous_freeze_path
    from elliptic_gnn.experiments.main_campaign import _scaler_tables, load_selection

    root = Path(root)
    h: dict[str, Any] = dict(campaign_hashes(root, require_freeze=require_freeze))
    _, _, h["scaler_manifest_sha256"], h["proxy_scaler_manifest_sha256"] = _scaler_tables(root)
    try:
        h["selection_manifest_sha256"] = load_selection(root, "FAZ7A-HPO")["manifest_sha256"]
    except IntegrityError:
        h["selection_manifest_sha256"] = None
    for key, name in (
        ("main_checkpoint_manifest_sha256", "main_checkpoint_manifest"),
        ("main_threshold_manifest_sha256", "validation_threshold_manifest"),
    ):
        p = root / "artifacts" / "manifests" / "main" / f"{name}_{MAIN_CAMPAIGN}.json"
        h[key] = json.loads(p.read_text(encoding="utf-8"))["manifest_sha256"] if p.is_file() else None
    h["perturbation_manifest_sha256"] = _file_sha(root / BOUND_FILES["perturbation_manifest"])
    h["sp_manifest_sha256"] = _file_sha(root / BOUND_FILES["sp_permutation_manifest"])
    pending = not require_freeze and not (root / FREEZE_MANIFEST).is_file()
    chain = compatibility_chain(root, head=previous_freeze_path() if pending else None)
    h["compatibility_chain_head_sha256"] = chain["head_record_sha256"] if chain["passed"] else None
    return h


def load_phase8_authorization(root: Path, campaign_id: str) -> OperationsAuthorization | None:
    path = Path(root) / AUTH_DIR / f"{campaign_id}.json"
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("schema_id") != "operations-campaign-authorization/v1":
        raise CampaignAuthorizationError("CAMPAIGN_TYPE", f"{campaign_id} is not an operations authorisation")
    return OperationsAuthorization.model_validate(raw)


def _verified(run_dir: Path) -> tuple[dict[str, Any] | None, str | None]:
    from elliptic_gnn.experiments.hpo_campaign import _verified_record

    return _verified_record(run_dir.parents[1], run_dir)


def resolve_checkpoint(
    root: Path, campaign_id: str, ref: str, specs: list[OpSpec] | None = None
) -> dict[str, Any] | None:
    """Verified checkpoint source of an inference reference (main slot or completed control operation)."""
    root = Path(root)
    kind, _, ident = ref.partition(":")
    if kind == "main":
        slot = next((r for r in _main_slots(root).values() if r["slot_id"] == ident), None)
        if slot is None:
            return None
        run_dir = root / slot["run_dir"]
        rec, why = _verified(run_dir)
        if rec is None or why or rec["checkpoint"]["sha256"] != slot["checkpoint_sha256"]:
            return None
        thr = slot["thresholds"]
        return {
            "run_dir": run_dir,
            "record": rec,
            "thresholds": {k: thr[k] for k in ("default", "f1_opt", "low_fpr")},
            "threshold_record": thr,
            "clean_pooled_ap": slot["metrics"]["pooled_ap"],
            "source": "main",
        }
    if kind == "control":
        spec = next((s for s in (specs or phase8_specs(root, campaign_id)) if s.op_id == ident), None)
        if spec is None:
            return None
        h = campaign_hashes(root, require_freeze=False)  # identity fields only
        with Ledger(root / LEDGER_FILE) as ledger:
            atts = [
                a for a in ledger.attempts(_identity(spec, h).run_key()) if a.status == RunStatus.COMPLETED
            ]
        if len(atts) != 1:
            return None
        run_dir = attempt_dir(root, campaign_id, spec, atts[0])  # type: ignore[arg-type]
        rec, why = _verified(run_dir)
        if rec is None or why:
            return None
        thr = rec["metrics"]["thresholds"]
        return {
            "run_dir": run_dir,
            "record": rec,
            "thresholds": {k: thr[k] for k in ("default", "f1_opt", "low_fpr")},
            "threshold_record": thr,
            "clean_pooled_ap": rec["metrics"]["pooled_ap"],
            "source": "control",
        }
    return None


def satisfied_dependencies(root: Path, campaign_id: str, specs: list[OpSpec]) -> frozenset[str]:
    from elliptic_gnn.experiments.e2_topo import verify_e2_graphs
    from elliptic_gnn.experiments.main_campaign import adapt_selected_config, load_selection

    out: set[str] = set()
    try:
        sel = load_selection(root, "FAZ7A-HPO")
        for m, e in sel["models"].items():
            try:
                adapt_selected_config(m, e, "TX", 42)
                out.add(f"selection:{m}")
            except IntegrityError:
                continue
    except IntegrityError:
        pass
    if verify_e2_graphs(root)["passed"]:
        out.add(E2_DEP)
    for ref in sorted({s.checkpoint_ref for s in specs if s.checkpoint_ref}):
        if resolve_checkpoint(root, campaign_id, ref, specs) is not None:
            out.add(f"checkpoint:{ref}")
    return frozenset(out)


def phase8_context(
    root: Path, auth: OperationsAuthorization, specs: list[OpSpec], h: dict[str, Any]
) -> OperationsContext:
    from elliptic_gnn.experiments.hpo_continuation import _context_event

    keys = {_identity(s, h).run_key(): s for s in specs}
    experiments = {s.job.experiment_id for s in specs}
    attempted: set[str] = set()
    completed: set[str] = set()
    consumed = {"graph_build": 0, "train": 0, "inference": 0}
    issued = auth.issued_hash()
    with Ledger(Path(root) / LEDGER_FILE) as ledger:
        for rec in ledger.attempts():
            if rec.identity.stage.value != "dev" or rec.identity.experiment_id not in experiments:
                continue
            spec = keys.get(rec.run_key)
            if spec is None:
                raise IntegrityError(
                    f"ledger attempt {rec.attempt_id} is not an operation of {auth.campaign_id}"
                )
            attempted.add(spec.op_id)
            if rec.status == RunStatus.COMPLETED:
                completed.add(spec.op_id)
            if (_context_event(ledger, rec.attempt_id) or {}).get("authorization_sha256") == issued:
                consumed[spec.operation] += 1
    live = {
        k: h.get(k)
        for k in (
            "protocol_freeze_sha256",
            "compatibility_chain_head_sha256",
            "plan_sha256",
            "matrix_sha256",
            "selection_manifest_sha256",
            "main_checkpoint_manifest_sha256",
            "main_threshold_manifest_sha256",
            "perturbation_manifest_sha256",
            "sp_manifest_sha256",
            "source_fingerprint",
            "environment_fingerprint",
            "dataset_manifest_sha256",
            "graph_artifact_root",
            "graph_index_sha256",
            "scaler_manifest_sha256",
            "proxy_scaler_manifest_sha256",
        )
    }
    return OperationsContext(
        live,
        satisfied_dependencies(root, auth.campaign_id, specs),
        frozenset(attempted),
        frozenset(completed),
        consumed,
    )


def _require_versions(root: Path) -> None:
    from elliptic_gnn.experiments.main_campaign import _require_versions as req

    req(root)


# ---------------------------------------------------------------- authorisation lifecycle
def create_phase8_authorization(
    root: Path,
    campaign_id: str,
    *,
    approval_statement: str,
    approval_reference: str,
    op_ids: list[str] | None = None,
    valid_hours: float = 72.0,
    now: datetime | None = None,
) -> Path:
    from elliptic_gnn.infrastructure.provenance import require_clean_for_campaign

    root = Path(root).resolve()
    path = root / AUTH_DIR / f"{campaign_id}.json"
    if path.exists():
        raise IntegrityError(f"{path.name} exists; an authorisation is never overwritten")
    _require_versions(root)
    require_clean_for_campaign(root, runtime_paths(campaign_id))
    specs = phase8_specs(root, campaign_id)
    by = {s.op_id: s for s in specs}
    chosen = [by[o] for o in op_ids] if op_ids is not None else specs
    missing = [s.op_id for s in chosen if s.checkpoint_ref and s.checkpoint_ref.startswith("missing:")]
    if missing:
        raise IntegrityError(f"operations without a checkpoint source: {missing[:3]}")
    h = phase8_hashes(root)
    deps = satisfied_dependencies(root, campaign_id, specs)
    # every dependency (selection, E2-TOPO graphs, checkpoint sources) must already be satisfied:
    # graph, training and
    # inference are authorised separately and in that order; nothing is authorised against a future artifact
    unmet = sorted({d for s in chosen for d in s.depends_on} - deps)
    if unmet:
        raise IntegrityError(f"dependencies not satisfied at authorisation: {unmet[:5]}")
    ops = []
    for s in chosen:
        ck = None
        if s.checkpoint_ref:
            src = resolve_checkpoint(root, campaign_id, s.checkpoint_ref, specs)
            if src is None:  # pragma: no cover - excluded by the dependency check above
                raise IntegrityError(f"{s.op_id}: checkpoint {s.checkpoint_ref} does not verify")
            ck = src["record"]["checkpoint"]["sha256"]
        ops.append(
            {
                **s.binding(),
                "op_id": s.op_id,
                "checkpoint_ref": s.checkpoint_ref,
                "checkpoint_sha256": ck,
                "threshold_ref": s.threshold_ref,
                "depends_on": list(s.depends_on),
            }
        )
    issued = (now or datetime.now(tz=UTC)).replace(microsecond=0)
    auth = seal_operations(
        {
            "campaign_id": campaign_id,
            "approved_phase": PHASE,
            "scope": "main_experiment",
            **{
                k: h[k]
                for k in (
                    "protocol_freeze_sha256",
                    "compatibility_chain_head_sha256",
                    "plan_sha256",
                    "matrix_sha256",
                    "selection_manifest_sha256",
                    "main_checkpoint_manifest_sha256",
                    "main_threshold_manifest_sha256",
                    "perturbation_manifest_sha256",
                    "sp_manifest_sha256",
                    "source_fingerprint",
                    "environment_fingerprint",
                    "dataset_manifest_sha256",
                    "graph_artifact_root",
                    "graph_index_sha256",
                    "scaler_manifest_sha256",
                    "proxy_scaler_manifest_sha256",
                )
            },
            "operations": ops,
            "max_graph_builds": sum(o["operation"] == "graph_build" for o in ops),
            "max_training_runs": sum(o["operation"] == "train" for o in ops),
            "max_inference_evals": sum(o["operation"] == "inference" for o in ops),
            "issued_at": issued,
            "expires_at": issued + timedelta(hours=valid_hours),
            "approved_by_user": True,
            "approval_statement": approval_statement,
            "approval_reference": approval_reference,
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as fh:
        fh.write(json.dumps(auth.model_dump(mode="json"), indent=2, sort_keys=True) + "\n")
    return path


def close_phase8_authorization(root: Path, campaign_id: str) -> OperationsAuthorization:
    auth = load_phase8_authorization(root, campaign_id)
    if auth is None:
        raise IntegrityError(f"no operations authorisation {campaign_id}")
    if auth.body_hash() != auth.authorization_sha256:
        raise IntegrityError("operations authorisation was edited without re-sealing")
    closed = seal_operations(
        auth.model_dump(mode="python")
        | {"revoked": True, "closed_at": datetime.now(tz=UTC)}
    )
    (Path(root) / AUTH_DIR / f"{campaign_id}.json").write_text(
        json.dumps(closed.model_dump(mode="json"), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return closed


def _setup(root: Path, campaign_id: str) -> tuple[OperationsAuthorization, list[OpSpec], dict[str, Any]]:
    auth = load_phase8_authorization(root, campaign_id)
    if auth is None:
        raise CampaignAuthorizationError(
            "NO_CAMPAIGN_AUTHORIZATION", f"no operations authorisation {campaign_id}"
        )
    return auth, phase8_specs(root, campaign_id), phase8_hashes(root)


def guard_for(
    root: Path, campaign_id: str
) -> tuple[OperationsGuard, OperationsAuthorization, list[OpSpec], dict[str, Any]]:
    auth, specs, h = _setup(root, campaign_id)
    return OperationsGuard(auth, phase8_context(root, auth, specs, h)), auth, specs, h


# ---------------------------------------------------------------- bodies
def graph_job_body(
    root: Path, spec: OpSpec, run_dir: Path, attempt_id: str, env: Any, git: Any
) -> tuple[dict[str, Any], list[str]]:
    from elliptic_gnn.experiments.e2_topo import build_e2_graphs

    t0 = time.perf_counter()
    body = build_e2_graphs(root)
    if body["status"] != "COMPLETE":
        raise IntegrityError(f"E2-TOPO graph construction FAILED: {body['failures'][:3]} (no fallback)")
    record = {
        "status": "COMPLETED",
        "operation": "graph_build",
        "op_id": spec.op_id,
        "attempt_id": attempt_id,
        "e2_manifest_sha256": body["manifest_sha256"],
        "pooled_achieved_ratio": body["pooled_edge_weighted_achieved_ratio"],
        "snapshots": [
            {
                k: r.get(k)
                for k in (
                    "snapshot",
                    "status",
                    "n_edges",
                    "achieved_ratio",
                    "attempts",
                    "accepted_swaps",
                    "original_sha256",
                    "rewired_sha256",
                )
            }
            for r in body["snapshots"]
        ],
        "wall_s": time.perf_counter() - t0,
    }
    return record, ["run_record.json"]


def perturbation_checks(
    fold: Any, reference: dict[int, tuple[Any, Any]], perturbation: tuple[Any, ...]
) -> dict[str, Any]:
    """Integrity of the active perturbed validation graphs against the clean graphs (FAZ 8 §10).

    P1: every active edge is a clean edge (deletion only), degrees never increase. P2: every node keeps its
    in- and out-degree. Both: proxies were recomputed on the active graph (proxy source hash = active edge
    hash). Records the realised edge fraction, channel availability and proxy distribution change per step."""
    from elliptic_gnn.models.data import edge_index_sha256

    ptype = perturbation[0]
    per: dict[str, Any] = {}
    for s in fold.split("val"):
        clean, clean_r = reference[s.step]
        n = s.n_nodes
        act = np.asarray(s.edge_index, dtype=np.int64)
        cl = np.asarray(clean, dtype=np.int64)
        deg = {
            k: (np.bincount(cl[i], minlength=n), np.bincount(act[i], minlength=n))
            for k, i in (("out", 0), ("in", 1))
        }
        ck, ak = set((cl[0] * n + cl[1]).tolist()), set((act[0] * n + act[1]).tolist())
        if ptype == "P1":
            ok = ak <= ck and all(bool((a <= c).all()) for c, a in deg.values())
        else:
            ok = act.shape == cl.shape and all(bool(np.array_equal(c, a)) for c, a in deg.values())
        entry: dict[str, Any] = {
            "edges_clean": int(cl.shape[1]),
            "edges_active": int(act.shape[1]),
            "clean_edges_replaced_or_removed": float(len(ck - ak) / max(1, len(ck))),
            "degree_rule_holds": ok,
            "incoming_available_clean": float((deg["in"][0] > 0).mean()) if n else 0.0,
            "incoming_available_active": float((deg["in"][1] > 0).mean()) if n else 0.0,
            "outgoing_available_clean": float((deg["out"][0] > 0).mean()) if n else 0.0,
            "outgoing_available_active": float((deg["out"][1] > 0).mean()) if n else 0.0,
        }
        if s.proxies is not None:
            entry["proxies_recomputed_on_active_graph"] = s.proxy_source_sha256 == edge_index_sha256(act)
            entry["proxy_mean_clean"] = np.asarray(clean_r, dtype=np.float64).mean(axis=0).tolist()
            entry["proxy_mean_active"] = np.asarray(s.proxies, dtype=np.float64).mean(axis=0).tolist()
            entry["proxy_sd_clean"] = np.asarray(clean_r, dtype=np.float64).std(axis=0).tolist()
            entry["proxy_sd_active"] = np.asarray(s.proxies, dtype=np.float64).std(axis=0).tolist()
            ok = ok and entry["proxies_recomputed_on_active_graph"]
        if not ok:
            raise IntegrityError(f"step {s.step}: {ptype} perturbation integrity failed {entry}")
        per[str(s.step)] = entry
    return {"ptype": ptype, "passed": True, "snapshots": per}


def inference_job_body(
    root: Path, spec: OpSpec, run_dir: Path, attempt_id: str, env: Any, git: Any
) -> tuple[dict[str, Any], list[str]]:
    """Frozen checkpoint on the (perturbed) F3 validation graph with frozen clean thresholds; no training."""
    import torch

    from elliptic_gnn.config.freeze import BOUND_FILES
    from elliptic_gnn.evaluation.metrics import evaluate
    from elliptic_gnn.evaluation.predictions import PredictionArtifactMeta, save_predictions
    from elliptic_gnn.experiments.campaign_runner import _expected_identity, _fold_checks, sp_manifest_check
    from elliptic_gnn.experiments.pilot_runner import TimedSource, _alignment, _gate_extras
    from elliptic_gnn.infrastructure.resources import ResourceMonitor
    from elliptic_gnn.models.adapter import AdapterRequest, build_fold
    from elliptic_gnn.models.pipeline_source import PipelineArtifactSource
    from elliptic_gnn.models.proposed import DirectionalModel
    from elliptic_gnn.training.checkpoints import load_checkpoint
    from elliptic_gnn.training.runner import benchmark_inference

    assert spec.checkpoint_ref is not None
    src = resolve_checkpoint(root, spec.campaign_id, spec.checkpoint_ref)
    if src is None:
        raise IntegrityError(f"{spec.op_id}: checkpoint {spec.checkpoint_ref} does not verify")
    rec = src["record"]
    meta_path = src["run_dir"] / rec["checkpoint"]["meta_file"]
    expected = {
        "model_id": spec.job.model_id,
        "feature_set": "TX",
        "fold": "F3",
        "config_hash": spec.cfg_hash,
        "seed": spec.job.seed,
    }
    model: Any = load_checkpoint(meta_path, expected=expected)[0]
    cfg = model.config
    uses_proxies = bool(getattr(cfg, "uses_proxies", False))
    sp = getattr(cfg, "proxy_mode", None) == "gate_shuffled"
    t_all = time.perf_counter()
    inner = PipelineArtifactSource(root, purpose=f"phase8 {spec.campaign_id} {spec.op_id}")
    source = TimedSource(inner)
    try:
        t0 = time.perf_counter()
        fold = build_fold(
            source,
            AdapterRequest(
                "F3",
                "TX",
                with_proxies=uses_proxies,
                purpose="pilot",
                perturbation=spec.perturbation,
                sp_model_seed=spec.job.seed if sp else None,
            ),
            _expected_identity(root, inner, "F3", "TX", uses_proxies),
        )
        fold_s = time.perf_counter() - t0
        checks = _fold_checks(root, inner, fold, spec)  # type: ignore[arg-type]
        reference = (
            {
                s.step: (
                    inner.topology(s.step).edge_index,
                    inner.proxies("F3", "TX", s.step).r if uses_proxies else None,
                )
                for s in fold.split("val")
            }
            if spec.perturbation
            else {}
        )
    finally:
        inner.close()
    graph_checks = perturbation_checks(fold, reference, spec.perturbation) if spec.perturbation else None
    device = "cuda" if spec.job.device == "cuda" else None
    if device:
        torch.cuda.reset_peak_memory_stats()
    with ResourceMonitor(device=device, sample_interval_s=0.02) as mon:
        val = model.predict(fold, "val")
    sp_check = (
        sp_manifest_check(root, model, spec.job.seed, "F3", "TX", [s.step for s in fold.split("val")])
        if sp
        else None
    )
    alignment = _alignment(val, fold)
    if not all(v for k, v in alignment.items() if k != "rows"):
        raise IntegrityError(f"{spec.op_id}: prediction alignment failed {alignment}")
    ck_sha = rec["checkpoint"]["sha256"]
    trec = src["threshold_record"]
    if trec.get("bound_checkpoint_sha256", trec.get("checkpoint_sha256")) != ck_sha:
        raise IntegrityError(f"{spec.op_id}: frozen thresholds are not bound to this checkpoint")
    thr = {k: (float("inf") if v is None else float(v)) for k, v in src["thresholds"].items()}
    report = evaluate(val, thr)
    pred_sha = save_predictions(
        run_dir / "predictions_val.npz",
        val,
        PredictionArtifactMeta(
            experiment_id=spec.job.experiment_id,
            run_id=attempt_id,
            model_id=model.model_id,
            model_seed=cfg.seed,
            fold="F3",
            feature_set="TX",
            split="val",
            score_type=val.score_type,
            threshold_reference="frozen_clean_validation",
            checkpoint_sha256=ck_sha,
            dataset_manifest_sha256=fold.dataset_manifest_sha256,
            graph_artifact_sha256=fold.graph_artifact_root,
            preprocessing_hash=fold.preprocessing_hash,
            perturbation=spec.graph_variant,
            synthetic=False,
            n_rows=int(val.node_ids.size),
        ),
    )
    bench = benchmark_inference(model, fold)
    gates = None
    if isinstance(model, DirectionalModel) and model.config.fusion != "sum":
        diag = model.gate_diagnostics(fold, "val")
        gates = {"validation": diag.validate(), "summary": diag.summary(), "extras": _gate_extras(diag, fold)}
    condition = None
    if spec.perturbation:
        pm = json.loads((Path(root) / BOUND_FILES["perturbation_manifest"]).read_text(encoding="utf-8"))
        name = f"{spec.perturbation[0]}/rho={spec.perturbation[1]}/seed={spec.perturbation[2]}"
        condition = next((c for c in pm["conditions"] if c["condition"] == name), None)
        if condition is None:
            raise IntegrityError(
                f"{spec.op_id}: perturbation condition {name} is not in the perturbation manifest"
            )
        condition = dict(condition) | {
            "frozen_status": condition_status(condition, float(pm.get("tolerance", 0.02)))
        }
    from elliptic_gnn.models.data import edge_index_sha256

    record = {
        "status": "COMPLETED",
        "operation": "inference",
        "op_id": spec.op_id,
        "campaign_id": spec.campaign_id,
        "job_number": spec.number,
        "attempt_id": attempt_id,
        "model_id": model.model_id,
        "seed": cfg.seed,
        "fold": "F3",
        "feature_set": "TX",
        "device_requested": spec.job.device,
        "graph_variant": spec.graph_variant,
        "perturbation": list(spec.perturbation) if spec.perturbation else None,
        "checkpoint_ref": spec.checkpoint_ref,
        "checkpoint_source": src["source"],
        "checkpoint_sha256": ck_sha,
        "config_hash": spec.cfg_hash,
        "threshold_ref": spec.threshold_ref,
        "thresholds": src["threshold_record"],
        "clean_pooled_ap": src["clean_pooled_ap"],
        "perturbation_condition": condition,
        "perturbation_checks": graph_checks,
        "sp_permutations": sp_check,
        "active_graph_sha256": {str(s.step): edge_index_sha256(s.edge_index) for s in fold.split("val")},
        "fold_checks": checks,
        "prediction_alignment": alignment,
        "metrics": {
            "pooled_ap": report.pooled_ap,
            "macro_snapshot_ap": report.macro_ap,
            "roc_auc": report.pooled_roc_auc,
            "per_snapshot_ap": {str(k): v for k, v in report.per_snapshot_ap.items()},
            "excluded_snapshots": {str(k): v for k, v in report.excluded_snapshots.items()},
            "n_labelled": report.n_labelled,
            "at_threshold": report.threshold_metrics,
            "note": "frozen clean-validation thresholds; no retuning on perturbed graphs",
        },
        "predictions": {
            "file": "predictions_val.npz",
            "sha256": pred_sha,
            "bytes": (run_dir / "predictions_val.npz").stat().st_size,
        },
        "gates": gates,
        "resources": {
            **dict(source.timings),
            "fold_construction_s": fold_s,
            "validation_predict_wall_s": mon.report.wall_time_s,
            "process_os_peak_rss_bytes": mon.report.os_peak_rss_bytes,
            "gpu_peak_allocated_bytes": mon.report.gpu_peak_allocated_bytes,
            "gpu_peak_reserved_bytes": mon.report.gpu_peak_reserved_bytes,
            "inference_benchmark": bench,
            "end_to_end_job_wall_s": time.perf_counter() - t_all,
        },
        "counts_as_training_fit": False,
    }
    return record, ["predictions_val.npz", "run_record.json"]


# ---------------------------------------------------------------- execution
def live_binding(root: Path, campaign_id: str, spec: OpSpec, specs: list[OpSpec]) -> dict[str, Any]:
    """The live identity of one operation, including the hash of its (verified) checkpoint source."""
    binding = spec.binding()
    if spec.checkpoint_ref:
        src = resolve_checkpoint(root, campaign_id, spec.checkpoint_ref, specs)
        binding["checkpoint_sha256"] = src["record"]["checkpoint"]["sha256"] if src else None
    return binding


def phase8_dry_run(root: Path, campaign_id: str) -> dict[str, Any]:
    """Guard decision for every authorised operation; executes nothing."""
    from collections import Counter

    guard, auth, specs, _ = guard_for(Path(root).resolve(), campaign_id)
    by = {s.op_id: s for s in specs}
    out: dict[str, Counter[str]] = {}
    for op in auth.operations:
        try:
            guard.authorize(op.op_id, binding=live_binding(root, campaign_id, by[op.op_id], specs))
            code = "WOULD_EXECUTE"
        except CampaignAuthorizationError as exc:
            code = exc.code
        out.setdefault(op.operation, Counter())[code] += 1
    return {k: dict(v) for k, v in out.items()} | {"executes": "nothing"}


def run_phase8_op(
    root: Path,
    campaign_id: str,
    op_id: str,
    body: Callable[..., tuple[dict[str, Any], list[str]]] | None = None,
) -> tuple[int, dict[str, Any]]:
    from elliptic_gnn.experiments.campaign_runner import train_job_body

    root = Path(root).resolve()
    try:
        guard, auth, specs, h = guard_for(root, campaign_id)
    except CampaignAuthorizationError as exc:
        return EXIT_SYSTEMIC, {"op": op_id, "status": "DENIED", "code": exc.code, "reason": str(exc)}
    spec = next((s for s in specs if s.op_id == op_id), None)
    if spec is None:
        return EXIT_SYSTEMIC, {
            "op": op_id,
            "status": "DENIED",
            "code": "JOB",
            "reason": "not a FAZ 8 operation",
        }
    binding = live_binding(root, campaign_id, spec, specs)
    try:
        _, grant = guard.authorize(op_id, binding=binding)
    except CampaignAuthorizationError as exc:
        return EXIT_SYSTEMIC, {"op": op_id, "status": "DENIED", "code": exc.code, "reason": str(exc)}
    bodies: dict[str, Callable[..., tuple[dict[str, Any], list[str]]]] = {
        "graph_build": graph_job_body,
        "train": train_job_body,
        "inference": inference_job_body,
    }
    chosen = body or bodies[spec.operation]
    with Ledger(root / LEDGER_FILE) as ledger:
        return execute_authorized_job(
            root,
            ledger,
            cast(Any, spec),
            grant,
            h,
            authorization_sha256=auth.issued_hash(),
            paths_campaign=campaign_id,
            job_dir=root / spec.destination(),
            extra_context={
                "campaign_kind": PHASE,
                "operation": spec.operation,
                "op_id": spec.op_id,
                "checkpoint_ref": spec.checkpoint_ref,
                "perturbation": binding["perturbation"],
            },
            body=chosen,
            identity=_identity(spec, h),
        )


def execute_phase8(
    root: Path,
    campaign_id: str,
    *,
    timeout_s: float = 7200.0,
    command: list[str] | None = None,
    progress_every: int = 25,
    log: Callable[[str], None] = print,
) -> list[dict[str, Any]]:
    """Run the authorised operations in authorisation order (graph, training, inference), one process each."""
    from elliptic_gnn.experiments.numerical_validation import MAX_NUMERICAL_FAILURES
    from elliptic_gnn.infrastructure.provenance import require_clean_for_campaign

    root = Path(root).resolve()
    _require_versions(root)
    require_clean_for_campaign(root, runtime_paths(campaign_id))
    auth, specs, h = _setup(root, campaign_id)
    by = {s.op_id: s for s in specs}
    results: list[dict[str, Any]] = []
    executed = numerical = 0
    t0 = time.perf_counter()
    for op in auth.operations:
        spec = by[op.op_id]
        with Ledger(root / LEDGER_FILE) as ledger:
            atts = ledger.attempts(_identity(spec, h).run_key())
        if atts:
            done = any(a.status == RunStatus.COMPLETED for a in atts)
            results.append(
                {
                    "op": spec.number,
                    "op_id": op.op_id,
                    "status": "ALREADY_COMPLETED" if done else "NOT_RETRIED",
                }
            )
            continue
        entry = launch_job_process(
            root,
            campaign_id,
            cast(Any, spec),
            h,
            ["phase8-run", "--campaign", campaign_id, "--op", op.op_id],
            timeout_s=timeout_s,
            command=command,
            identity=_identity(spec, h),
        )
        entry["operation"] = op.operation
        executed += 1
        results.append(entry)
        if executed % progress_every == 0:
            log(f"progress: {executed} executed, {time.perf_counter() - t0:.0f} s elapsed")
        if entry["status"] in ("FAILED_SYSTEMIC", "FAILED_TIMEOUT"):
            log(f"{entry['status']} at {op.op_id}: campaign stopped")
            break
        numerical += entry["numerical_failure"]
        if numerical >= MAX_NUMERICAL_FAILURES:
            results.append({"status": "REVIEW_REQUIRED", "numerical_failures": numerical})
            break
    return results


def phase8_status(root: Path, campaign_id: str) -> dict[str, Any]:
    root = Path(root).resolve()
    auth, specs, h = _setup(root, campaign_id)
    by = {s.op_id: s for s in specs}
    counts: dict[str, dict[str, int]] = {}
    with Ledger(root / LEDGER_FILE) as ledger:
        for op in auth.operations:
            c = counts.setdefault(
                op.operation,
                {"authorized": 0, "completed": 0, "failed": 0, "aborted": 0, "never_attempted": 0},
            )
            c["authorized"] += 1
            atts = ledger.attempts(_identity(by[op.op_id], h).run_key())
            if not atts:
                c["never_attempted"] += 1
            for a in atts:
                k = {"COMPLETED": "completed", "FAILED": "failed", "ABORTED": "aborted"}.get(a.status.value)
                if k:
                    c[k] += 1
    return {
        "campaign_id": campaign_id,
        "counts": counts,
        "revoked": auth.revoked,
        "closed_at": str(auth.closed_at) if auth.closed_at else None,
    }


# ---------------------------------------------------------------- aggregation
def _finite(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _finite(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_finite(v) for v in obj]
    return obj


def aggregate_phase8(root: Path, campaign_id: str) -> dict[str, Any]:
    from elliptic_gnn.experiments.cross_version import job_provenance, load_authorities
    from elliptic_gnn.experiments.main_campaign import _threshold_check

    root = Path(root).resolve()
    auth, specs, h = _setup(root, campaign_id)
    by = {s.op_id: s for s in specs}
    authorities = load_authorities(root)
    rows: list[dict[str, Any]] = []
    with Ledger(root / LEDGER_FILE) as ledger:
        for op in auth.operations:
            s = by[op.op_id]
            atts = ledger.attempts(_identity(s, h).run_key())
            row: dict[str, Any] = {
                "op_id": op.op_id,
                "operation": op.operation,
                "experiment_id": s.job.experiment_id,
                "model_id": s.job.model_id,
                "seed": s.job.seed,
                "graph_variant": s.graph_variant,
                "perturbation": list(s.perturbation) if s.perturbation else None,
                "historical_attempts": [a.status.value for a in atts],
                "eligible": False,
                "reasons": [],
            }
            done = [a for a in atts if a.status == RunStatus.COMPLETED]
            if not atts:
                row["status"] = "NEVER_ATTEMPTED"
            elif len(done) > 1:
                row["status"], row["reasons"] = "INTEGRITY_FAILED", ["more than one completed attempt"]
            elif not done:
                row["status"] = atts[-1].status.value
            else:
                a = done[0]
                run_dir = attempt_dir(root, campaign_id, s, a)  # type: ignore[arg-type]
                rec = (
                    json.loads((run_dir / "run_record.json").read_text(encoding="utf-8"))
                    if (run_dir / "run_record.json").is_file()
                    else None
                )
                reasons: list[str] = []
                if rec is None:
                    reasons.append("run record missing")
                else:
                    if op.operation == "train":
                        _, why = _verified(run_dir)
                        reasons += [why] if why else _threshold_check(run_dir, rec)
                    elif op.operation == "inference":
                        p = run_dir / rec["predictions"]["file"]
                        if _file_sha(p) != rec["predictions"]["sha256"]:
                            reasons.append("prediction artifact hash mismatch")
                    ok, why_p, _ = job_provenance(
                        authorities, rec["header"]["context"], a.start_time or a.planned_at, 1
                    )
                    reasons += [] if ok else ["provenance: " + "; ".join(why_p)]
                row |= {
                    "status": "COMPLETED" if not reasons else "INTEGRITY_FAILED",
                    "reasons": reasons,
                    "eligible": not reasons,
                    "attempt_id": a.attempt_id,
                    "run_dir": run_dir.relative_to(root).as_posix(),
                    "record": rec,
                }
            rows.append(row)
    return {
        "campaign_id": campaign_id,
        "rows": rows,
        "summary": summarize_phase8(rows),
        "authorization": auth,
        "hashes": h,
    }


def summarize_phase8(rows: list[dict[str, Any]]) -> dict[str, Any]:
    from elliptic_gnn.statistics.effects import paired_effect, seed_summary
    from elliptic_gnn.statistics.robustness import aggregate_realisations, robustness_summary

    ok = [r for r in rows if r["eligible"]]
    counts: dict[str, dict[str, int]] = {}
    for r in rows:
        counts.setdefault(r["operation"], {}).setdefault(r["status"], 0)
        counts[r["operation"]][r["status"]] += 1
    # controlled training: seed-level clean (or rewired) validation AP
    control: dict[str, Any] = {}
    seeds_ap: dict[str, dict[int, float]] = {}
    for r in ok:
        if r["operation"] != "train":
            continue
        key = f"{r['experiment_id']}/{r['model_id']}"
        seeds_ap.setdefault(key, {})[r["seed"]] = float(r["record"]["metrics"]["pooled_ap"])
    for key, v in sorted(seeds_ap.items()):
        s = seed_summary(v)
        control[key] = {
            "seeds": {str(k): x for k, x in sorted(v.items())},
            "n": s.n,
            "mean": s.mean,
            "sd": s.sd,
            "median": s.median,
            "min": s.minimum,
            "max": s.maximum,
        }
    # robustness: per model seed -> per type -> per level mean over realisations -> RDA
    rob: dict[str, Any] = {}
    per: dict[tuple[str, int, str], dict[float, list[float]]] = {}
    status: dict[tuple[str, int, str], dict[float, str]] = {}
    clean: dict[tuple[str, int], float] = {}
    secondary: dict[tuple[str, str, float], list[dict[str, float | None]]] = {}
    for r in ok:
        if r["operation"] != "inference" or not r["perturbation"]:
            continue
        rec = r["record"]
        ptype, level = r["perturbation"][0], float(r["perturbation"][1])
        per.setdefault((r["model_id"], r["seed"], ptype), {}).setdefault(level, []).append(
            float(rec["metrics"]["pooled_ap"])
        )
        st = (rec.get("perturbation_condition") or {}).get("frozen_status", "FAILED_REWIRING")
        prev = status.setdefault((r["model_id"], r["seed"], ptype), {}).get(level)
        status[(r["model_id"], r["seed"], ptype)][level] = (
            "FAILED_REWIRING" if "FAILED_REWIRING" in (st, prev) else st
        )
        clean[(r["model_id"], r["seed"])] = float(rec["clean_pooled_ap"])
        secondary.setdefault((r["model_id"], ptype, level), []).append(_secondary(rec))
    for (m, seed, ptype), lv in sorted(per.items()):
        if set(lv) != {0.1, 0.25, 0.5} or any(len(x) != 3 for x in lv.values()):
            rob[f"{m}/s{seed}/{ptype}"] = {
                "status": "INCOMPLETE",
                "levels": {str(k): len(x) for k, x in lv.items()},
            }
            continue
        ap = {0.0: clean[(m, seed)], **aggregate_realisations(lv)}
        sm = robustness_summary(ap, condition_status=status[(m, seed, ptype)])
        rob[f"{m}/s{seed}/{ptype}"] = {
            "clean_ap": sm.clean_ap,
            "ap_per_level": {str(k): v for k, v in sm.ap_per_level.items()},
            "absolute_degradation": {str(k): v for k, v in sm.absolute_degradation.items()},
            "relative_degradation": {
                str(k): (v / sm.clean_ap if sm.clean_ap else None) for k, v in sm.absolute_degradation.items()
            },
            "mean_perturbed_ap": sm.mean_perturbed_ap,
            "worst_perturbed_ap": sm.worst_perturbed_ap,
            "rda": sm.rda,
            "rda_status": sm.rda_status,
        }
    models = sorted({k.split("/")[0] for k in rob})
    rob_summary: dict[str, Any] = {}
    for m in models:
        for ptype in ("P1", "P2"):
            ent = {
                int(k.split("/")[1][1:]): v
                for k, v in rob.items()
                if k.startswith(f"{m}/") and k.endswith(f"/{ptype}") and "rda" in v
            }
            if not ent:
                continue
            out = {}
            for metric in ("clean_ap", "mean_perturbed_ap", "worst_perturbed_ap", "rda"):
                vals = {s: float(v[metric]) for s, v in ent.items() if v[metric] is not None}
                if vals:
                    ss = seed_summary(vals)
                    out[metric] = {
                        "n": ss.n,
                        "mean": ss.mean,
                        "sd": ss.sd,
                        "median": ss.median,
                        "min": ss.minimum,
                        "max": ss.maximum,
                        "seeds": {str(k): x for k, x in sorted(vals.items())},
                    }
            for lvl in ("0.1", "0.25", "0.5"):
                vals = {s: float(v["ap_per_level"][lvl]) for s, v in ent.items()}
                ss = seed_summary(vals)
                out[f"ap_{lvl}"] = {"n": ss.n, "mean": ss.mean, "sd": ss.sd}
            rob_summary[f"{m}/{ptype}"] = out
    paired: dict[str, Any] = {}
    for other in ("sage", "dirsage", "dirsage_g", "ri_dirsage_g", "sp_dirsage"):
        for ptype in ("P1", "P2"):
            for metric in ("rda", "mean_perturbed_ap", "clean_ap"):
                a = rob_summary.get(f"ra_dirsage/{ptype}", {}).get(metric, {}).get("seeds")
                b = rob_summary.get(f"{other}/{ptype}", {}).get(metric, {}).get("seeds")
                if a and b and sorted(a) == sorted(b):
                    e = paired_effect({int(k): v for k, v in a.items()}, {int(k): v for k, v in b.items()})
                    paired[f"{ptype}/{metric}/ra_dirsage-{other}"] = {
                        "per_seed": {str(k): v for k, v in e.per_seed.items()},
                        "mean": e.mean,
                        "sd": e.sd,
                        "sign_agreement": e.sign_agreement,
                    }
    cost = {
        r["model_id"]: r["record"]["resources"]
        for r in ok
        if r["operation"] == "inference" and r["graph_variant"] == "clean-timing"
    }
    sec_summary = {}
    for (m, ptype, level), recs in sorted(secondary.items()):
        out = {}
        for k in recs[0]:
            xs = [float(x) for v in recs if (x := v[k]) is not None and np.isfinite(x)]
            out[k] = {"n": len(xs), "mean": float(np.mean(xs)) if xs else None}
        sec_summary[f"{m}/{ptype}/{level}"] = out
    return {
        "label": "DEVELOPMENT / VALIDATION (F3 validation; not test evidence)",
        "status_counts": counts,
        "controlled_training": control,
        "robustness_by_seed": rob,
        "robustness_summary": rob_summary,
        "secondary_metrics_by_level": sec_summary,
        "paired_ra_dirsage": paired,
        "s_cost": cost,
    }


def _secondary(rec: dict[str, Any]) -> dict[str, float | None]:
    """Macro AP, ROC-AUC and the frozen-threshold metrics of one perturbed evaluation."""
    m = rec["metrics"]
    out: dict[str, float | None] = {"macro_snapshot_ap": m["macro_snapshot_ap"], "roc_auc": m["roc_auc"]}
    for name, at in m["at_threshold"].items():
        for k in (
            "f1_illicit",
            "precision",
            "recall",
            "mcc",
            "balanced_accuracy",
            "fpr",
            "fp_per_1000_licit",
        ):
            v = at.get(k)
            out[f"{name}/{k}"] = None if v is None else float(v)
    return out


def write_phase8_manifests(root: Path, campaign_id: str) -> dict[str, Path]:
    from elliptic_gnn.infrastructure.atomic import atomic_write_json

    root = Path(root).resolve()
    agg = aggregate_phase8(root, campaign_id)
    auth: OperationsAuthorization = agg["authorization"]
    rows = agg["rows"]
    common = {
        "campaign_id": campaign_id,
        "label": "DEVELOPMENT / VALIDATION",
        "development_only": True,
        "freeze_record_sha256": agg["hashes"]["protocol_freeze_sha256"],
        "authorization_sha256": auth.issued_hash(),
        "exactly_one_result_per_operation": all(
            r["historical_attempts"].count("COMPLETED") <= 1 for r in rows
        ),
    }
    train = [r for r in rows if r["operation"] == "train"]
    inf = [r for r in rows if r["operation"] == "inference"]
    bodies = {
        "controlled_checkpoint_manifest": common
        | {
            "schema_id": "controlled-checkpoint-manifest/v1",
            "slots": [
                {
                    "op_id": r["op_id"],
                    "experiment_id": r["experiment_id"],
                    "model_id": r["model_id"],
                    "seed": r["seed"],
                    "graph_variant": r["graph_variant"],
                    "status": r["status"],
                    "eligible": r["eligible"],
                    "reasons": r["reasons"],
                    "run_dir": r.get("run_dir"),
                    "checkpoint_sha256": (r.get("record") or {}).get("checkpoint", {}).get("sha256"),
                    "config_hash": (r.get("record") or {}).get("config_hash"),
                    "predictions_sha256": (r.get("record") or {}).get("predictions", {}).get("sha256"),
                }
                for r in train
            ],
        },
        "controlled_threshold_manifest": common
        | {
            "schema_id": "controlled-threshold-manifest/v1",
            "slots": [
                {
                    "op_id": r["op_id"],
                    "model_id": r["model_id"],
                    "seed": r["seed"],
                    "graph_variant": r["graph_variant"],
                    "eligible": r["eligible"],
                    **(
                        {
                            k: (r.get("record") or {}).get("metrics", {}).get("thresholds", {}).get(k)
                            for k in (
                                "default",
                                "f1_opt",
                                "low_fpr",
                                "low_fpr_status",
                                "target_fpr",
                                "validation_fpr_at_low_fpr",
                                "validation_recall_at_low_fpr",
                                "validation_predictions_sha256",
                                "checkpoint_sha256",
                            )
                        }
                    ),
                }
                for r in train
            ],
        },
        "robustness_prediction_manifest": common
        | {
            "schema_id": "robustness-prediction-manifest/v1",
            "entries": [
                {
                    "op_id": r["op_id"],
                    "experiment_id": r["experiment_id"],
                    "model_id": r["model_id"],
                    "seed": r["seed"],
                    "perturbation": r["perturbation"],
                    "graph_variant": r["graph_variant"],
                    "status": r["status"],
                    "eligible": r["eligible"],
                    "run_dir": r.get("run_dir"),
                    "checkpoint_sha256": (r.get("record") or {}).get("checkpoint_sha256"),
                    "predictions_sha256": (r.get("record") or {}).get("predictions", {}).get("sha256"),
                    "perturbation_condition": (r.get("record") or {}).get("perturbation_condition"),
                    "pooled_ap": (r.get("record") or {}).get("metrics", {}).get("pooled_ap"),
                }
                for r in inf
            ],
        },
        "phase8_summary": common
        | {
            "schema_id": "phase8-summary/v1",
            "summary": agg["summary"],
            "rows": [
                {k: v for k, v in r.items() if k != "record"}
                | {
                    "metrics": (r.get("record") or {}).get("metrics"),
                    "resources": (r.get("record") or {}).get("resources"),
                    "gates": (r.get("record") or {}).get("gates"),
                    "training": (r.get("record") or {}).get("training"),
                    "roundtrip": (r.get("record") or {}).get("roundtrip"),
                }
                for r in rows
            ],
        },
    }
    d = root / MANIFEST_DIR
    d.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, body in bodies.items():
        path = d / f"{name}_{campaign_id}.json"
        if path.exists():
            raise IntegrityError(f"{path.name} exists; a FAZ 8 manifest is never overwritten")
        body = _finite(json.loads(json.dumps(body, default=str)))
        body["manifest_sha256"] = config_hash(body)
        atomic_write_json(path, body, overwrite=False)
        out[name] = path
    return out


# ---------------------------------------------------------------- readiness and audit
def phase8_plan_readiness(root: Path, campaign_id: str = "FAZ8-CTRL") -> dict[str, Any]:
    """Executable resolution of the whole FAZ 8 plan; no graph is generated and no model runs."""
    from elliptic_gnn.config.freeze import BOUND_FILES

    root = Path(root)
    specs = phase8_specs(root, campaign_id)
    h = phase8_hashes(root, require_freeze=False)
    problems: list[str] = []
    by_op = {t: [s for s in specs if s.operation == t] for t in ("graph_build", "train", "inference")}
    inf = by_op["inference"]
    rob = [s for s in inf if s.job.experiment_id == "E5-ROB"]
    cost = [s for s in inf if s.job.experiment_id == "S-COST"]
    pm = json.loads((root / BOUND_FILES["perturbation_manifest"]).read_text(encoding="utf-8"))
    conds = {c["condition"]: c for c in pm["conditions"]}
    sp = json.loads((root / BOUND_FILES["sp_permutation_manifest"]).read_text(encoding="utf-8"))["entries"]
    sp_seeds = {e["model_seed"] for e in sp}
    for s in inf:
        ref = s.checkpoint_ref or ""
        if ref.startswith("missing:"):
            problems.append(f"{s.op_id}: no checkpoint source")
        elif ref.startswith("main:") and resolve_checkpoint(root, campaign_id, ref, specs) is None:
            problems.append(f"{s.op_id}: main checkpoint does not verify")
        if (
            s.perturbation
            and f"{s.perturbation[0]}/rho={s.perturbation[1]}/seed={s.perturbation[2]}" not in conds
        ):
            problems.append(f"{s.op_id}: perturbation condition missing")
    for s in by_op["train"]:
        if s.job.model_id == "sp_dirsage" and s.job.seed not in sp_seeds:
            problems.append(f"{s.op_id}: no SP permutation for seed {s.job.seed}")
        if s.job.device != "cuda" or s.job.feature_set != "TX" or s.job.fold != "F3":
            problems.append(f"{s.op_id}: device / feature set / fold outside the frozen policy")
    dests = {s.destination() for s in specs}
    keys = {_identity(s, h).run_key() for s in specs}
    if len(dests) != len(specs) or len(keys) != len(specs):
        problems.append("artifact destinations or ledger run keys are not unique")
    deps = satisfied_dependencies(root, campaign_id, specs)
    sel_missing = sorted({d for s in specs for d in s.depends_on if d.startswith("selection:")} - deps)
    if sel_missing:
        problems.append(f"selection dependencies unmet: {sel_missing}")
    now = datetime.now(tz=UTC).replace(microsecond=0)
    try:
        seal_operations(
            {
                "campaign_id": campaign_id,
                "approved_phase": PHASE,
                "scope": "main_experiment",
                **{
                    k: (h[k] or "0" * 64)
                    for k in (
                        "protocol_freeze_sha256",
                        "plan_sha256",
                        "matrix_sha256",
                        "selection_manifest_sha256",
                        "main_checkpoint_manifest_sha256",
                        "main_threshold_manifest_sha256",
                        "perturbation_manifest_sha256",
                        "sp_manifest_sha256",
                        "source_fingerprint",
                        "environment_fingerprint",
                        "dataset_manifest_sha256",
                        "graph_index_sha256",
                        "scaler_manifest_sha256",
                        "proxy_scaler_manifest_sha256",
                    )
                },
                "compatibility_chain_head_sha256": h["compatibility_chain_head_sha256"],
                "graph_artifact_root": h["graph_artifact_root"],
                "operations": [
                    {
                        **s.binding(),
                        "op_id": s.op_id,
                        "checkpoint_ref": s.checkpoint_ref,
                        "threshold_ref": s.threshold_ref,
                        "depends_on": list(s.depends_on),
                    }
                    for s in specs
                ],
                "max_graph_builds": len(by_op["graph_build"]),
                "max_training_runs": len(by_op["train"]),
                "max_inference_evals": len(inf),
                "issued_at": now,
                "expires_at": now + timedelta(hours=1),
                "approved_by_user": True,
                "approval_statement": "IN-MEMORY READINESS CHECK - never written, grants nothing",
                "approval_reference": "readiness",
            }
        )
        schema_ok = True
    except ValueError as exc:
        schema_ok = False
        problems.append(f"schema cannot represent the plan: {exc}")
    models: dict[str, dict[str, str]] = {}
    for s in by_op["train"]:
        models.setdefault(s.job.experiment_id, {})[s.job.model_id] = s.config_hash[:12]
    final_slots = _main_slot_count(root) + len(by_op["train"])
    return {
        "graph_builds": len(by_op["graph_build"]),
        "training_specs": len(by_op["train"]),
        "robustness_specs": len(rob),
        "cost_specs": len(cost),
        "inference_specs": len(inf),
        "robustness_models": sorted({s.job.model_id for s in rob}),
        "cost_models": sorted({s.job.model_id for s in cost}),
        "perturbation_conditions": sorted({s.graph_variant for s in rob}),
        "controlled_configs": models,
        "main_tx_slots_available": len(_main_slots(root)),
        "final_checkpoint_slots_after_phase8": final_slots,
        "schema_representable": schema_ok,
        "unique_destinations": len(dests),
        "problems": problems,
        "passed": not problems
        and schema_ok
        and len(by_op["train"]) == 25
        and len(rob) == 540
        and len(cost) == 9
        and len(by_op["graph_build"]) == 1,
        "model_execution": "none",
    }


def audit_phase8(root: Path, campaign_id: str) -> dict[str, Any]:
    from elliptic_gnn.config.freeze import verify_freeze_manifest
    from elliptic_gnn.config.loader import load_research_config
    from elliptic_gnn.experiments.cross_version import compatibility_chain
    from elliptic_gnn.experiments.e2_topo import verify_e2_graphs
    from elliptic_gnn.infrastructure.paths import audit_log_path
    from elliptic_gnn.infrastructure.test_access import TestAccessGuard

    root = Path(root).resolve()
    auth, _, h = _setup(root, campaign_id)
    checks: dict[str, dict[str, Any]] = {}
    sealed = auth.body_hash() == auth.authorization_sha256
    if auth.revoked and auth.protocol_freeze_sha256 != h["protocol_freeze_sha256"]:
        # v1.0.5 (ERRATA E-16): historical audit against the original freeze record
        from elliptic_gnn.experiments.historical_audit import historical_binding

        hist = historical_binding(
            root,
            sealed=sealed,
            protocol_freeze_sha256=auth.protocol_freeze_sha256,
            source_fingerprint=auth.source_fingerprint,
            environment_fingerprint=auth.environment_fingerprint,
            compatibility_chain_head_sha256=auth.compatibility_chain_head_sha256,
            revoked=auth.revoked,
            closed_at=auth.closed_at,
        )
        checks["authorization"] = {"passed": hist["passed"], "detail": hist}
    else:
        checks["authorization"] = {
            "passed": sealed and auth.protocol_freeze_sha256 == h["protocol_freeze_sha256"],
            "detail": {"revoked": auth.revoked, "closed_at": str(auth.closed_at)},
        }
    agg = aggregate_phase8(root, campaign_id)
    rows = agg["rows"]
    with Ledger(root / LEDGER_FILE) as ledger:
        open_ = sum(a.status in (RunStatus.PLANNED, RunStatus.RUNNING) for a in ledger.attempts())
        tests = sum(a.identity.stage.value == "test" for a in ledger.attempts())
    if tests:  # v1.0.5: test attempts backed by a final-test authority are legitimate
        from elliptic_gnn.experiments.cross_version import classify_ledger_attempts

        tests -= classify_ledger_attempts(root)["counts"].get("AUTHORIZED_TEST", 0)
    per_op = [len(r["historical_attempts"]) for r in rows]
    checks["ledger"] = {
        "passed": max(per_op, default=0) <= 1 and open_ == 0,
        "detail": {"open": open_, "operations": len(rows)},
    }
    checks["no_test_attempts"] = {"passed": tests == 0, "detail": tests}
    bad = [r["op_id"] for r in rows if r["status"] == "INTEGRITY_FAILED"]
    checks["artifacts_and_provenance"] = {
        "passed": not bad,
        "detail": f"{len(bad)} integrity failures {bad[:3]}",
    }
    if any(o.operation == "graph_build" for o in auth.operations):
        e2 = verify_e2_graphs(root)
        checks["e2_graphs"] = {
            "passed": e2["passed"]
            or not any(r["operation"] == "graph_build" and r["status"] == "COMPLETED" for r in rows),
            "detail": e2.get("problems", [])[:3],
        }
    v = verify_freeze_manifest(root)
    checks["freeze_record"] = {"passed": v["passed"], "detail": v["mismatches"]}
    c = compatibility_chain(root)
    checks["compatibility_chain"] = {"passed": c["passed"], "detail": {"links": len(c["links"])}}
    cfg = load_research_config(root / "configs" / "project.yaml")
    st = TestAccessGuard(
        root,
        audit_log_path(root, cfg.test_access.audit_log),
        root / cfg.test_access.campaign_registry,
        campaigns_allowed=cfg.test_access.campaigns_allowed,
    ).status()
    from elliptic_gnn.experiments.historical_audit import lock_consistent

    checks["final_test_lock"] = {
        "passed": lock_consistent(root, st),  # v1.0.5: LOCKED 0/1 or an authorised final campaign
        "detail": f"{st['state']} {st['campaigns_executed']}/{st['campaigns_allowed']}",
    }
    return {
        "passed": all(x["passed"] for x in checks.values()),
        "checks": checks,
        "status_counts": agg["summary"]["status_counts"],
    }
