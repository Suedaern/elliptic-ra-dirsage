"""Executable FAZ 10 analysis plan, analysis-only authorisation and execution boundary (amendment v1.0.6).

* **Plan** (``final-analysis-plan/v1``, write-once): binds the freeze record, the scientific and statistical
  policy hashes, the FAZ 10 analysis-input manifest, the PF1-PF8 definitions (PF1 resolved from validation
  only), the secondary contrasts, the frozen Method D settings and random seed, the exact analysis operations
  and their output destinations, and the fingerprint of the analysis and statistics implementation. Only
  analysis operations exist; a training, inference, graph-generation, perturbation, threshold or test-access
  operation is refused.
* **Authorisation** (``final-analysis-authorization/v1``, sealed, write-once, closed after use): grants
  analysis of stored artifacts only. ``grants_model_execution``, ``grants_test_access`` and
  ``grants_training`` are fixed to ``False`` and the training and inference budgets to 0. It is not a
  model-execution or test-access authorisation and is ignored by every execution guard.
* **Boundary** (:func:`analysis_boundary`): while the analysis runs, the test loader, test graph and
  perturbation generation, test-access requests, checkpoint loading and saving, model fit/predict and edge
  perturbation are replaced by functions that raise :class:`AnalysisBoundaryError`.
"""

from __future__ import annotations

import contextlib
import importlib
import json
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, model_validator

from elliptic_gnn.analysis.contrasts import (
    load_pf1,
    primary_family,
    secondary_contrasts,
    validate_contrast,
    verify_family_against_protocol,
)
from elliptic_gnn.analysis.inputs import INPUT_MANIFEST, manifest_self_hash_ok
from elliptic_gnn.analysis.method_d import (
    FROZEN_SETTINGS,
    MethodDSettings,
    check_settings,
    settings_from_policy,
)
from elliptic_gnn.config.hashing import config_hash
from elliptic_gnn.config.schema import Hex64, StrictModel
from elliptic_gnn.errors import IntegrityError

__all__ = [
    "ANALYSIS_OPERATIONS",
    "AUTH_DIR",
    "FORBIDDEN_KINDS",
    "OUTPUT_DIR",
    "PLAN_PATH",
    "AnalysisAuthorization",
    "AnalysisBoundaryError",
    "AnalysisNotAuthorized",
    "analysis_boundary",
    "build_plan",
    "check_authorization",
    "close_authorization",
    "create_authorization",
    "dry_run",
    "load_authorization",
    "validate_plan",
    "write_plan",
]

PLAN_PATH = Path("artifacts/manifests/analysis/faz10_analysis_plan.json")
OUTPUT_DIR = Path("artifacts/analysis/FAZ10")
OUTPUT_MANIFEST = Path("artifacts/manifests/analysis/faz10_analysis_output_manifest.json")
AUTH_DIR = Path("configs/analysis_authorizations")
ANALYSIS_SCHEMA = "final-analysis-authorization/v1"
ANALYSIS_OPERATIONS: tuple[tuple[str, str, str], ...] = (
    ("A01", "validate_inputs", "input_validation.json"),
    ("A02", "recompute_descriptive_metrics", "descriptive.json"),
    ("A03", "resolve_contrasts", "contrasts.json"),
    ("A04", "bootstrap_L1", "method_d.json"),
    ("A05", "bootstrap_L2", "method_d.json"),
    ("A06", "bootstrap_L3", "method_d.json"),
    ("A07", "randomization_pf1_pf8", "method_d.json"),
    ("A08", "holm_bookkeeping", "method_d.json"),
    ("A09", "secondary_contrasts", "secondary.json"),
    ("A10", "consistency_audit", "consistency_audit.json"),
    ("A11", "publication_tables", "tables/"),
    ("A12", "publication_figures", "figures/"),
    ("A13", "output_manifest", "faz10_analysis_output_manifest.json"),
)
ALLOWED_KINDS = frozenset(k for _, k, _ in ANALYSIS_OPERATIONS)
FORBIDDEN_KINDS = frozenset(
    {
        "train",
        "training",
        "hpo",
        "inference",
        "test_inference",
        "graph_build",
        "test_graph_build",
        "perturbation",
        "test_access",
        "threshold_selection",
        "calibration",
    }
)
POLICY_SECTIONS = (
    "statistical_analysis",
    "robustness_protocol",
    "e2_topo_protocol",
    "threshold_policy",
    "seed_policy",
    "claim_boundaries",
)


class AnalysisNotAuthorized(IntegrityError):  # noqa: N818 - established naming of the guard errors
    """The analysis is refused: missing, unsealed, revoked, expired or mismatched analysis authorisation."""


class AnalysisBoundaryError(RuntimeError):
    """An execution path (training, inference, test access, graph generation) was reached during analysis."""


def _implementation_fingerprint(root: Path) -> dict[str, str]:
    """Fingerprint of the analysis and statistics source actually imported (``root`` may be a synthetic
    repo).
    """
    import elliptic_gnn
    from elliptic_gnn.infrastructure.provenance import tree_fingerprint

    del root
    repo = Path(elliptic_gnn.__file__).resolve().parents[2]
    return {
        "analysis": tree_fingerprint(repo, "src/elliptic_gnn/analysis"),
        "statistics": tree_fingerprint(repo, "src/elliptic_gnn/statistics"),
    }


def _current_freeze_sha(root: Path, *, synthetic: bool) -> str | None:
    """Manifest hash of the verified current freeze record (synthetic repositories have none)."""
    from elliptic_gnn.config.freeze import FREEZE_MANIFEST, verify_freeze_manifest

    if synthetic:
        return None
    v = verify_freeze_manifest(root)
    if not v["passed"]:
        raise IntegrityError(f"the current freeze record does not verify: {v['mismatches']}")
    plan = root / PLAN_PATH
    frozen = json.loads((root / FREEZE_MANIFEST).read_text(encoding="utf-8"))
    bound = (frozen.get("bound_artifacts") or {}).get("final_analysis_plan") or {}
    if not plan.is_file() or bound.get("sha256") is None:
        raise IntegrityError("the current freeze record does not bind the FAZ 10 analysis plan")
    return str(v["manifest_sha256"])


def build_plan(
    root: Path,
    *,
    synthetic: bool = False,
    settings: MethodDSettings = FROZEN_SETTINGS,
    approval_reference: str = "FAZ 10 instruction (2026-12-02); D-111",
) -> dict[str, Any]:
    from elliptic_gnn.config.freeze import FREEZE_DIR, PREVIOUS_MANIFEST, PROTOCOL_VERSION, file_sha256

    root = Path(root)
    check_settings(settings, synthetic=synthetic)
    policies = yaml.safe_load(
        (root / "configs/protocols/protocol_policies_v1.0.0.yaml").read_text(encoding="utf-8")
    )
    settings_from_policy(policies)  # the policy text itself must still define these settings
    man_path = root / INPUT_MANIFEST
    if not man_path.is_file():
        raise IntegrityError("FAZ 10 analysis-input manifest missing")
    man = json.loads(man_path.read_text(encoding="utf-8"))
    if not manifest_self_hash_ok(man):
        raise IntegrityError("FAZ 10 analysis-input manifest self-hash mismatch")
    prev = root / FREEZE_DIR / PREVIOUS_MANIFEST
    prev_sha = json.loads(prev.read_text(encoding="utf-8"))["manifest_sha256"] if prev.is_file() else None
    pf1 = load_pf1(root)
    by_fs = {fs: load_pf1(root, fs) for fs in ("LOCAL", "FULL")}
    family = primary_family(pf1)
    fam_check = verify_family_against_protocol(root, family, pf1)
    if not fam_check["passed"]:
        raise IntegrityError(f"PF family differs from the frozen protocol: {fam_check['problems']}")
    secondary = secondary_contrasts(pf1, by_fs)
    for c in secondary:
        validate_contrast(c)
    body: dict[str, Any] = {
        "schema_id": "final-analysis-plan/v1",
        "label": "FAZ 10 final scientific analysis of stored locked-test artifacts (no execution)",
        "synthetic": synthetic,
        "protocol_version": PROTOCOL_VERSION,
        "supersedes_freeze_record": {"name": PREVIOUS_MANIFEST, "manifest_sha256": prev_sha},
        "freeze_binding": "the plan is bound by hash in the protocol freeze record of its version (written "
        "after "
        "the plan); the analysis authorisation binds both the freeze record and this plan",
        "protocol_policies_sha256": file_sha256(root / "configs/protocols/protocol_policies_v1.0.0.yaml"),
        "research_protocol_sha256": file_sha256(root / "configs/protocols/research_protocol_v1.0.0.yaml"),
        "policy_section_hashes": {s: config_hash(policies[s]) for s in POLICY_SECTIONS},
        "analysis_input_manifest": {
            "path": INPUT_MANIFEST.as_posix(),
            "manifest_sha256": man["manifest_sha256"],
            "entries": len(man.get("entries", [])),
        },
        "pf1_resolution": pf1,
        "pf1_resolution_by_feature_set": by_fs,
        "primary_family": [c.to_dict() for c in family],
        "secondary_contrasts": [c.to_dict() for c in secondary],
        "method_d_settings": settings.to_dict(),
        "random_seed": settings.seed,
        "operations": [
            {"op_id": i, "kind": k, "destination": (OUTPUT_DIR / d).as_posix()}
            for i, k, d in ANALYSIS_OPERATIONS
        ],
        "output_dir": OUTPUT_DIR.as_posix(),
        "output_manifest": OUTPUT_MANIFEST.as_posix(),
        "implementation_fingerprint": _implementation_fingerprint(root),
        "grants": {
            "model_execution": False,
            "test_access": False,
            "training": False,
            "graph_generation": False,
        },
        "approval_reference": approval_reference,
        "not_executed": [
            "hierarchical (seed-resampling) bootstrap sensitivity of research_protocol_v1.0.0 "
            "statistics.seed_handling "
            "(not part of the frozen Method D policy; pending user decision)",
            "shift measures PSI / Wasserstein (need raw test features; outside the FAZ 10 boundary)",
        ],
    }
    body = json.loads(json.dumps(body, allow_nan=False))  # JSON-normal form (tuples -> lists), as stored
    body["plan_sha256"] = config_hash(body)
    return body


def validate_plan(root: Path, plan: dict[str, Any]) -> dict[str, Any]:
    """Recompute the plan from the repository and compare; refuse forbidden operations or changed settings."""
    problems: list[str] = []
    if config_hash({k: v for k, v in plan.items() if k != "plan_sha256"}) != plan.get("plan_sha256"):
        problems.append("plan self-hash mismatch")
    kinds = [o.get("kind") for o in plan.get("operations", [])]
    bad = [k for k in kinds if k in FORBIDDEN_KINDS or k not in ALLOWED_KINDS]
    if bad:
        problems.append(f"operations outside the analysis scope: {bad}")
    if any(plan.get("grants", {}).values()):
        problems.append("an analysis plan grants no execution")
    try:
        s = plan.get("method_d_settings", {})
        check_settings(
            MethodDSettings(
                **{**s, "sensitivity_block_lengths": tuple(s.get("sensitivity_block_lengths", ()))}
            ),
            synthetic=bool(plan.get("synthetic")),
        )
    except (IntegrityError, TypeError) as exc:
        problems.append(str(exc))
    if not problems:
        try:
            fresh = build_plan(
                root,
                synthetic=bool(plan.get("synthetic")),
                settings=MethodDSettings(
                    **{
                        **plan["method_d_settings"],
                        "sensitivity_block_lengths": tuple(
                            plan["method_d_settings"]["sensitivity_block_lengths"]
                        ),
                    }
                ),
                approval_reference=str(plan.get("approval_reference")),
            )
        except IntegrityError as exc:
            problems.append(str(exc))
        else:
            for k in sorted(set(fresh) | set(plan)):
                if k != "plan_sha256" and fresh.get(k) != plan.get(k):
                    problems.append(f"plan field {k} differs from the repository state")
    return {"passed": not problems, "problems": problems}


def write_plan(root: Path, plan: dict[str, Any], path: Path = PLAN_PATH) -> Path:
    from elliptic_gnn.infrastructure.atomic import atomic_write_json

    p = Path(root) / path
    if p.exists():
        raise IntegrityError(f"{path.as_posix()} exists; an analysis plan is never overwritten")
    p.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(p, plan, overwrite=False)
    return p


class AnalysisAuthorization(StrictModel):
    schema_id: Literal["final-analysis-authorization/v1"] = "final-analysis-authorization/v1"
    authorization_id: str = Field(min_length=1)
    approved_phase: Literal["FAZ_10"]
    scope: Literal["final_analysis"]
    synthetic: bool
    plan_sha256: Hex64
    analysis_input_manifest_sha256: Hex64
    protocol_freeze_sha256: Hex64 | None
    implementation_fingerprint: dict[str, str]
    operations: list[str]
    grants_model_execution: Literal[False] = False
    grants_test_access: Literal[False] = False
    grants_training: Literal[False] = False
    max_training_runs: Literal[0] = 0
    max_model_inference: Literal[0] = 0
    issued_at: datetime
    expires_at: datetime
    revoked: bool = False
    closed_at: datetime | None = None
    approved_by_user: Literal[True]
    approval_statement: str = Field(min_length=10)
    approval_reference: str = Field(min_length=1)
    authorization_sha256: Hex64

    @model_validator(mode="after")
    def _consistent(self) -> AnalysisAuthorization:
        if self.operations != [o for o, _, _ in ANALYSIS_OPERATIONS]:
            raise ValueError("an analysis authorisation covers exactly the planned analysis operations")
        if self.expires_at <= self.issued_at:
            raise ValueError("expiry must follow issue")
        return self

    def body_hash(self) -> str:
        return config_hash(self.model_dump(mode="json", exclude={"authorization_sha256"}))


def _seal(body: dict[str, Any]) -> AnalysisAuthorization:
    tmp = AnalysisAuthorization.model_validate(body | {"authorization_sha256": "0" * 64})
    return AnalysisAuthorization.model_validate(body | {"authorization_sha256": tmp.body_hash()})


def create_authorization(
    root: Path,
    plan: dict[str, Any],
    authorization_id: str,
    *,
    approval_statement: str,
    approval_reference: str,
    validity: timedelta = timedelta(days=3),
    now: datetime | None = None,
) -> Path:
    from elliptic_gnn.infrastructure.atomic import atomic_write_json

    v = validate_plan(root, plan)
    if not v["passed"]:
        raise AnalysisNotAuthorized(f"plan does not validate: {v['problems']}")
    path = Path(root) / AUTH_DIR / f"{authorization_id}.json"
    if path.exists():
        raise IntegrityError(f"{path.name} exists; an analysis authorisation is written once")
    t = (now or datetime.now(tz=UTC)).replace(microsecond=0)
    auth = _seal(
        {
            "authorization_id": authorization_id,
            "approved_phase": "FAZ_10",
            "scope": "final_analysis",
            "synthetic": bool(plan["synthetic"]),
            "plan_sha256": plan["plan_sha256"],
            "analysis_input_manifest_sha256": plan["analysis_input_manifest"]["manifest_sha256"],
            "protocol_freeze_sha256": _current_freeze_sha(Path(root), synthetic=bool(plan["synthetic"])),
            "implementation_fingerprint": plan["implementation_fingerprint"],
            "operations": [o["op_id"] for o in plan["operations"]],
            "issued_at": t,
            "expires_at": t + validity,
            "approved_by_user": True,
            "approval_statement": approval_statement,
            "approval_reference": approval_reference,
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, auth.model_dump(mode="json"), overwrite=False)
    return path


def load_authorization(root: Path, authorization_id: str) -> AnalysisAuthorization:
    path = Path(root) / AUTH_DIR / f"{authorization_id}.json"
    if not path.is_file():
        raise AnalysisNotAuthorized(f"no analysis authorisation {authorization_id}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("schema_id") != ANALYSIS_SCHEMA:
        raise AnalysisNotAuthorized(f"{authorization_id} is not an analysis authorisation")
    return AnalysisAuthorization.model_validate(raw)


def check_authorization(
    root: Path, authorization_id: str, plan: dict[str, Any], *, now: datetime | None = None
) -> AnalysisAuthorization:
    auth = load_authorization(root, authorization_id)
    t = now or datetime.now(tz=UTC)
    reasons = []
    if auth.body_hash() != auth.authorization_sha256:
        reasons.append("unsealed or edited")
    if auth.revoked or auth.closed_at is not None:
        reasons.append("revoked")
    if not auth.issued_at <= t < auth.expires_at:
        reasons.append("outside its validity window")
    if auth.plan_sha256 != plan.get("plan_sha256"):
        reasons.append("bound to another plan")
    if auth.analysis_input_manifest_sha256 != plan["analysis_input_manifest"]["manifest_sha256"]:
        reasons.append("bound to another analysis-input manifest")
    try:
        if auth.protocol_freeze_sha256 != _current_freeze_sha(Path(root), synthetic=auth.synthetic):
            reasons.append("bound to another freeze record")
    except IntegrityError as exc:
        reasons.append(str(exc))
    if auth.synthetic != bool(plan.get("synthetic")):
        reasons.append("synthetic/real scope differs from the plan")
    if auth.implementation_fingerprint != _implementation_fingerprint(Path(root)):
        reasons.append("analysis implementation changed after authorisation")
    if reasons:
        raise AnalysisNotAuthorized(f"{authorization_id}: {', '.join(reasons)}")
    return auth


def close_authorization(
    root: Path, authorization_id: str, *, now: datetime | None = None
) -> AnalysisAuthorization:
    from elliptic_gnn.infrastructure.atomic import atomic_write_json

    auth = load_authorization(root, authorization_id)
    if auth.revoked:
        return auth
    closed = _seal(
        auth.model_dump(mode="python", exclude={"authorization_sha256"})
        | {"revoked": True, "closed_at": now or datetime.now(tz=UTC)}
    )
    atomic_write_json(
        Path(root) / AUTH_DIR / f"{authorization_id}.json", closed.model_dump(mode="json"), overwrite=True
    )
    return closed


def dry_run(root: Path, plan: dict[str, Any], authorization_id: str | None) -> dict[str, Any]:
    """Non-executing check of every planned operation (no input is loaded, nothing is written)."""
    v = validate_plan(root, plan)
    decision = "WOULD_EXECUTE"
    reason = ""
    try:
        if authorization_id is None:
            raise AnalysisNotAuthorized("no analysis authorisation given")
        check_authorization(root, authorization_id, plan)
    except AnalysisNotAuthorized as exc:
        decision, reason = "REFUSED", str(exc)
    if not v["passed"]:
        decision, reason = "REFUSED", "; ".join(v["problems"])
    out = Path(root) / OUTPUT_DIR
    return {
        "plan_valid": v,
        "operations": [
            {"op_id": o["op_id"], "kind": o["kind"], "decision": decision} for o in plan["operations"]
        ],
        "reason": reason,
        "outputs_exist": out.exists() and any(out.iterdir()),
        "executes_models": False,
        "accesses_test_loader": False,
    }


#: (module, attribute) pairs blocked inside :func:`analysis_boundary`
BOUNDARY_TARGETS: tuple[tuple[str, str], ...] = (
    ("elliptic_gnn.finaltest.data", "load_test_view"),
    ("elliptic_gnn.finaltest.data", "build_test_graphs"),
    ("elliptic_gnn.finaltest.data", "build_e2_test_graphs"),
    ("elliptic_gnn.finaltest.data", "build_test_perturbations"),
    ("elliptic_gnn.finaltest.data", "test_fold"),
    ("elliptic_gnn.finaltest.campaign", "test_fold"),
    ("elliptic_gnn.finaltest.campaign", "inference_body"),
    ("elliptic_gnn.infrastructure.test_access", "assert_test_access"),
    ("elliptic_gnn.graphs.snapshot", "assert_test_access"),
    ("elliptic_gnn.training.authorization", "assert_fold_allowed"),
    ("elliptic_gnn.models.baselines", "assert_fold_allowed"),
    ("elliptic_gnn.models.proposed", "assert_fold_allowed"),
    ("elliptic_gnn.training.checkpoints", "load_checkpoint"),
    ("elliptic_gnn.training.checkpoints", "save_checkpoint"),
    ("elliptic_gnn.training.runner", "load_checkpoint"),
    ("elliptic_gnn.training.runner", "save_checkpoint"),
    ("elliptic_gnn.training.engine", "predict_logits"),
    ("elliptic_gnn.graphs.perturb", "delete_edges"),
    ("elliptic_gnn.graphs.perturb", "rewire_edges"),
    ("elliptic_gnn.models.proxy_inputs", "delete_edges"),
    ("elliptic_gnn.models.proxy_inputs", "rewire_edges"),
)


@contextlib.contextmanager
def analysis_boundary() -> Iterator[list[str]]:
    """Block every execution entry point for the duration of the analysis (restored afterwards)."""
    blocked: list[str] = []
    saved: list[tuple[Any, str, Any]] = []

    def refuse(name: str) -> Any:
        def _raise(*_a: Any, **_k: Any) -> Any:
            raise AnalysisBoundaryError(f"{name} is not reachable from the FAZ 10 analysis")

        return _raise

    try:
        for mod_name, attr in BOUNDARY_TARGETS:
            mod = importlib.import_module(mod_name)
            if hasattr(mod, attr):
                saved.append((mod, attr, getattr(mod, attr)))
                setattr(mod, attr, refuse(f"{mod_name}.{attr}"))
                blocked.append(f"{mod_name}.{attr}")
        ta = importlib.import_module("elliptic_gnn.infrastructure.test_access")
        for meth in ("request_access", "close_campaign"):
            saved.append((ta.TestAccessGuard, meth, getattr(ta.TestAccessGuard, meth)))
            setattr(ta.TestAccessGuard, meth, refuse(f"TestAccessGuard.{meth}"))
            blocked.append(f"TestAccessGuard.{meth}")
        yield blocked
    finally:
        for obj, attr, orig in reversed(saved):
            setattr(obj, attr, orig)
