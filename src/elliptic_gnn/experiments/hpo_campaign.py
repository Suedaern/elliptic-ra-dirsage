"""FAZ 7A HPO campaign: job specs, executable readiness, aggregation, selection manifest, reuse audit, audit
(amendment v1.0.1; HPO_PROTOCOL; HPO_CONFIGURATION_SELECTION.md).

Specs come only from the frozen plan (stage ``hpo``, 132 jobs) and the frozen candidate lists. Selection
uses the frozen rule ``hpo_selection.select_configuration`` unchanged; this module only collects its inputs
from the ledger and the verified run records. Nothing here authorises or executes a job.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from elliptic_gnn.errors import IntegrityError
from elliptic_gnn.experiments.campaign_runner import (
    LEDGER_FILE,
    CampaignJobSpec,
    _authorized_specs,
    attempt_dir,
    campaign_context,
    campaign_dir,
    campaign_hashes,
    load_campaign_authorization,
    run_identity,
)
from elliptic_gnn.infrastructure.ledger import Ledger, RunStatus

__all__ = [
    "REUSE_MODELS",
    "SELECTION_DIR",
    "aggregate",
    "audit_campaign",
    "hpo_specs",
    "plan_readiness",
    "reuse_audit",
    "write_selection_manifest",
]

SELECTION_DIR = Path("artifacts") / "manifests" / "hpo"
REUSE_MODELS = ("rf", "xgb", "mlp", "sage", "dirsage", "dirsage_g", "ra_dirsage")


def _candidate_id(model: str, index: int) -> str:
    from elliptic_gnn.experiments.hpo_candidates import PREFIX, SHARED_GNN_MODELS

    name = "gnn_shared" if model in SHARED_GNN_MODELS else model
    return f"{PREFIX[name]}-C{index + 1}"


def hpo_specs(root: Path, campaign_id: str) -> list[CampaignJobSpec]:
    """All 132 HPO jobs in frozen plan order (outcome-independent), with candidate IDs and configurations."""
    from elliptic_gnn.experiments.hpo_candidates import config_for_ref
    from elliptic_gnn.experiments.plan import load_plan

    jobs = [j for j in load_plan(root).jobs if j.stage == "hpo" and j.operation == "train"]
    specs = []
    for i, j in enumerate(jobs, start=1):
        idx = int(j.config_ref.split(":")[2])
        specs.append(
            CampaignJobSpec(
                campaign_id, f"J{i:03d}", j, _candidate_id(j.model_id, idx), config_for_ref(j.config_ref)
            )
        )
    return specs


# ---------------------------------------------------------------- readiness (no execution)
def plan_readiness(root: Path, campaign_id: str = "FAZ7A-HPO") -> dict[str, Any]:
    """Executable dependency resolution for every HPO job, without loading or running any model on data."""
    from datetime import UTC, datetime, timedelta

    from elliptic_gnn.experiments.hpo_candidates import final_candidate_lists
    from elliptic_gnn.graphs.pipeline import GraphPipeline
    from elliptic_gnn.training.campaign_authorization import (
        CampaignAuthorizationError,
        CampaignGuard,
        seal_campaign,
    )

    root = Path(root)
    specs = hpo_specs(root, campaign_id)
    h = campaign_hashes(root, require_freeze=False)
    pipe = GraphPipeline(root)
    index = set(pipe.store.index)
    scalers = {(s["fold"], s["feature_set"]) for s in pipe._read("scaler_manifest.json")["scalers"]}
    proxy_scalers = {
        (p["fold"], p["feature_set"]) for p in pipe._read("proxy_scaler_manifest.json")["proxy_scalers"]
    }
    problems: list[str] = []
    destinations = set()
    run_keys = set()
    for s in specs:
        j = s.job
        if j.feature_set != "TX" or j.seed != 42 or j.fold not in ("F1", "F2", "F3"):
            problems.append(f"{j.job_id}: outside TX/seed 42/F1-F3")
        if j.device != ("cpu" if j.model_id in ("rf", "xgb") else "cuda"):
            problems.append(f"{j.job_id}: wrong device {j.device}")
        if (j.fold, j.feature_set) not in scalers:
            problems.append(f"{j.job_id}: no feature scaler for {j.fold}/{j.feature_set}")
        uses_proxies = bool(getattr(s.config, "uses_proxies", False))
        if uses_proxies and (j.fold, j.feature_set) not in proxy_scalers:
            problems.append(f"{j.job_id}: no proxy scaler for {j.fold}")
        f = pipe.tp.fold(j.fold)
        for t in range(f.train.start, f.val.end + 1):
            topo = [k for k in index if k.startswith("topology/") and k.endswith(f"_{t:02d}.npz")]
            feat = [
                k
                for k in index
                if k.startswith(f"features/{j.fold}/{j.feature_set}/") and k.endswith(f"_{t:02d}.npz")
            ]
            prox = [
                k
                for k in index
                if k.startswith(f"proxies/{j.fold}/{j.feature_set}/") and k.endswith(f"_{t:02d}.npz")
            ]
            if not topo or not feat or (uses_proxies and not prox):
                problems.append(f"{j.job_id}: missing artifact for step {t}")
                break
        destinations.add(s.slug)
        run_keys.add(run_identity(s, h).run_key())
    if len(destinations) != len(specs) or len(run_keys) != len(specs):
        problems.append("artifact destinations or ledger run keys are not unique")
    now = datetime.now(tz=UTC).replace(microsecond=0)
    auth = seal_campaign(
        {
            "schema_id": "campaign-authorization/v2",
            "approved_phase": "FAZ_7A",
            "scope": "hpo",
            "protocol_freeze_sha256": h["protocol_freeze_sha256"],
            "plan_sha256": h["plan_sha256"],
            "allowed_job_ids": [s.job.job_id for s in specs],
            "job_config_hashes": {s.job.job_id: s.config_hash for s in specs},
            "job_devices": {s.job.job_id: s.job.device for s in specs},
            "allowed_folds": ["F1", "F2", "F3"],
            "allowed_feature_sets": ["TX"],
            "allowed_models": sorted({s.job.model_id for s in specs}),
            "allowed_seeds": [42],
            "max_training_runs": len(specs),
            "max_inference_evals": 0,
            "dataset_manifest_sha256": h["dataset_manifest_sha256"],
            "graph_artifact_root": h["graph_artifact_root"],
            "graph_index_sha256": h["graph_index_sha256"],
            "issued_at": now,
            "expires_at": now + timedelta(hours=1),
            "approved_by_user": True,
            "approval_statement": "IN-MEMORY READINESS CHECK - never written, grants nothing",
            "campaign_id": campaign_id,
            "matrix_sha256": h["matrix_sha256"],
            "source_fingerprint": h["source_fingerprint"],
            "environment_fingerprint": h["environment_fingerprint"],
            "approval_reference": "readiness check",
            "job_models": {s.job.job_id: s.job.model_id for s in specs},
            "job_folds": {s.job.job_id: s.job.fold for s in specs},
            "job_feature_sets": {s.job.job_id: s.job.feature_set for s in specs},
            "job_seeds": {s.job.job_id: s.job.seed for s in specs},
        }
    )
    with Ledger(root / LEDGER_FILE) as ledger:
        ctx = campaign_context(root, ledger, specs, h)
    guard = CampaignGuard(auth, ctx)
    guard_ok = 0
    for s in specs:
        try:
            guard.authorize_job(s.job, s.config_hash)
            guard_ok += 1
        except CampaignAuthorizationError as exc:
            problems.append(f"{s.job.job_id}: guard refuses ({exc.code})")
    cand = final_candidate_lists()
    per_model: dict[str, set[tuple[str, str]]] = {}
    for s in specs:
        per_model.setdefault(s.job.model_id, set()).add((s.candidate_id or "", s.job.fold))
    expected = {m: (8 if m == "xgb" else 6) * 3 for m in REUSE_MODELS}
    selection_ok = {m: len(v) == expected[m] for m, v in per_model.items()}
    reuse_ok = all(any(c[1] == "F3" for c in per_model.get(m, set())) for m in REUSE_MODELS)
    return {
        "jobs": len(specs),
        "by_model": {m: len(v) for m, v in per_model.items()},
        "unique_destinations": len(destinations),
        "unique_run_keys": len(run_keys),
        "guard_authorizable_in_memory": guard_ok,
        "selection_dependencies_complete": all(selection_ok.values())
        and set(selection_ok) == set(REUSE_MODELS),
        "reuse_checks_supported": reuse_ok,
        "candidates_sha256": cand["candidates_sha256"],
        "attempted_already": len(ctx.attempted_job_ids),
        "problems": problems,
        "passed": not problems and guard_ok == len(specs) == 132 and reuse_ok and all(selection_ok.values()),
        "model_execution": "none",
        "freeze_record": "present"
        if h["protocol_freeze_sha256"] != "0" * 64
        else "pending (in-memory check only)",
    }


# ---------------------------------------------------------------- aggregation and selection
def _verified_record(root: Path, run_dir: Path) -> tuple[dict[str, Any] | None, str | None]:
    path = run_dir / "run_record.json"
    if not path.is_file():
        return None, "run record missing"
    rec = json.loads(path.read_text(encoding="utf-8"))
    for key, name in (("checkpoint", "artifact_file"), ("predictions", "file")):
        f = run_dir / rec[key][name]
        if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest() != rec[key]["sha256"]:
            return rec, f"{key} artifact hash mismatch"
    return rec, None


def aggregate(root: Path, campaign_id: str) -> dict[str, Any]:
    """Per (model, candidate, fold): one logical result, verified pooled AP, parameter count and learning
    rate.

    Amendment v1.0.2: a logical job contributes through exactly one source: its single COMPLETED original
    attempt, its single authorised replacement attempt, or a validated recovery record of its FAILED attempt.
    Every completed record must pass cross-version provenance (sealed authority, allowlist, bound freeze,
    source and environment, started before revocation). Anything else is INTEGRITY_FAILED or keeps its
    ledger status; historical attempts are never relabelled.
    """
    from elliptic_gnn.experiments.cross_version import job_provenance, load_authorities
    from elliptic_gnn.experiments.hpo_continuation import validated_recovery
    from elliptic_gnn.experiments.hpo_selection import CandidateResult

    root = Path(root).resolve()
    _, specs = _authorized_specs(root, campaign_id)
    h = campaign_hashes(root)
    authorities = load_authorities(root)
    rows: list[CandidateResult] = []
    jobs: dict[str, dict[str, Any]] = {}
    with Ledger(root / LEDGER_FILE) as ledger:
        for s in specs:
            atts = ledger.attempts(run_identity(s, h).run_key())
            status = atts[-1].status.value if atts else "NOT_ATTEMPTED"
            ap = n_params = lr = None
            rec: dict[str, Any] | None = None
            reason = source = used = run_rel = None
            used_no = None
            completed = [a for a in atts if a.status == RunStatus.COMPLETED]
            recovery, recovery_reason = (None, None)
            if any(a.status == RunStatus.FAILED for a in atts):
                recovery, recovery_reason = validated_recovery(root, campaign_id, s)
            if len(completed) > 1:
                status, reason = "INTEGRITY_FAILED", "more than one completed attempt for one logical job"
            elif completed:
                a = completed[0]
                run_dir = attempt_dir(root, campaign_id, s, a)
                rec, reason = _verified_record(root, run_dir)
                if reason is None and rec is not None:
                    ctx = rec["header"]["context"]
                    ok, why, _ = job_provenance(authorities, ctx, a.start_time or a.planned_at, a.attempt_no)
                    if a.attempt_no > 1 and not (ctx.get("attempt_kind") == "replacement" and a.retry_of):
                        ok, why = False, [*why, "a later attempt that is not an authorised replacement"]
                    if recovery is not None:
                        ok, why = False, [*why, "both a recovered and a replacement result"]
                    if not ok:
                        reason = "provenance: " + "; ".join(why)
                if reason is None and rec is not None:
                    status, ap = "COMPLETED", rec["metrics"]["pooled_ap"]
                    source = "original" if a.attempt_no == 1 else "replacement"
                    used, used_no = a.attempt_id, a.attempt_no
                    run_rel = run_dir.relative_to(root).as_posix()
                else:
                    status = "INTEGRITY_FAILED"
            elif recovery is not None:
                status, source = "COMPLETED", "recovered"
                ap = recovery["validation"]["metrics_from_canonical_predictions"]["pooled_ap"]
                used, used_no = recovery["original_attempt_id"], 1
            elif recovery_reason:
                reason = recovery_reason
            cfg = s.config
            if hasattr(cfg, "training"):
                lr = float(cfg.training.lr)
                if rec is not None and status == "COMPLETED":
                    n_params = int(rec["complexity"]["total"])
                elif recovery is not None and source == "recovered":
                    n_params = int(recovery["validation"]["complexity"]["total"])
            elif s.job.model_id == "xgb":
                lr = float(cfg.learning_rate)
            rows.append(
                CandidateResult(s.job.model_id, s.candidate_id or "", s.job.fold, status, ap, n_params, lr)
            )
            jobs[s.job.job_id] = {
                "number": s.number,
                "model": s.job.model_id,
                "candidate_id": s.candidate_id,
                "fold": s.job.fold,
                "status": status,
                "pooled_ap": ap,
                "reason": reason,
                "config_hash": s.config_hash,
                "attempt_id": used or (atts[-1].attempt_id if atts else None),
                "attempt_no": used_no,
                "result_source": source,
                "run_dir": run_rel,
                "historical_attempts": [x.status.value for x in atts],
            }
    return {"rows": rows, "jobs": jobs, "specs": specs, "hashes": h}


def write_selection_manifest(root: Path, campaign_id: str) -> tuple[Path, dict[str, Any]]:
    """Apply the frozen selection rule per model and write the immutable selection manifest (once)."""
    import yaml

    from elliptic_gnn.config.freeze import BOUND_FILES
    from elliptic_gnn.config.hashing import config_hash
    from elliptic_gnn.experiments.cross_version import compatibility_sha256
    from elliptic_gnn.experiments.hpo_continuation import continuations_for
    from elliptic_gnn.experiments.hpo_selection import select_configuration
    from elliptic_gnn.infrastructure.atomic import atomic_write_json

    root = Path(root).resolve()
    path = root / SELECTION_DIR / f"hpo_selection_{campaign_id}.json"
    if path.exists():
        raise IntegrityError(f"{path.name} exists; a selection manifest is never overwritten")
    auth = load_campaign_authorization(root, campaign_id)
    assert auth is not None
    agg = aggregate(root, campaign_id)
    pol = yaml.safe_load((root / BOUND_FILES["protocol_policies"]).read_text(encoding="utf-8"))
    by_model: dict[str, Any] = {}
    spec_by = {(s.job.model_id, s.candidate_id, s.job.fold): s for s in agg["specs"]}
    for model in REUSE_MODELS:
        sel = select_configuration(model, agg["rows"])
        eligible = [c for c in sel["candidates"] if c["eligible"]]
        raw = max(eligible, key=lambda c: c["score"])["candidate_id"] if eligible else None
        entry: dict[str, Any] = {
            "status": sel["status"],
            "raw_highest_candidate": raw,
            "selected_candidate": sel["selected"],
            "candidates": sel["candidates"],
            "tied_candidates": sel.get("tied_candidates"),
            "tie_break_explanation": sel.get("tie_break")
            or ("no tie within 0.002" if sel["selected"] else None),
        }
        if sel["selected"]:
            f3 = spec_by[(model, sel["selected"], "F3")]
            entry |= {
                "selected_configuration_hash": f3.config_hash,
                "selected_config": f3.config.model_dump(mode="json"),
                "source_job_ids": {
                    fold: spec_by[(model, sel["selected"], fold)].job.job_id for fold in ("F1", "F2", "F3")
                },
                "f3_checkpoint": {
                    "job_id": f3.job.job_id,
                    "attempt_id": agg["jobs"][f3.job.job_id]["attempt_id"],
                    "attempt_no": agg["jobs"][f3.job.job_id]["attempt_no"],
                    "run_dir": agg["jobs"][f3.job.job_id]["run_dir"],
                    "result_source": agg["jobs"][f3.job.job_id]["result_source"],
                },
            }
        by_model[model] = entry
    conts = continuations_for(root, campaign_id)
    sources: dict[str, int] = {}
    for j in agg["jobs"].values():
        key = str(j["result_source"] or j["status"])
        sources[key] = sources.get(key, 0) + 1
    body = {
        "schema_id": "hpo-selection/v1",
        "campaign_id": campaign_id,
        "development_only": True,
        "grants_execution_authorization": False,
        "freeze_record_sha256": agg["hashes"]["protocol_freeze_sha256"],
        "campaign_authorization_sha256": auth.authorization_sha256,
        "continuation_authorizations": [
            {
                "continuation_id": c.continuation_id,
                "issued_sha256": c.issued_hash(),
                "current_sha256": c.authorization_sha256,
                "revoked": c.revoked,
            }
            for c in conts
        ],
        "compatibility_record_sha256": compatibility_sha256(root) if conts else None,
        "logical_result_sources": sources,
        "exactly_one_result_per_logical_job": all(
            len([a for a in j["historical_attempts"] if a == "COMPLETED"]) <= 1 for j in agg["jobs"].values()
        ),
        "selection_policy_sha256": config_hash(pol["hpo_selection"]),
        "selection_rule": "equal-weight mean of the three fold-level pooled validation APs; all folds "
        "COMPLETED "
        "and finite; ties < 0.002 -> fewer parameters -> lower learning rate -> lower candidate number",
        "models": by_model,
        "inherited": pol["hpo_selection"]["inheritance"],
        "jobs": agg["jobs"],
    }
    body["manifest_sha256"] = config_hash(body)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, body, overwrite=False)
    return path, body


# ---------------------------------------------------------------- reuse audit
def reuse_audit(root: Path, campaign_id: str) -> dict[str, Any]:
    """Seven planned F3 seed-42 checkpoint reuses: ELIGIBLE or INELIGIBLE with reasons (no training)."""
    from elliptic_gnn.experiments.cross_version import compatibility_chain, job_provenance, load_authorities
    from elliptic_gnn.experiments.plan import load_plan, reuse_allowed
    from elliptic_gnn.models.baselines import make_baseline
    from elliptic_gnn.models.gnn.networks import count_parameters

    root = Path(root).resolve()
    path = root / SELECTION_DIR / f"hpo_selection_{campaign_id}.json"
    if not path.is_file():
        raise IntegrityError("selection manifest missing; run hpo-select first")
    sel = json.loads(path.read_text(encoding="utf-8"))
    auth = load_campaign_authorization(root, campaign_id)
    assert auth is not None
    h = campaign_hashes(root)
    authorities = load_authorities(root)
    accepted_freezes = {h["protocol_freeze_sha256"]}
    chain = compatibility_chain(root)
    if chain["passed"]:  # earlier records are accepted only through a verified compatibility chain (v1.0.3)
        accepted_freezes |= set(chain["accepted_freezes"])
    plan = load_plan(root)
    reuse_jobs = {j.model_id: j for j in plan.jobs if j.operation == "reuse_checkpoint"}
    _, specs = _authorized_specs(root, campaign_id)
    spec_by = {(sp.job.model_id, sp.candidate_id, sp.job.fold): sp for sp in specs}
    out: dict[str, Any] = {}
    f3_pops = set()
    for model in REUSE_MODELS:
        reasons: list[str] = []
        m = sel["models"].get(model, {})
        if not m.get("selected_candidate"):
            out[model] = {"status": "INELIGIBLE", "reasons": ["no selected configuration"]}
            continue
        f3 = m["f3_checkpoint"]
        f3_spec = spec_by.get((model, m["selected_candidate"], "F3"))
        run_dir = (
            root / f3["run_dir"]
            if f3.get("run_dir")
            else campaign_dir(root, campaign_id) / f3_spec.slug / f3["attempt_id"]
            if f3_spec is not None and f3["attempt_id"]
            else None
        )
        rec, why = _verified_record(root, run_dir) if run_dir else (None, "F3 run directory missing")
        if why:
            reasons.append(why)
        target = reuse_jobs.get(model)
        if target is None:
            reasons.append("no planned reuse job")
        if rec is not None:
            f3_pops.add(rec["training_population_sha256"])
            src = {
                "model_id": rec["model_id"],
                "feature_set": rec["feature_set"],
                "fold": rec["fold"],
                "seed": rec["seed"],
                "config_hash": rec["config_hash"],
                "graph_variant": "clean",
                "dataset_manifest_sha256": rec["dataset_manifest_sha256"],
                "graph_artifact_root": rec["graph_artifact_root"],
            }
            tgt = {
                "model_id": model,
                "feature_set": "TX",
                "fold": "F3",
                "seed": 42,
                "config_hash": m["selected_configuration_hash"],
                "graph_variant": "clean",
                "dataset_manifest_sha256": h["dataset_manifest_sha256"],
                "graph_artifact_root": h["graph_artifact_root"],
            }
            if not reuse_allowed(src, tgt):
                reasons.append("provenance differs from the final checkpoint identity")
            ctx = rec["header"]["context"]
            ok, pwhy, _ = job_provenance(
                authorities, ctx, rec["header"]["start_time"], int(f3.get("attempt_no") or 1)
            )
            if not ok:
                reasons.append("original authorisation provenance: " + "; ".join(pwhy))
            if ctx["freeze_record_sha256"] not in accepted_freezes:
                reasons.append(
                    "freeze record is neither the current one nor a verified compatible predecessor"
                )
            if not all(v for k, v in rec["prediction_alignment"].items() if k != "rows"):
                reasons.append("prediction alignment failed")
            if model not in ("rf", "xgb"):
                built: Any = make_baseline(_config_from(rec))
                if int(count_parameters(built.net)["total"]) != int(rec["complexity"]["total"]):
                    reasons.append("architecture parameter count differs")
            if rec["config_hash"] != m["selected_configuration_hash"]:
                reasons.append("configuration hash differs from the selected configuration")
        out[model] = {
            "status": "ELIGIBLE" if not reasons else "INELIGIBLE",
            "reasons": reasons,
            "selected_candidate": m["selected_candidate"],
            "f3_job_id": f3["job_id"],
            "attempt_id": f3["attempt_id"],
        }
    if len(f3_pops) > 1:  # every audited checkpoint gets the reason (complete reporting)
        for v in out.values():
            if "f3_job_id" in v:
                v["status"] = "INELIGIBLE"
                v["reasons"].append("F3 training populations differ between selected checkpoints")
    eligible = sum(v["status"] == "ELIGIBLE" for v in out.values())
    return {
        "models": out,
        "eligible": eligible,
        "planned": len(REUSE_MODELS),
        "additional_training_needed": len(REUSE_MODELS) - eligible,
        "budget_note": "an INELIGIBLE reuse would need one extra F3 seed-42 run, which the 265-run budget "
        "does "
        "not contain; it is reported, never trained automatically",
    }


def _config_from(rec: dict[str, Any]) -> Any:
    from elliptic_gnn.models.config import DirectionalConfig, GNNConfig, MLPConfig

    c = rec["config"]
    if c["model_id"] == "mlp":
        return MLPConfig(**c)
    if c["model_id"] in ("sage", "dirsage"):
        return GNNConfig(**c)
    return DirectionalConfig(**c)


# ---------------------------------------------------------------- audit
def audit_campaign(root: Path, campaign_id: str) -> dict[str, Any]:
    """Authorisation(s), ledger, provenance of every attempt, artifacts, freeze, compatibility, test lock.

    Without a continuation the campaign authorisation must be bound to the current freeze record and source
    (amendment v1.0.1). With a continuation (amendment v1.0.2) the parent must be revoked and bound to the
    compatible predecessor freeze record, every continuation bound to the current one, and every ledger
    attempt of the campaign backed by the authority that was valid when it started.
    """
    from elliptic_gnn.config.freeze import verify_freeze_manifest
    from elliptic_gnn.config.loader import load_research_config
    from elliptic_gnn.config.schema import Stage
    from elliptic_gnn.experiments.cross_version import (
        classify_ledger_attempts,
        compatibility_chain,
        freeze_records,
        job_provenance,
        load_authorities,
    )
    from elliptic_gnn.experiments.hpo_continuation import continuations_for
    from elliptic_gnn.infrastructure.paths import audit_log_path
    from elliptic_gnn.infrastructure.test_access import TestAccessGuard
    from elliptic_gnn.training.campaign_authorization import seal_campaign

    root = Path(root).resolve()
    checks: dict[str, dict[str, Any]] = {}
    auth = load_campaign_authorization(root, campaign_id)
    h = campaign_hashes(root)
    if auth is None:
        checks["authorization"] = {"passed": False, "detail": "missing"}
        return {"passed": False, "checks": checks}
    conts = continuations_for(root, campaign_id)
    sealed = auth.schema_id == "campaign-authorization/v2" and auth.body_hash() == auth.authorization_sha256
    same_plan = auth.plan_sha256 == h["plan_sha256"] and auth.matrix_sha256 == h["matrix_sha256"]
    chain = compatibility_chain(root)
    accepted = set(chain["accepted_freezes"]) if chain["passed"] else {h["protocol_freeze_sha256"]}
    # v1.0.3: a completed, revoked campaign bound to an earlier freeze record is audited through the verified
    # chain; no new execution authorisation is needed to establish compatibility
    cross = bool(conts) or (auth.revoked and auth.protocol_freeze_sha256 != h["protocol_freeze_sha256"])
    if not cross:
        bound = (
            sealed
            and same_plan
            and auth.protocol_freeze_sha256 == h["protocol_freeze_sha256"]
            and auth.source_fingerprint == h["source_fingerprint"]
        )
        detail: dict[str, Any] = {"revoked": auth.revoked, "closed_at": str(auth.closed_at)}
    else:
        checks["compatibility"] = {
            "passed": chain["passed"] and bool(chain["links"]),
            "detail": {"links": chain["links"], "problems": chain["problems"][:3]},
        }
        records = freeze_records(root)

        def source_of(freeze_sha: str) -> str | None:
            value = records.get(freeze_sha, {}).get("body", {}).get("source_fingerprint")
            return None if value is None else str(value)

        prev = auth.protocol_freeze_sha256 if auth.protocol_freeze_sha256 in accepted else None
        issued = seal_campaign(auth.model_dump(mode="python") | {"revoked": False, "closed_at": None})
        parent_ok = (
            sealed
            and same_plan
            and auth.revoked
            and prev is not None
            and auth.source_fingerprint == source_of(auth.protocol_freeze_sha256)
        )
        cont_ok = [
            c.body_hash() == c.authorization_sha256
            and c.parent_authorization_sha256 == issued.authorization_sha256
            and c.parent_revoked_authorization_sha256 == auth.authorization_sha256
            and c.protocol_freeze_sha256 in accepted
            and c.source_fingerprint == source_of(c.protocol_freeze_sha256)
            and (c.plan_sha256, c.matrix_sha256) == (h["plan_sha256"], h["matrix_sha256"])
            for c in conts
        ]
        bound = parent_ok and all(cont_ok)
        detail = {
            "parent_revoked": auth.revoked,
            "parent_closed_at": str(auth.closed_at),
            "parent_bound_to_predecessor_freeze": auth.protocol_freeze_sha256 == prev,
            "continuations": {
                c.continuation_id: {"bound": ok, "revoked": c.revoked}
                for c, ok in zip(conts, cont_ok, strict=True)
            },
        }
    checks["authorization"] = {"passed": bound, "detail": detail}
    _, specs = _authorized_specs(root, campaign_id)
    replacement_jobs = {c.replacement.job_id for c in conts if c.replacement is not None}
    authorities = load_authorities(root)
    with Ledger(root / LEDGER_FILE) as ledger:
        try:
            ctx = campaign_context(root, ledger, specs, h)
            per_job = {s.job.job_id: ledger.attempts(run_identity(s, h).run_key()) for s in specs}
            open_ = sum(a.status in (RunStatus.PLANNED, RunStatus.RUNNING) for a in ledger.attempts())
            stages: dict[str, int] = {}
            for a in ledger.attempts():
                stages[a.identity.stage.value] = stages.get(a.identity.stage.value, 0) + 1
            limit = auth.max_training_runs + len(replacement_jobs)
            attempts_ok = all(len(v) <= (2 if j in replacement_jobs else 1) for j, v in per_job.items())
            completed_ok = all(sum(a.status == RunStatus.COMPLETED for a in v) <= 1 for v in per_job.values())
            ok = attempts_ok and completed_ok and open_ == 0 and ctx.consumed_training_runs <= limit
            checks["ledger"] = {
                "passed": ok,
                "detail": {
                    "attempted": len(ctx.attempted_job_ids),
                    "completed": len(ctx.completed_job_ids),
                    "attempts": ctx.consumed_training_runs,
                    "attempt_limit": limit,
                    "open": open_,
                    "stages": stages,
                },
            }
            unbacked: list[str] = []
            for jid, atts in per_job.items():
                for a in atts:
                    ev = next(
                        (
                            e["detail"]["campaign_context"]
                            for e in ledger.events(a.attempt_id)
                            if "campaign_context" in e["detail"]
                        ),
                        None,
                    )
                    good = (
                        ev is not None
                        and job_provenance(authorities, ev, a.start_time or a.planned_at, a.attempt_no)[0]
                    )
                    if not good:
                        unbacked.append(f"{jid}:{a.attempt_id}")
            checks["attempt_provenance"] = {
                "passed": not unbacked,
                "detail": f"{sum(len(v) for v in per_job.values()) - len(unbacked)} backed by a valid "
                "authority; "
                f"unbacked {unbacked[:5]}",
            }
            cls = classify_ledger_attempts(root)["counts"]
            checks["no_unauthorized_stages"] = {
                "passed": stages.get(Stage.TEST.value, 0) == cls.get("AUTHORIZED_TEST", 0)
                and cls["UNAUTHORIZED"] == 0
                and cls["UNKNOWN"] == 0
                and cls["AUTHORIZED_MAIN"] + cls.get("AUTHORIZED_OPERATIONS", 0)
                == stages.get(Stage.DEV.value, 0),
                "detail": {"stages": stages, "classification": cls},
            }
        except IntegrityError as exc:
            checks["ledger"] = {"passed": False, "detail": str(exc)}
    agg = aggregate(root, campaign_id)
    bad = [j for j, v in agg["jobs"].items() if v["status"] == "INTEGRITY_FAILED"]
    checks["artifacts"] = {"passed": not bad, "detail": f"{len(bad)} integrity failures {bad[:3]}"}
    v = verify_freeze_manifest(root)
    checks["freeze_record"] = {"passed": v["passed"], "detail": v["mismatches"]}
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
    return {"passed": all(c["passed"] for c in checks.values()), "checks": checks}
