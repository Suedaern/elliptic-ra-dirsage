"""Cross-version provenance (amendment v1.0.2; CROSS_VERSION_PROVENANCE_AUDIT.md).

Two freeze records govern one HPO campaign: v1.0.1 (124 completed jobs and the historical J125 failure) and
v1.0.2 (numerical-validation amendment; continuation). This module

* builds and verifies the **compatibility record** binding both freeze records, the amendment and a
  file-by-file comparison of every scientific-semantics source between the v1.0.1 freeze commit and the
  working tree (model implementation, training loop, data adapter, graph and feature processing, dataset and
  splits, seeds, AP computation, thresholds, selection rule, candidates, plan, checkpoints, policies);
* loads every sealed campaign authority (``campaign-authorization/v2`` and ``campaign-continuation/v1``),
  revoked ones included, with the hash **as issued** (the hash historical job records carry);
* decides the provenance of one job record or ledger attempt: the authority it names exists and is sealed,
  the job is in its allowlist (or is its single replacement), the record's freeze record, source and
  environment fingerprints are the ones that authority bound, and the attempt started inside the authority's
  validity window and before its revocation.

Provenance is never inferred from a stage name: an HPO-stage attempt without a matching authority is
UNAUTHORIZED (or UNKNOWN without a campaign context). Historical fingerprints are never rewritten.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from elliptic_gnn.config.hashing import config_hash
from elliptic_gnn.errors import IntegrityError

__all__ = [
    "COMPATIBILITY_RECORD",
    "SEMANTIC_SCOPE",
    "Authority",
    "build_compatibility_record",
    "classify_ledger_attempts",
    "compatibility_sha256",
    "historical_inventory",
    "job_provenance",
    "load_authorities",
    "verify_compatibility",
    "write_compatibility_record",
]

FREEZE_DIR = Path("artifacts") / "manifests" / "protocol_freeze"
PREVIOUS_FREEZE = FREEZE_DIR / "protocol_freeze_v1.0.1.json"
COMPATIBILITY_RECORD = FREEZE_DIR / "compatibility_v1.0.1_v1.0.2.json"
AUTH_DIR = Path("configs") / "authorizations"

#: Scientific semantics that must be byte-identical (LF-normalised) between the two versions.
SEMANTIC_SCOPE: dict[str, tuple[str, ...]] = {
    "model_implementation": ("src/elliptic_gnn/models/",),
    "training_objective_optimizer_loop": (
        "src/elliptic_gnn/training/engine.py",
        "src/elliptic_gnn/training/runner.py",
    ),
    "checkpoint_format_and_selection": ("src/elliptic_gnn/training/checkpoints.py",),
    "data_adapter": ("src/elliptic_gnn/models/adapter.py", "src/elliptic_gnn/models/pipeline_source.py"),
    "feature_proxy_and_graph_construction": ("src/elliptic_gnn/graphs/",),
    "dataset_and_splits": (
        "src/elliptic_gnn/data/",
        "data/manifests/dataset_manifest.json",
        "data/manifests/partition_manifest.json",
        "data/manifests/feature_mapping.json",
    ),
    "seed_policy": ("src/elliptic_gnn/infrastructure/seeds.py",),
    "ap_and_metrics": (
        "src/elliptic_gnn/evaluation/metrics.py",
        "src/elliptic_gnn/evaluation/predictions.py",
    ),
    "threshold_policy": ("src/elliptic_gnn/evaluation/thresholds.py",),
    "hpo_selection_rule": ("src/elliptic_gnn/experiments/hpo_selection.py",),
    "candidate_configurations": (
        "src/elliptic_gnn/experiments/hpo_candidates.py",
        "configs/experiments/hpo_candidates_final.yaml",
    ),
    "experiment_plan_and_matrix": (
        "src/elliptic_gnn/experiments/plan.py",
        "configs/experiments/experiment_matrix_v1.0.0.yaml",
    ),
    "configuration_schema_and_hashing": (
        "src/elliptic_gnn/config/schema.py",
        "src/elliptic_gnn/config/hashing.py",
    ),
    "protocol_and_policies": (
        "configs/protocols/research_protocol_v1.0.0.yaml",
        "configs/protocols/protocol_policies_v1.0.0.yaml",
    ),
}


def _git(root: Path, *args: str) -> bytes:
    out = subprocess.run(["git", *args], cwd=root, check=False, capture_output=True)
    if out.returncode != 0:
        raise IntegrityError(f"git {' '.join(args[:2])} failed: {out.stderr.decode(errors='replace')[:200]}")
    return out.stdout


def _norm_sha(data: bytes) -> str:
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def _files_at_commit(root: Path, commit: str, prefixes: tuple[str, ...]) -> dict[str, str]:
    names = _git(root, "ls-tree", "-r", "--name-only", commit, "--", *prefixes).decode().splitlines()
    return {
        n: _norm_sha(_git(root, "show", f"{commit}:{n}")) for n in sorted(names) if "__pycache__" not in n
    }


def _files_in_tree(root: Path, prefixes: tuple[str, ...]) -> dict[str, str]:
    names = _git(root, "ls-files", "--cached", "--others", "--exclude-standard", "--", *prefixes).decode()
    out = {}
    for n in sorted(set(names.splitlines())):
        p = root / n
        if p.is_file() and "__pycache__" not in n:
            out[n] = _norm_sha(p.read_bytes())
    return out


def _digest(files: dict[str, str]) -> str:
    return config_hash(files)


def freeze_commit(root: Path, record: Path = PREVIOUS_FREEZE) -> str:
    """The commit that added a freeze record (it contains every file that record binds)."""
    out = _git(root, "log", "--diff-filter=A", "--format=%H", "--", record.as_posix()).decode().split()
    if not out:
        raise IntegrityError(f"{record} is not committed")
    return out[-1]


def _semantic_comparison(root: Path, commit: str) -> dict[str, Any]:
    out = {}
    for cat, prefixes in SEMANTIC_SCOPE.items():
        old, new = _files_at_commit(root, commit, prefixes), _files_in_tree(root, prefixes)
        differing = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
        out[cat] = {
            "files": len(new),
            "v1.0.1_sha256": _digest(old),
            "v1.0.2_sha256": _digest(new),
            "identical": not differing and bool(new),
            "differing": differing,
        }
    return out


def _changed_implementation(root: Path, commit: str) -> list[dict[str, Any]]:
    old, new = _files_at_commit(root, commit, ("src/",)), _files_in_tree(root, ("src/",))
    return [
        {"path": k, "v1.0.1_sha256": old.get(k), "v1.0.2_sha256": new.get(k)}
        for k in sorted(set(old) | set(new))
        if old.get(k) != new.get(k)
    ]


def build_compatibility_record(root: Path) -> dict[str, Any]:
    from elliptic_gnn.config.freeze import (
        BOUND_FILES,
        FREEZE_MANIFEST,
        compare_freeze_records,
        file_sha256,
        verify_freeze_manifest,
    )

    root = Path(root)
    v = verify_freeze_manifest(root)
    if not v["passed"]:
        raise IntegrityError(f"current freeze record does not verify: {v['mismatches']}")
    old = json.loads((root / PREVIOUS_FREEZE).read_text(encoding="utf-8"))
    new = json.loads((root / FREEZE_MANIFEST).read_text(encoding="utf-8"))
    if new["supersedes"].get(PREVIOUS_FREEZE.name, {}).get("sha256") != file_sha256(root / PREVIOUS_FREEZE):
        raise IntegrityError("the current freeze record does not supersede the bound v1.0.1 record")
    commit = freeze_commit(root)
    cmp = compare_freeze_records(old, new)
    semantic = _semantic_comparison(root, commit)
    changed = _changed_implementation(root, commit)
    revocation = root / "artifacts" / "manifests" / "authorizations" / "FAZ7A-HPO.revocation.json"
    rev = json.loads(revocation.read_text(encoding="utf-8")) if revocation.is_file() else None
    amendment = BOUND_FILES["numerical_validation_amendment"]
    compatible = bool(cmp["scientifically_equivalent"]) and all(s["identical"] for s in semantic.values())
    body: dict[str, Any] = {
        "schema_id": "cross-version-compatibility/v1",
        "campaign_id": "FAZ7A-HPO",
        "from_version": {
            "protocol_version": old["protocol_version"],
            "record": PREVIOUS_FREEZE.as_posix(),
            "manifest_sha256": old["manifest_sha256"],
            "file_sha256": file_sha256(root / PREVIOUS_FREEZE),
            "freeze_commit": commit,
            "source_fingerprint": old["source_fingerprint"],
        },
        "to_version": {
            "protocol_version": new["protocol_version"],
            "record": FREEZE_MANIFEST.as_posix(),
            "manifest_sha256": new["manifest_sha256"],
            "file_sha256": file_sha256(root / FREEZE_MANIFEST),
            "source_fingerprint": new["source_fingerprint"],
        },
        "amendment": {"path": amendment, "sha256": file_sha256(root / amendment)},
        "scientific_equivalence": {
            "scientifically_equivalent": cmp["scientifically_equivalent"],
            "semantic": cmp["semantic"],
            "added_bound_files": cmp["implementation_only"]["added_bound_files"],
            "removed_bound_files": cmp["implementation_only"]["removed_bound_files"],
            "all_bound_files_identical": all(cmp["file_level"].values()),
            "all_documents_identical": all(cmp["documents"].values()),
            "all_policy_sections_identical": all(cmp["policy_sections"].values()),
        },
        "semantic_scope": semantic,
        "changed_implementation_files": changed,
        "changed_policy": {
            "numerical_acceptance": "checkpoint round-trip tolerance 1e-6 (all paths) -> 1e-5 for CUDA "
            "message-passing neural models only; 1e-6 kept for RF, XGBoost, MLP and every CPU path",
            "failure_classification": "an isolated tolerance breach with every integrity check passing is "
            "job-level; integrity failures stay systemic",
            "changed_after_partial_execution": True,
            "jobs_validated_under_previous_policy": 124,
            "note": "the two versions are scientifically equivalent but not identical: the numerical "
            "acceptance criterion changed after 125 of 132 HPO attempts",
        },
        "historical_authorization": rev,
        "compatible": compatible,
    }
    body["record_sha256"] = config_hash(body)
    return body


def write_compatibility_record(root: Path) -> Path:
    from elliptic_gnn.infrastructure.atomic import atomic_write_json

    root = Path(root)
    path = root / COMPATIBILITY_RECORD
    if path.exists():
        raise IntegrityError(f"{path.name} exists; a compatibility record is never overwritten")
    body = build_compatibility_record(root)
    if not body["compatible"]:
        raise IntegrityError("versions are not compatible: scientific or training semantics changed")
    atomic_write_json(path, body, overwrite=False)
    return path


def compatibility_sha256(root: Path) -> str | None:
    path = Path(root) / COMPATIBILITY_RECORD
    if not path.is_file():
        return None
    return str(json.loads(path.read_text(encoding="utf-8"))["record_sha256"])


def verify_compatibility(root: Path) -> dict[str, Any]:
    """Recompute the compatibility record and compare it with the stored one (change-control facts only)."""
    root = Path(root)
    path = root / COMPATIBILITY_RECORD
    if not path.is_file():
        return {"passed": False, "mismatches": ["compatibility record missing"]}
    stored = json.loads(path.read_text(encoding="utf-8"))
    mismatches: list[str] = []
    if config_hash({k: v for k, v in stored.items() if k != "record_sha256"}) != stored.get("record_sha256"):
        mismatches.append("record self-hash")
    try:
        current = build_compatibility_record(root)
    except IntegrityError as exc:
        return {"passed": False, "mismatches": [str(exc)], "record_sha256": stored.get("record_sha256")}
    for key in (
        "from_version",
        "to_version",
        "amendment",
        "scientific_equivalence",
        "semantic_scope",
        "changed_implementation_files",
        "historical_authorization",
    ):
        if stored.get(key) != current.get(key):
            mismatches.append(key)
    if not stored.get("compatible"):
        mismatches.append("record states incompatibility")
    return {
        "passed": not mismatches,
        "mismatches": mismatches,
        "record_sha256": stored.get("record_sha256"),
        "compatible": stored.get("compatible"),
    }


# ---------------------------------------------------------------- authorities and provenance
@dataclass(frozen=True)
class Authority:
    kind: str  # "campaign" | "continuation"
    authority_id: str
    campaign_id: str
    issued_sha256: str
    sealed: bool
    protocol_freeze_sha256: str
    source_fingerprint: str | None
    environment_fingerprint: str | None
    issued_at: datetime
    expires_at: datetime
    closed_at: datetime | None
    job_ids: frozenset[str]
    replacement_job: str | None = None


def load_authorities(root: Path) -> list[Authority]:
    """Every sealed campaign authority on disk (revoked ones included), keyed by its issued hash."""
    from elliptic_gnn.training.campaign_authorization import CampaignAuthorization, seal_campaign
    from elliptic_gnn.training.continuation_authorization import ContinuationAuthorization

    out: list[Authority] = []
    folder = Path(root) / AUTH_DIR
    for p in sorted(folder.glob("*.json")) if folder.is_dir() else []:
        raw = json.loads(p.read_text(encoding="utf-8"))
        schema = raw.get("schema_id")
        if schema == "campaign-authorization/v2":
            a = CampaignAuthorization.model_validate(raw)
            issued = seal_campaign(a.model_dump(mode="python") | {"revoked": False, "closed_at": None})
            out.append(
                Authority(
                    "campaign",
                    a.campaign_id or p.stem,
                    a.campaign_id or p.stem,
                    issued.authorization_sha256,
                    a.body_hash() == a.authorization_sha256,
                    a.protocol_freeze_sha256,
                    a.source_fingerprint,
                    a.environment_fingerprint,
                    a.issued_at,
                    a.expires_at,
                    a.closed_at,
                    frozenset(a.allowed_job_ids),
                )
            )
        elif schema == "campaign-continuation/v1":
            c = ContinuationAuthorization.model_validate(raw)
            out.append(
                Authority(
                    "continuation",
                    c.continuation_id,
                    c.parent_campaign_id,
                    c.issued_hash(),
                    c.body_hash() == c.authorization_sha256,
                    c.protocol_freeze_sha256,
                    c.source_fingerprint,
                    c.environment_fingerprint,
                    c.issued_at,
                    c.expires_at,
                    c.closed_at,
                    frozenset(c.allowed_job_ids),
                    c.replacement.job_id if c.replacement else None,
                )
            )
    return out


def _ts(value: str | datetime) -> datetime:
    return value if isinstance(value, datetime) else datetime.fromisoformat(value)


def job_provenance(
    authorities: list[Authority], context: dict[str, Any], start_time: str | datetime, attempt_no: int = 1
) -> tuple[bool, list[str], Authority | None]:
    """Is a job record's campaign context backed by a sealed authority, valid when the job started?"""
    sha = context.get("authorization_sha256")
    auth = next((a for a in authorities if a.issued_sha256 == sha), None)
    if auth is None:
        return False, ["no sealed authority with the recorded authorisation hash"], None
    reasons: list[str] = []
    job_id = context.get("job_id")
    if not auth.sealed:
        reasons.append("authority record was edited without re-sealing")
    replacement = (
        auth.replacement_job == job_id and attempt_no == 2 and context.get("attempt_kind") == "replacement"
    )
    if job_id not in auth.job_ids and not replacement:
        reasons.append("job not in the authority's allowlist")
    if context.get("freeze_record_sha256") != auth.protocol_freeze_sha256:
        reasons.append("freeze record differs from the authority's")
    if context.get("source_fingerprint") != auth.source_fingerprint:
        reasons.append("source fingerprint differs from the authority's")
    if context.get("environment_fingerprint") != auth.environment_fingerprint:
        reasons.append("environment fingerprint differs from the authority's")
    t = _ts(start_time)
    if not (auth.issued_at <= t < auth.expires_at):
        reasons.append("started outside the authority's validity window")
    if auth.closed_at is not None and t >= auth.closed_at:
        reasons.append("started after the authority was revoked")
    return not reasons, reasons, auth


def classify_ledger_attempts(root: Path, job_keys: dict[str, str] | None = None) -> dict[str, Any]:
    """Every research-ledger attempt as PILOT, AUTHORIZED_HPO, UNAUTHORIZED or UNKNOWN (never by stage alone).

    Pilot attempts are validated by the pilot audit's own checks; an HPO attempt is AUTHORIZED_HPO only when
    its append-only campaign context names a sealed authority that covered the job when it started and its
    ledger identity is the job's frozen identity. DEV and TEST attempts have no authority yet (UNAUTHORIZED).
    """
    from elliptic_gnn.experiments.campaign_runner import LEDGER_FILE, campaign_hashes, run_identity
    from elliptic_gnn.experiments.hpo_campaign import hpo_specs
    from elliptic_gnn.infrastructure.ledger import Ledger

    root = Path(root)
    authorities = load_authorities(root)
    counts = {"PILOT": 0, "AUTHORIZED_HPO": 0, "UNAUTHORIZED": 0, "UNKNOWN": 0}
    problems: list[str] = []
    db = root / LEDGER_FILE
    if not db.is_file():
        return {"counts": counts, "problems": problems, "authorities": len(authorities)}
    keys: dict[str, str] | None = job_keys
    with Ledger(db) as ledger:
        for rec in ledger.attempts():
            stage = rec.identity.stage.value
            if stage == "pilot":
                counts["PILOT"] += 1
                continue
            if stage != "hpo":
                counts["UNAUTHORIZED"] += 1
                problems.append(f"{rec.attempt_id}: {stage} attempt without an authority")
                continue
            ctx = next(
                (
                    e["detail"]["campaign_context"]
                    for e in ledger.events(rec.attempt_id)
                    if "campaign_context" in e["detail"]
                ),
                None,
            )
            if ctx is None:
                counts["UNKNOWN"] += 1
                problems.append(f"{rec.attempt_id}: HPO attempt without a campaign context")
                continue
            if keys is None:
                h = campaign_hashes(root, require_freeze=False)
                keys = {s.job.job_id: run_identity(s, h).run_key() for s in hpo_specs(root, "provenance")}
            ok, why, _ = job_provenance(authorities, ctx, rec.start_time or rec.planned_at, rec.attempt_no)
            if keys.get(ctx.get("job_id")) != rec.run_key:
                ok, why = False, [*why, "ledger identity is not the job's frozen identity"]
            if ok:
                counts["AUTHORIZED_HPO"] += 1
            else:
                counts["UNAUTHORIZED"] += 1
                problems.append(f"{rec.attempt_id}: {why}")
    return {"counts": counts, "problems": problems[:20], "authorities": len(authorities)}


# ---------------------------------------------------------------- historical artifact inventory
#: Historical, append-never artifacts whose bytes must not change once written.
HISTORICAL_PREFIXES = (
    "artifacts/campaigns/",
    "artifacts/pilots/",
    "artifacts/manifests/",
    "data/manifests/",
    "configs/authorizations/",
)
#: Runtime files that are appended to or rewritten by design (checked separately or not at all).
VOLATILE = (
    "artifacts/manifests/ledger.sqlite",
    "artifacts/manifests/ledger.jsonl",
    "artifacts/manifests/test_access_audit.jsonl",
    ".execution.lock",
    "progress.jsonl",
)


def historical_inventory(root: Path) -> dict[str, Any]:
    """SHA-256 of every historical artifact file and the status and event count of every ledger attempt."""
    from elliptic_gnn.infrastructure.ledger import Ledger

    root = Path(root)
    files: dict[str, str] = {}
    for prefix in HISTORICAL_PREFIXES:
        base = root / prefix
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            rel = p.relative_to(root).as_posix()
            if (
                p.is_file()
                and not any(rel.endswith(v) or rel == v for v in VOLATILE)
                and "__pycache__" not in rel
            ):
                files[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    attempts: dict[str, str] = {}
    events: dict[str, int] = {}
    db = root / "artifacts" / "manifests" / "ledger.sqlite"
    if db.is_file():
        with Ledger(db) as ledger:
            for rec in ledger.attempts():
                attempts[rec.attempt_id] = rec.status.value
                events[rec.attempt_id] = len(ledger.events(rec.attempt_id))
    return {
        "schema_id": "historical-inventory/v1",
        "files": files,
        "ledger": {"attempts": attempts, "event_counts": events},
    }
