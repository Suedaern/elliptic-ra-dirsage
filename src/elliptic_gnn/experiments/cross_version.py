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
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from elliptic_gnn.config.hashing import config_hash
from elliptic_gnn.errors import IntegrityError

__all__ = [
    "SEMANTIC_SCOPE",
    "Authority",
    "build_compatibility_record",
    "classify_ledger_attempts",
    "compatibility_chain",
    "compatibility_record_path",
    "compatibility_sha256",
    "freeze_records",
    "historical_inventory",
    "job_provenance",
    "load_authorities",
    "verify_compatibility",
    "write_compatibility_record",
]

FREEZE_DIR = Path("artifacts") / "manifests" / "protocol_freeze"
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


def freeze_commit(root: Path, record: Path) -> str:
    """The commit that added a freeze record (it contains every file that record binds)."""
    out = _git(root, "log", "--diff-filter=A", "--format=%H", "--", record.as_posix()).decode().split()
    if not out:
        raise IntegrityError(f"{record} is not committed")
    return out[-1]


def _version_of(name: str) -> str:
    m = re.match(r"protocol_freeze_v(.+)\.json$", name)
    if not m:
        raise IntegrityError(f"not a freeze record name: {name}")
    return m.group(1)


def previous_freeze_path() -> Path:
    from elliptic_gnn.config.freeze import PREVIOUS_MANIFEST

    return FREEZE_DIR / PREVIOUS_MANIFEST


def compatibility_record_path() -> Path:
    """The compatibility record of the latest transition (previous freeze record -> current one)."""
    from elliptic_gnn.config.freeze import FREEZE_MANIFEST

    return (
        FREEZE_DIR / f"compatibility_v{_version_of(previous_freeze_path().name)}"
        f"_v{_version_of(FREEZE_MANIFEST.name)}.json"
    )


def freeze_records(root: Path) -> dict[str, dict[str, Any]]:
    """Every freeze record on disk by ``manifest_sha256`` (name, file hash, body)."""
    from elliptic_gnn.config.freeze import file_sha256

    out: dict[str, dict[str, Any]] = {}
    for p in sorted((Path(root) / FREEZE_DIR).glob("protocol_freeze_*.json")):
        body = json.loads(p.read_text(encoding="utf-8"))
        out[str(body.get("manifest_sha256"))] = {"name": p.name, "file_sha256": file_sha256(p), "body": body}
    return out


def _semantic_comparison(root: Path, old_commit: str, new_commit: str | None) -> dict[str, Any]:
    out = {}
    for cat, prefixes in SEMANTIC_SCOPE.items():
        old = _files_at_commit(root, old_commit, prefixes)
        new = _files_at_commit(root, new_commit, prefixes) if new_commit else _files_in_tree(root, prefixes)
        differing = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
        out[cat] = {
            "files": len(new),
            "from_sha256": _digest(old),
            "to_sha256": _digest(new),
            "identical": not differing and bool(new),
            "differing": differing,
        }
    return out


def _changed_implementation(root: Path, old_commit: str, new_commit: str | None) -> list[dict[str, Any]]:
    old = _files_at_commit(root, old_commit, ("src/",))
    new = _files_at_commit(root, new_commit, ("src/",)) if new_commit else _files_in_tree(root, ("src/",))
    return [
        {"path": k, "from_sha256": old.get(k), "to_sha256": new.get(k)}
        for k in sorted(set(old) | set(new))
        if old.get(k) != new.get(k)
    ]


def _hash_values(entry: dict[str, Any]) -> tuple[Any, ...]:
    """Digest values of a semantic or file entry, independent of the version labels used as keys."""
    return tuple(v for k, v in entry.items() if k.endswith("_sha256"))


def build_compatibility_record(root: Path) -> dict[str, Any]:
    """Compatibility record of the latest transition (previous freeze record -> current freeze record)."""
    import yaml

    from elliptic_gnn.config.freeze import (
        BOUND_FILES,
        CURRENT_AMENDMENT_KEY,
        FREEZE_MANIFEST,
        compare_freeze_records,
        file_sha256,
        verify_freeze_manifest,
    )

    root = Path(root)
    v = verify_freeze_manifest(root)
    if not v["passed"]:
        raise IntegrityError(f"current freeze record does not verify: {v['mismatches']}")
    prev = previous_freeze_path()
    old = json.loads((root / prev).read_text(encoding="utf-8"))
    new = json.loads((root / FREEZE_MANIFEST).read_text(encoding="utf-8"))
    if new["supersedes"].get(prev.name, {}).get("sha256") != file_sha256(root / prev):
        raise IntegrityError(f"the current freeze record does not supersede the bound {prev.name}")
    commit = freeze_commit(root, prev)
    cmp = compare_freeze_records(old, new)
    semantic = _semantic_comparison(root, commit, None)
    changed = _changed_implementation(root, commit, None)
    revocations = sorted((root / "artifacts" / "manifests" / "authorizations").glob("*.revocation.json"))
    amendment = BOUND_FILES[CURRENT_AMENDMENT_KEY]
    disclosure = (yaml.safe_load((root / amendment).read_text(encoding="utf-8")) or {}).get(
        "compatibility_disclosure", {}
    )
    compatible = bool(cmp["scientifically_equivalent"]) and all(s["identical"] for s in semantic.values())
    body: dict[str, Any] = {
        "schema_id": "cross-version-compatibility/v1",
        "campaign_id": "protocol",
        "from_version": {
            "protocol_version": old["protocol_version"],
            "record": prev.as_posix(),
            "manifest_sha256": old["manifest_sha256"],
            "file_sha256": file_sha256(root / prev),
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
        "changed_policy": disclosure,
        "historical_authorization": [json.loads(p.read_text(encoding="utf-8")) for p in revocations],
        "compatible": compatible,
    }
    body["record_sha256"] = config_hash(body)
    return body


def write_compatibility_record(root: Path) -> Path:
    from elliptic_gnn.infrastructure.atomic import atomic_write_json

    root = Path(root)
    path = root / compatibility_record_path()
    if path.exists():
        raise IntegrityError(f"{path.name} exists; a compatibility record is never overwritten")
    body = build_compatibility_record(root)
    if not body["compatible"]:
        raise IntegrityError("versions are not compatible: scientific or training semantics changed")
    atomic_write_json(path, body, overwrite=False)
    return path


def verify_link(root: Path, path: Path, records: dict[str, dict[str, Any]], *, head_sha: str) -> list[str]:
    """Integrity and semantics of one compatibility record (one transition). Empty list = verified."""
    from elliptic_gnn.config.freeze import compare_freeze_records, file_sha256

    root = Path(root)
    rec = json.loads(path.read_text(encoding="utf-8"))
    problems: list[str] = []
    if config_hash({k: v for k, v in rec.items() if k != "record_sha256"}) != rec.get("record_sha256"):
        return [f"{path.name}: record self-hash mismatch"]
    fv, tv = rec.get("from_version", {}), rec.get("to_version", {})
    old, new = records.get(fv.get("manifest_sha256", "")), records.get(tv.get("manifest_sha256", ""))
    if old is None or new is None:
        return [f"{path.name}: a freeze record of the transition is missing"]
    if old["file_sha256"] != fv.get("file_sha256") or new["file_sha256"] != tv.get("file_sha256"):
        problems.append(f"{path.name}: freeze record file hash differs")
    if new["body"]["supersedes"].get(old["name"], {}).get("sha256") != old["file_sha256"]:
        problems.append(f"{path.name}: the newer record does not supersede the older one")
    amend = rec.get("amendment") or {"path": "", "sha256": None}
    bound = {v["path"]: v["sha256"] for v in new["body"]["bound_files"].values()}
    if bound.get(amend["path"]) != amend["sha256"]:
        problems.append(
            f"{path.name}: amendment is not the one bound by the newer freeze record (unapproved transition)"
        )
    elif not (root / amend["path"]).is_file() or file_sha256(root / amend["path"]) != amend["sha256"]:
        problems.append(f"{path.name}: amendment record changed")
    if (
        not rec.get("compatible")
        or not compare_freeze_records(old["body"], new["body"])["scientifically_equivalent"]
    ):
        problems.append(f"{path.name}: transition is not scientifically equivalent")
    try:
        to_commit = (
            None if tv["manifest_sha256"] == head_sha else freeze_commit(root, FREEZE_DIR / new["name"])
        )
        semantic = _semantic_comparison(root, str(fv.get("freeze_commit")), to_commit)
    except IntegrityError as exc:
        return [*problems, f"{path.name}: {exc}"]
    stored = rec.get("semantic_scope", {})
    for cat, cur in semantic.items():
        if cat not in stored:
            problems.append(f"{path.name}: semantic category {cat} not recorded")
        elif (
            not stored[cat]["identical"]
            or not cur["identical"]
            or set(_hash_values(stored[cat])) != set(_hash_values(cur))
        ):
            problems.append(f"{path.name}: {cat} changed (model, training, data or preprocessing semantics)")
    return problems


def compatibility_chain(root: Path, *, head: Path | None = None) -> dict[str, Any]:
    """Verified chain of compatibility records ending at the current freeze record.

    Every transition is verified on its own (compatibility is not assumed to be transitive): integrity, the
    two
    freeze records, the approved amendment bound by the newer record, scientific equivalence and byte-
    identical
    scientific-semantics sources between the two freeze commits. Missing links, corrupted records, cycles and
    ambiguous (branching) chains fail. ``accepted_freezes`` lists the current record and every predecessor
    reachable through verified links.
    """
    from elliptic_gnn.config.freeze import FREEZE_MANIFEST

    root = Path(root)
    records = freeze_records(root)
    cur = root / (head or FREEZE_MANIFEST)  # ``head``: readiness before a new record exists
    if not cur.is_file():
        return {
            "passed": False,
            "problems": ["current freeze record missing"],
            "links": [],
            "accepted_freezes": [],
            "head_record_sha256": None,
        }
    head_sha = str(json.loads(cur.read_text(encoding="utf-8"))["manifest_sha256"])
    by_to: dict[str, list[Path]] = {}
    for p in sorted((root / FREEZE_DIR).glob("compatibility_*.json")):
        try:
            to = json.loads(p.read_text(encoding="utf-8"))["to_version"]["manifest_sha256"]
        except (KeyError, json.JSONDecodeError):
            return {
                "passed": False,
                "problems": [f"{p.name}: unreadable compatibility record"],
                "links": [],
                "accepted_freezes": [head_sha],
                "head_record_sha256": None,
            }
        by_to.setdefault(str(to), []).append(p)
    problems: list[str] = []
    links: list[dict[str, Any]] = []
    accepted = [head_sha]
    node = head_sha
    seen = {head_sha}
    while node in by_to:
        cands = by_to[node]
        if len(cands) > 1:
            problems.append(f"ambiguous chain: {len(cands)} records end at {node[:12]}")
            break
        path = cands[0]
        rec = json.loads(path.read_text(encoding="utf-8"))
        link_problems = verify_link(root, path, records, head_sha=head_sha)
        problems += link_problems
        links.append(
            {
                "record": path.name,
                "record_sha256": rec.get("record_sha256"),
                "from": rec["from_version"]["protocol_version"],
                "to": rec["to_version"]["protocol_version"],
                "verified": not link_problems,
                "numerical_policy_changed": bool(
                    (rec.get("changed_policy") or {}).get("numerical_acceptance")
                )
                and "unchanged" not in str((rec.get("changed_policy") or {}).get("numerical_acceptance")),
            }
        )
        node = rec["from_version"]["manifest_sha256"]
        if node in seen:
            problems.append("cyclic compatibility chain")
            break
        seen.add(node)
        if link_problems:
            break
        accepted.append(node)
    prev = root / previous_freeze_path()
    if head is None and prev.is_file():
        prev_sha = json.loads(prev.read_text(encoding="utf-8"))["manifest_sha256"]
        if prev_sha not in accepted:
            problems.append(f"missing compatibility link from {prev.name} to the current freeze record")
    head = links[0]["record_sha256"] if links else None
    return {
        "passed": not problems,
        "problems": problems,
        "links": links,
        "accepted_freezes": accepted,
        "head_record_sha256": head,
    }


def compatibility_sha256(root: Path) -> str | None:
    """Hash of the latest verified-or-not compatibility record (the chain head), if present."""
    path = Path(root) / compatibility_record_path()
    if not path.is_file():
        return None
    return str(json.loads(path.read_text(encoding="utf-8"))["record_sha256"])


def verify_compatibility(root: Path) -> dict[str, Any]:
    """Chain verification (kept under its v1.0.2 name and result keys for the existing callers)."""
    chain = compatibility_chain(root)
    return {
        "passed": chain["passed"] and bool(chain["links"]),
        "mismatches": chain["problems"] or ([] if chain["links"] else ["compatibility record missing"]),
        "record_sha256": chain["head_record_sha256"],
        "compatible": chain["passed"],
        "links": chain["links"],
        "accepted_freezes": chain["accepted_freezes"],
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
        elif schema == "main-campaign-authorization/v1":
            from elliptic_gnn.training.main_authorization import MainCampaignAuthorization

            m = MainCampaignAuthorization.model_validate(raw)
            out.append(
                Authority(
                    "main",
                    m.campaign_id,
                    m.campaign_id,
                    m.issued_hash(),
                    m.body_hash() == m.authorization_sha256,
                    m.protocol_freeze_sha256,
                    m.source_fingerprint,
                    m.environment_fingerprint,
                    m.issued_at,
                    m.expires_at,
                    m.closed_at,
                    frozenset(m.allowed_job_ids),
                )
            )
        elif schema == "operations-campaign-authorization/v1":
            from elliptic_gnn.training.operations_authorization import OperationsAuthorization

            o = OperationsAuthorization.model_validate(raw)
            out.append(
                Authority(
                    "operations",
                    o.campaign_id,
                    o.campaign_id,
                    o.issued_hash(),
                    o.body_hash() == o.authorization_sha256,
                    o.protocol_freeze_sha256,
                    o.source_fingerprint,
                    o.environment_fingerprint,
                    o.issued_at,
                    o.expires_at,
                    o.closed_at,
                    frozenset(op.op_id for op in o.operations),
                )
            )
        elif schema == "final-test-campaign-authorization/v1":
            from elliptic_gnn.training.final_test_authorization import FinalTestAuthorization

            f = FinalTestAuthorization.model_validate(raw)
            out.append(
                Authority(
                    "final_test",
                    f.authorization_id,
                    f.test_campaign_id,
                    f.issued_hash(),
                    f.body_hash() == f.authorization_sha256,
                    f.protocol_freeze_sha256,
                    f.source_fingerprint,
                    f.environment_fingerprint,
                    f.issued_at,
                    f.expires_at,
                    f.closed_at,
                    frozenset(op.op_id for op in f.operations),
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
    """Every research-ledger attempt as PILOT, AUTHORIZED_HPO, AUTHORIZED_MAIN, AUTHORIZED_OPERATIONS
    (v1.0.4),
    UNAUTHORIZED or UNKNOWN
    (never by
    stage alone).

    Pilot attempts are validated by the pilot audit's own checks; an HPO or DEV attempt is authorised only
    when its
    append-only campaign context names a sealed authority that covered the job when it started and its ledger
    identity is the job's frozen identity (HPO candidates, or the selected configuration of a main campaign).
    TEST attempts have no authority (UNAUTHORIZED).
    """
    from elliptic_gnn.experiments.campaign_runner import LEDGER_FILE, campaign_hashes, run_identity
    from elliptic_gnn.experiments.hpo_campaign import hpo_specs
    from elliptic_gnn.infrastructure.ledger import Ledger

    root = Path(root)
    authorities = load_authorities(root)
    counts = {
        "PILOT": 0,
        "AUTHORIZED_HPO": 0,
        "AUTHORIZED_MAIN": 0,
        "AUTHORIZED_OPERATIONS": 0,
        "AUTHORIZED_TEST": 0,
        "UNAUTHORIZED": 0,
        "UNKNOWN": 0,
    }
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
            if stage not in ("hpo", "dev", "test"):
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
                # a test-stage attempt without an authority context stays UNAUTHORIZED (never merely unknown)
                counts["UNAUTHORIZED" if stage == "test" else "UNKNOWN"] += 1
                problems.append(f"{rec.attempt_id}: {stage} attempt without a campaign context")
                continue
            if keys is None:
                h = campaign_hashes(root, require_freeze=False)
                keys = {s.job.job_id: run_identity(s, h).run_key() for s in hpo_specs(root, "provenance")}
                keys |= _main_keys(root, h)
                keys |= _operations_keys(root)
                keys |= _final_test_keys(root)
            ok, why, auth = job_provenance(authorities, ctx, rec.start_time or rec.planned_at, rec.attempt_no)
            if keys.get(ctx.get("job_id")) != rec.run_key:
                ok, why = False, [*why, "ledger identity is not the job's frozen identity"]
            if stage == "test":  # v1.0.5: only a final-test authority can back a test-stage attempt
                if ok and auth is not None and auth.kind == "final_test":
                    counts["AUTHORIZED_TEST"] += 1
                else:
                    counts["UNAUTHORIZED"] += 1
                    problems.append(f"{rec.attempt_id}: test attempt without a final-test authority {why}")
            elif ok and auth is not None and auth.kind == "final_test":
                counts["UNAUTHORIZED"] += 1
                problems.append(f"{rec.attempt_id}: {stage} attempt claims a final-test authority")
            elif ok and stage == "dev" and auth is not None and auth.kind == "operations":
                counts["AUTHORIZED_OPERATIONS"] += 1
            elif ok:
                counts["AUTHORIZED_HPO" if stage == "hpo" else "AUTHORIZED_MAIN"] += 1
            else:
                counts["UNAUTHORIZED"] += 1
                problems.append(f"{rec.attempt_id}: {why}")
    return {"counts": counts, "problems": problems[:20], "authorities": len(authorities)}


def _main_keys(root: Path, h: dict[str, str]) -> dict[str, str]:
    """Frozen run keys of every active main-campaign kind (empty when its selection manifest is absent)."""
    from elliptic_gnn.experiments.campaign_kinds import CAMPAIGN_KINDS
    from elliptic_gnn.experiments.campaign_runner import run_identity
    from elliptic_gnn.experiments.main_campaign import main_specs

    keys: dict[str, str] = {}
    for phase, kind in CAMPAIGN_KINDS.items():
        if kind.active and kind.config_source == "selection_manifest":
            try:
                keys |= {
                    s.job.job_id: run_identity(s, h).run_key() for s in main_specs(root, "provenance", phase)
                }
            except IntegrityError:
                continue
    return keys


def _final_test_keys(root: Path) -> dict[str, str]:
    """Frozen run keys of every final test operation (empty when the final test plan is absent; v1.0.5)."""
    from elliptic_gnn.finaltest.campaign import operation_run_keys
    from elliptic_gnn.finaltest.plan import CHECKPOINT_MANIFEST, load_final_manifest

    try:
        if load_final_manifest(root, CHECKPOINT_MANIFEST) is None:
            return {}
        return operation_run_keys(root)
    except (IntegrityError, FileNotFoundError, KeyError):
        return {}


def _operations_keys(root: Path) -> dict[str, str]:
    """Frozen run keys of every FAZ 8 operation (empty when its manifests are absent; amendment v1.0.4)."""
    from elliptic_gnn.experiments.phase8_campaign import operation_run_keys

    try:
        return operation_run_keys(root)
    except (IntegrityError, FileNotFoundError, KeyError):
        return {}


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
