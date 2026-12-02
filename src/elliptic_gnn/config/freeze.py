"""Protocol freeze manifest (PROTOCOL_FREEZE.md; FAZ 6C §20).

The manifest binds, by SHA-256, everything the FAZ 7-9 experiments must use unchanged:

* the frozen research protocol, experiment matrix, HPO candidate lists and protocol policies (thresholds,
  seeds, determinism, robustness, statistics, HPO selection, E2-TOPO, final checkpoints) and their sections;
* the dataset manifest, licence record, feature mapping and temporal partition manifest;
* the graph artifact root, graph index and graph manifests;
* the protocol documents (SAP, robustness, HPO, candidate matrix, experiment matrix, research protocol,
  determinism assessment, architecture and ablation specifications, metrics and thresholds);
* model architecture specifications (fingerprint of ``src/elliptic_gnn/models``, trainable parameter counts);
* the source fingerprint (``src/``), the environment fingerprint and the approving decision IDs.

It grants **no** execution authorisation. It lives outside ``src/`` and ``configs/`` so that neither
fingerprint contains it (no circular dependency), and it does not name a git commit: the final local commit
contains the manifest and the files it binds, and ``research freeze-verify`` recomputes every hash from the
working tree. Files are hashed with line endings normalised to LF (git ``core.autocrlf`` working copies).
The manifest is written once and never overwritten; a change after the freeze needs a new version.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from elliptic_gnn.config.hashing import config_hash
from elliptic_gnn.errors import IntegrityError

__all__ = [
    "BOUND_DOCS",
    "BOUND_FILES",
    "FREEZE_MANIFEST",
    "build_freeze_manifest",
    "compare_freeze_records",
    "file_sha256",
    "verify_freeze_manifest",
    "write_freeze_manifest",
]

FREEZE_DIR = Path("artifacts") / "manifests" / "protocol_freeze"
#: Authoritative freeze record: protocol v1.0.2, an implementation and numerical-validation amendment
#: (AMENDMENT_REQUEST_v1.0.2, conditionally approved, D-100). The scientific protocol files are the v1.0.0
#: files, byte-identical. v1.0.1 added the campaign execution infrastructure; v1.0.2 changes the checkpoint
#: round-trip
#: acceptance criterion for CUDA message-passing models (1e-6 -> 1e-5, integrity checks unchanged or stricter)
#: and adds artifact recovery, restricted continuation and cross-version provenance. Earlier records are kept
#: unchanged and their hashes are recorded under ``supersedes``.
#: v1.0.3 (D-105, implementation only) adds main-development campaign execution; scientific content and the
#: numerical policy are those of v1.0.2.
#: v1.0.4 (D-107, implementation only) adds FAZ 8 execution (E2-TOPO graphs, controlled training,
#: robustness and
#: cost inference, operations authorisation) and binds the FAZ 7B checkpoint, threshold and summary manifests.
#: v1.0.5 (D-109, implementation only) adds the final test infrastructure (lock lifecycle, final test plan and
#: checkpoint manifest, test data path, final-test authorisation) and historical-audit semantics (ERRATA
#: E-16).
#: v1.0.6 (D-111, implementation only) adds the FAZ 10 analysis orchestration (Method D, PF1-PF8, publication
#: outputs) over the immutable final test artifacts, the analysis-only authorisation and the E-18 formatting
#: normalisation; it binds the analysis plan and the final analysis inputs.
FREEZE_MANIFEST = FREEZE_DIR / "protocol_freeze_v1.0.6.json"
#: The record this one supersedes directly (the from-side of the latest compatibility record).
PREVIOUS_MANIFEST = "protocol_freeze_v1.0.5.json"
#: Bound-file key of the amendment introduced by the current version.
CURRENT_AMENDMENT_KEY = "final_analysis_amendment"
SUPERSEDED_MANIFESTS = {
    "protocol_freeze_v1.0.0.json": "source fingerprint computed over git-tracked files only (6 new, then "
    "untracked modules omitted); every other bound hash identical (ERRATA E-08)",
    "protocol_freeze_v1.0.0_r2.json": "implementation amendment v1.0.1 (campaign execution infrastructure; "
    "ERRATA E-09, D-98); scientific content identical",
    "protocol_freeze_v1.0.1.json": "implementation and numerical-validation amendment v1.0.2 (round-trip "
    "acceptance for CUDA message-passing models, recovery, continuation, cross-version provenance; "
    "ERRATA E-10, D-100); scientific content identical; the numerical acceptance criterion changed after "
    "partial HPO execution",
    "protocol_freeze_v1.0.2.json": "implementation amendment v1.0.3 (main-development campaign execution: "
    "campaign kinds, selected-configuration resolution, main-campaign authorisation, reuse registration, "
    "compatibility chain, aggregation; ERRATA E-12, D-105); scientific content and numerical policy "
    "identical",
    "protocol_freeze_v1.0.3.json": "implementation amendment v1.0.4 (FAZ 8 execution: E2-TOPO graph "
    "construction, "
    "inheritance resolution, SP and rewired-graph training paths, robustness and cost inference, operations "
    "authorisation, robustness aggregation; bound FAZ 7B manifests; ERRATA E-15, D-107); scientific "
    "content and "
    "numerical policy identical",
    "protocol_freeze_v1.0.4.json": "implementation amendment v1.0.5 (final test infrastructure: "
    "single-campaign lock lifecycle, final test plan and checkpoint manifest, locked-test data path, "
    "final-test authorisation; "
    "historical-audit semantics, ERRATA E-16; D-109); scientific content and numerical policy identical",
    "protocol_freeze_v1.0.5.json": "implementation amendment v1.0.6 (FAZ 10 analysis orchestration over the "
    "immutable final test artifacts: Method D, PF1-PF8, Holm bookkeeping, publication tables and figures, "
    "analysis-only authorisation; ERRATA E-18 formatting normalisation; D-111); scientific content, "
    "statistical "
    "methodology and numerical policy identical",
}
PROTOCOL_VERSION = "1.0.6"
#: Version of the scientific protocol files (research protocol and experiment matrix), unchanged by v1.0.1.
SCIENTIFIC_PROTOCOL_VERSION = "1.0.0"
IMPLEMENTATION_FILES = (
    "src/elliptic_gnn/experiments/campaign_runner.py",
    "src/elliptic_gnn/experiments/hpo_campaign.py",
    "src/elliptic_gnn/training/campaign_authorization.py",
    "src/elliptic_gnn/infrastructure/ledger.py",
    "src/elliptic_gnn/config/freeze.py",
    "src/elliptic_gnn/cli/main.py",
    "src/elliptic_gnn/experiments/numerical_validation.py",
    "src/elliptic_gnn/experiments/hpo_continuation.py",
    "src/elliptic_gnn/experiments/cross_version.py",
    "src/elliptic_gnn/experiments/pilot_audit.py",
    "src/elliptic_gnn/training/continuation_authorization.py",
    "src/elliptic_gnn/training/freeze_sentinels.py",
    "src/elliptic_gnn/experiments/campaign_kinds.py",
    "src/elliptic_gnn/experiments/main_campaign.py",
    "src/elliptic_gnn/training/main_authorization.py",
    "src/elliptic_gnn/experiments/e2_topo.py",
    "src/elliptic_gnn/experiments/phase8_campaign.py",
    "src/elliptic_gnn/training/operations_authorization.py",
    "src/elliptic_gnn/experiments/historical_audit.py",
    "src/elliptic_gnn/finaltest/plan.py",
    "src/elliptic_gnn/finaltest/data.py",
    "src/elliptic_gnn/finaltest/campaign.py",
    "src/elliptic_gnn/training/final_test_authorization.py",
    "src/elliptic_gnn/infrastructure/test_access.py",
    "src/elliptic_gnn/training/authorization.py",
    "src/elliptic_gnn/analysis/__init__.py",
    "src/elliptic_gnn/analysis/inputs.py",
    "src/elliptic_gnn/analysis/contrasts.py",
    "src/elliptic_gnn/analysis/method_d.py",
    "src/elliptic_gnn/analysis/descriptive.py",
    "src/elliptic_gnn/analysis/consistency.py",
    "src/elliptic_gnn/analysis/report.py",
    "src/elliptic_gnn/analysis/plan.py",
    "src/elliptic_gnn/analysis/runner.py",
    "src/elliptic_gnn/analysis/synthetic.py",
)
BOUND_FILES = {
    "research_protocol": "configs/protocols/research_protocol_v1.0.0.yaml",
    "experiment_matrix": "configs/experiments/experiment_matrix_v1.0.0.yaml",
    "hpo_candidate_lists": "configs/experiments/hpo_candidates_final.yaml",
    "protocol_policies": "configs/protocols/protocol_policies_v1.0.0.yaml",
    "project_config": "configs/project.yaml",
    "executed_pilot_plan": "configs/experiments/pilot_plan_draft.yaml",
    "dataset_manifest": "data/manifests/dataset_manifest.json",
    "license_record": "data/manifests/license_record.json",
    "feature_mapping": "data/manifests/feature_mapping.json",
    "temporal_partitions": "data/manifests/partition_manifest.json",
    "graph_construction_manifest": "artifacts/manifests/graphs/graph_construction_manifest.json",
    "scaler_manifest": "artifacts/manifests/graphs/scaler_manifest.json",
    "proxy_scaler_manifest": "artifacts/manifests/graphs/proxy_scaler_manifest.json",
    "perturbation_manifest": "artifacts/manifests/graphs/perturbation_manifest.json",
    "sp_permutation_manifest": "artifacts/manifests/graphs/sp_permutation_manifest.json",
    "implementation_amendment": "configs/protocols/amendment_v1.0.1.yaml",
    "numerical_validation_amendment": "configs/protocols/amendment_v1.0.2.yaml",
    "main_campaign_amendment": "configs/protocols/amendment_v1.0.3.yaml",
    "phase8_amendment": "configs/protocols/amendment_v1.0.4.yaml",
    "final_test_amendment": "configs/protocols/amendment_v1.0.5.yaml",
    "final_analysis_amendment": "configs/protocols/amendment_v1.0.6.yaml",
}
#: Research artifacts bound by hash when present (``None`` when absent, e.g. in synthetic repositories).
BOUND_ARTIFACTS = {
    "hpo_selection_manifest": "artifacts/manifests/hpo/hpo_selection_FAZ7A-HPO.json",
    "main_checkpoint_manifest": "artifacts/manifests/main/main_checkpoint_manifest_FAZ7B-MAIN.json",
    "main_threshold_manifest": "artifacts/manifests/main/validation_threshold_manifest_FAZ7B-MAIN.json",
    "main_development_summary": "artifacts/manifests/main/main_development_summary_FAZ7B-MAIN.json",
    "final_checkpoint_manifest": "artifacts/manifests/finaltest/final_checkpoint_manifest.json",
    "final_test_plan": "artifacts/manifests/finaltest/final_test_plan.json",
    "final_metric_manifest": "artifacts/manifests/finaltest/final_metric_manifest_FAZ9-FINAL-A1.json",
    "final_prediction_manifest": "artifacts/manifests/finaltest/final_prediction_manifest_FAZ9-FINAL-A1.json",
    "faz10_analysis_input_manifest": "artifacts/manifests/finaltest/faz10_analysis_input_manifest.json",
    "final_analysis_plan": "artifacts/manifests/analysis/faz10_analysis_plan.json",
}
BOUND_DOCS = (
    "docs/RESEARCH_PROTOCOL.md",
    "docs/STATISTICAL_ANALYSIS_PLAN.md",
    "docs/STRUCTURAL_ROBUSTNESS_PROTOCOL.md",
    "docs/HPO_PROTOCOL.md",
    "docs/HPO_CANDIDATE_MATRIX.md",
    "docs/EXPERIMENT_MATRIX.md",
    "docs/CUDA_DETERMINISM_ASSESSMENT.md",
    "docs/PROPOSED_ARCHITECTURE.md",
    "docs/CONTROLLED_ABLATION_MODELS.md",
    "docs/EVALUATION_METRICS.md",
    "docs/THRESHOLD_SELECTION.md",
)
POLICY_SECTIONS = (
    "training_limits",
    "hpo_selection",
    "threshold_policy",
    "final_checkpoint_policy",
    "seed_policy",
    "determinism_policy",
    "statistical_analysis",
    "robustness_protocol",
    "e2_topo_protocol",
    "claim_boundaries",
)
APPROVALS = (
    "D-04",
    "D-18",
    "D-56",
    "D-69",
    "D-73",
    "D-74",
    "D-80",
    "D-82",
    "D-83",
    "D-85",
    "D-88",
    "D-89",
    "D-90",
    "D-91",
    "D-92",
    "D-93",
    "D-94",
    "D-96",
    "D-97",
    "D-98",
    "D-100",
    "D-105",
    "D-107",
    "D-109",
    "D-111",
)


def file_sha256(path: Path) -> str:
    """SHA-256 with CRLF normalised to LF (stable across autocrlf working copies)."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _model_specs() -> dict[str, Any]:
    from elliptic_gnn.experiments.hpo_candidates import candidate_config
    from elliptic_gnn.models.baselines import make_baseline
    from elliptic_gnn.models.gnn.networks import count_parameters

    anchor = {"hidden_dim": 64, "lr": 1e-3, "dropout": 0.2, "weight_decay": 5e-4}
    out = {}
    for m in (
        "mlp",
        "sage",
        "dirsage",
        "dirsage_g",
        "ra_dirsage",
        "ri_dirsage_g",
        "sp_dirsage",
        "dirsage_uniform",
    ):
        model: Any = make_baseline(candidate_config(m, anchor))
        out[m] = {"trainable_parameters_tx_h64": int(count_parameters(model.net)["total"])}
    return out


def build_freeze_manifest(root: Path) -> dict[str, Any]:
    from elliptic_gnn.graphs.pipeline import GraphPipeline
    from elliptic_gnn.infrastructure.environment import environment_fingerprint
    from elliptic_gnn.infrastructure.provenance import tree_fingerprint

    root = Path(root)
    files = {k: {"path": v, "sha256": file_sha256(root / v)} for k, v in BOUND_FILES.items()}
    docs = {d: file_sha256(root / d) for d in BOUND_DOCS}
    policies = yaml.safe_load((root / BOUND_FILES["protocol_policies"]).read_text(encoding="utf-8"))
    missing = [s for s in POLICY_SECTIONS if s not in policies]
    if missing:
        raise IntegrityError(f"protocol policies lack sections {missing}")
    sections = {s: config_hash(policies[s]) for s in POLICY_SECTIONS}
    hpo = yaml.safe_load((root / BOUND_FILES["hpo_candidate_lists"]).read_text(encoding="utf-8"))
    proto = yaml.safe_load((root / BOUND_FILES["research_protocol"]).read_text(encoding="utf-8"))
    matrix = yaml.safe_load((root / BOUND_FILES["experiment_matrix"]).read_text(encoding="utf-8"))
    pipe = GraphPipeline(root)
    body: dict[str, Any] = {
        "schema_id": "protocol-freeze/v1",
        "protocol_version": PROTOCOL_VERSION,
        "scientific_protocol_version": SCIENTIFIC_PROTOCOL_VERSION,
        "amendment": "implementation and numerical validation (v1.0.1 campaign execution infrastructure; "
        "v1.0.2 round-trip acceptance for CUDA message-passing models, recovery, continuation, cross-version "
        "provenance; v1.0.3 main-development campaign execution; v1.0.4 FAZ 8 execution; v1.0.5 final test "
        "infrastructure; v1.0.6 FAZ 10 analysis orchestration); scientific content and statistical "
        "methodology "
        "unchanged; numerical acceptance criterion changed in v1.0.2 only",
        "status": "FROZEN",
        "grants_execution_authorization": False,
        "research_protocol_status": [proto.get("status"), proto.get("version"), proto.get("frozen")],
        "experiment_matrix_status": [matrix.get("status"), matrix.get("version"), matrix.get("frozen")],
        "bound_files": files,
        "bound_documents": docs,
        "policy_section_hashes": sections,
        "hpo_candidates_sha256": hpo.get("candidates_sha256"),
        "graph_artifacts": {
            "root": f"artifacts/graphs/{pipe.store.root_hash}",
            "index_sha256": hashlib.sha256(pipe.store.index_path.read_bytes()).hexdigest(),
            "artifact_count": len(pipe.store.index),
        },
        "model_architecture": {
            "models_source_fingerprint": tree_fingerprint(root, "src/elliptic_gnn/models"),
            "specifications": _model_specs(),
        },
        "source_fingerprint": tree_fingerprint(root, "src"),
        "bound_artifacts": {
            k: {"path": v, "sha256": file_sha256(root / v) if (root / v).is_file() else None}
            for k, v in BOUND_ARTIFACTS.items()
        },
        "implementation_files": {
            f: file_sha256(root / f) if (root / f).is_file() else None for f in IMPLEMENTATION_FILES
        },
        "environment_fingerprint": environment_fingerprint()["fingerprint"],
        "approval_decisions": list(APPROVALS),
        "relationship_to_git": "the final local commit contains this manifest and every bound file; the "
        "manifest names no commit (no circular dependency); verify with `research freeze-verify`",
        "change_control": "post-freeze changes need a change request, justification, impact analysis, "
        "version increment, user approval and an ERRATA/amendment record; this file is never overwritten",
    }
    body["supersedes"] = {
        name: {
            "reason": reason,
            "sha256": file_sha256(root / FREEZE_DIR / name) if (root / FREEZE_DIR / name).is_file() else None,
        }
        for name, reason in SUPERSEDED_MANIFESTS.items()
    }
    body["manifest_sha256"] = config_hash(body)
    return body


def write_freeze_manifest(root: Path) -> Path:
    root = Path(root)
    path = root / FREEZE_MANIFEST
    if path.exists():
        raise IntegrityError(f"{FREEZE_MANIFEST} exists; a frozen manifest is never overwritten")
    manifest = build_freeze_manifest(root)
    expected = ["FROZEN", SCIENTIFIC_PROTOCOL_VERSION, True]
    statuses = {
        "protocol": manifest["research_protocol_status"],
        "matrix": manifest["experiment_matrix_status"],
    }
    bad = [k for k, v in statuses.items() if v != expected]
    if bad:
        raise IntegrityError(f"{bad} not FROZEN at version {SCIENTIFIC_PROTOCOL_VERSION}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as fh:
        fh.write(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return path


def verify_freeze_manifest(root: Path, *, check_environment: bool = True) -> dict[str, Any]:
    """Recompute every bound hash; report each mismatch (an empty list means the freeze holds)."""
    root = Path(root)
    path = root / FREEZE_MANIFEST
    if not path.is_file():
        return {"present": False, "passed": False, "mismatches": ["manifest missing"]}
    stored = json.loads(path.read_text(encoding="utf-8"))
    mismatches = []
    if config_hash({k: v for k, v in stored.items() if k != "manifest_sha256"}) != stored.get(
        "manifest_sha256"
    ):
        mismatches.append("manifest self-hash")
    current = build_freeze_manifest(root)
    for key in (
        "research_protocol_status",
        "experiment_matrix_status",
        "policy_section_hashes",
        "hpo_candidates_sha256",
        "graph_artifacts",
        "model_architecture",
        "source_fingerprint",
        "implementation_files",
        "grants_execution_authorization",
        "supersedes",
        "scientific_protocol_version",
        "bound_artifacts",
    ):
        if stored.get(key) != current.get(key):
            mismatches.append(key)
    for k, v in stored["bound_files"].items():
        if current["bound_files"].get(k) != v:
            mismatches.append(f"bound file {k}")
    for d, h in stored["bound_documents"].items():
        if current["bound_documents"].get(d) != h:
            mismatches.append(f"bound document {d}")
    env_changed = stored.get("environment_fingerprint") != current.get("environment_fingerprint")
    if check_environment and env_changed:
        mismatches.append("environment fingerprint")
    return {
        "present": True,
        "passed": not mismatches,
        "mismatches": mismatches,
        "manifest_sha256": stored.get("manifest_sha256"),
        "protocol_version": stored.get("protocol_version"),
        "environment_changed": env_changed,
        "grants_execution_authorization": stored.get("grants_execution_authorization"),
    }


def compare_freeze_records(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """Scientific equivalence of two freeze records: file-level hash equality per bound item and semantic
    equality of every scientific section. Implementation-only items (source fingerprint, implementation
    files, the amendment record, approvals) are reported separately and may differ."""
    scientific_files = sorted(set(old["bound_files"]) & set(new["bound_files"]))
    files = {k: old["bound_files"][k] == new["bound_files"][k] for k in scientific_files}
    docs = {d: old["bound_documents"].get(d) == h for d, h in new["bound_documents"].items()}
    sections = {s: old["policy_section_hashes"].get(s) == h for s, h in new["policy_section_hashes"].items()}
    semantic = {
        "research_protocol_status": old["research_protocol_status"] == new["research_protocol_status"],
        "experiment_matrix_status": old["experiment_matrix_status"] == new["experiment_matrix_status"],
        "hpo_candidates": old["hpo_candidates_sha256"] == new["hpo_candidates_sha256"],
        "graph_artifacts": old["graph_artifacts"] == new["graph_artifacts"],
        "model_architecture_fingerprint": old["model_architecture"]["models_source_fingerprint"]
        == new["model_architecture"]["models_source_fingerprint"],
        "model_parameter_counts": old["model_architecture"]["specifications"]
        == new["model_architecture"]["specifications"],
        "environment": old["environment_fingerprint"] == new["environment_fingerprint"],
    }
    implementation = {
        "source_fingerprint_changed": old["source_fingerprint"] != new["source_fingerprint"],
        "added_bound_files": sorted(set(new["bound_files"]) - set(old["bound_files"])),
        "removed_bound_files": sorted(set(old["bound_files"]) - set(new["bound_files"])),
        "protocol_version": [old.get("protocol_version"), new.get("protocol_version")],
    }
    equivalent = (
        all(files.values())
        and all(docs.values())
        and all(sections.values())
        and all(semantic.values())
        and not implementation["removed_bound_files"]
    )
    return {
        "scientifically_equivalent": equivalent,
        "file_level": files,
        "documents": docs,
        "policy_sections": sections,
        "semantic": semantic,
        "implementation_only": implementation,
    }
