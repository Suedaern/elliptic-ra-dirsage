"""Historical-audit semantics for completed, revoked campaign authorisations (amendment v1.0.5; ERRATA E-16).

Two different questions are kept apart:

* **Active execution** (unchanged): may this authorisation run a job *now*? It must be the current, sealed,
  unrevoked,
  unexpired record bound to the *current* freeze record and every live binding (guards in ``training/``).
* **Historical audit** (this module): was this authorisation valid evidence *when the campaign ran*, and are
  its
  artifacts compatible with their intended current use? It is verified against the freeze record it was issued
  under, not against the newest one:

  1. the authorisation is sealed (its content reproduces its hash);
  2. its original freeze record exists among the stored freeze records;
  3. that record is in the verified compatibility chain;
  4. the authorisation's source and environment fingerprints equal those recorded in that freeze record;
  5. its compatibility-chain head (when it binds one) is a verified link of the chain;
  6. it was revoked and closed after the campaign (a revoked, completed authorisation remains valid historical
     evidence; a still-active one is audited strictly);
  7. every compatibility transition from its freeze record to the current one is compatible and leaves the
     use-critical semantic categories (models, training loop, checkpoint format, data adapter, features /
     proxies /
     graphs, dataset and splits, metrics, thresholds) identical.

Job-level evidence (each attempt started inside the authorisation window and before revocation, with the
original
freeze, source and environment; job identity, configuration and artifact hashes) is checked by the existing
campaign
audits through :func:`cross_version.job_provenance` and the aggregation of each campaign. Nothing here
creates or
rewrites an authorisation.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

__all__ = [
    "USE_CRITICAL_CATEGORIES",
    "compatible_for_use",
    "enrich_links",
    "historical_binding",
    "lock_consistent",
]

#: Semantic categories whose change would make historical checkpoints or predictions incompatible with
#: current use.
USE_CRITICAL_CATEGORIES = (
    "model_implementation",
    "training_objective_optimizer_loop",
    "checkpoint_format_and_selection",
    "data_adapter",
    "feature_proxy_and_graph_construction",
    "dataset_and_splits",
    "ap_and_metrics",
    "threshold_policy",
)


def compatible_for_use(
    links: list[dict[str, Any]], records: dict[str, dict[str, Any]], from_freeze: str
) -> list[str]:
    """Problems with the transitions from ``from_freeze`` to the head (empty list: compatible for current
    use).

    ``links`` are the verified chain links (newest first), each with its stored compatibility record under
    ``record_body`` (:func:`enrich_links`).
    """
    problems: list[str] = []
    current = from_freeze
    by_from = {link.get("from_manifest_sha256"): link for link in links}
    seen = 0
    while current in by_from:
        link = by_from[current]
        rec = link.get("record_body") or {}
        if not link.get("verified", False) or rec.get("compatible") is not True:
            problems.append(
                f"transition {link.get('from')} -> {link.get('to')} is not a verified compatible link"
            )
        scope = rec.get("semantic_scope", {})
        changed = [c for c in USE_CRITICAL_CATEGORIES if not scope.get(c, {}).get("identical", False)]
        if changed:
            problems.append(f"transition {link.get('from')} -> {link.get('to')} changes {changed}")
        current = str(link.get("to_manifest_sha256"))
        seen += 1
        if seen > len(links):  # pragma: no cover - a cycle cannot be built from write-once records
            problems.append("compatibility chain contains a cycle")
            break
    if from_freeze not in records:
        problems.append("original freeze record missing")
    return problems


def enrich_links(root: Path, links: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Chain links with their stored compatibility record and from / to freeze hashes."""
    import json

    from elliptic_gnn.config.freeze import FREEZE_DIR

    out = []
    for link in links:
        rec = json.loads((Path(root) / FREEZE_DIR / str(link["record"])).read_text(encoding="utf-8"))
        out.append(
            link
            | {
                "record_body": rec,
                "from_manifest_sha256": rec["from_version"]["manifest_sha256"],
                "to_manifest_sha256": rec["to_version"]["manifest_sha256"],
            }
        )
    return out


def historical_binding(
    root: Path,
    *,
    sealed: bool,
    protocol_freeze_sha256: str,
    source_fingerprint: str | None,
    environment_fingerprint: str | None,
    compatibility_chain_head_sha256: str | None,
    revoked: bool,
    closed_at: datetime | None,
) -> dict[str, Any]:
    """Historical validity of one authorisation (see module docstring); ``passed`` combines every check."""
    from elliptic_gnn.experiments.cross_version import compatibility_chain, freeze_records

    root = Path(root)
    records = freeze_records(root)
    chain = compatibility_chain(root)
    original = records.get(protocol_freeze_sha256, {}).get("body", {})
    link_records = [link.get("record_sha256") for link in chain.get("links", [])]
    checks = {
        "sealed": sealed,
        "original_freeze_present": protocol_freeze_sha256 in records,
        "original_freeze_in_verified_chain": chain["passed"]
        and protocol_freeze_sha256 in chain["accepted_freezes"],
        "source_matches_original_freeze": bool(original)
        and source_fingerprint == original.get("source_fingerprint"),
        "environment_matches_original_freeze": bool(original)
        and environment_fingerprint == original.get("environment_fingerprint"),
        "chain_head_is_verified_link": compatibility_chain_head_sha256 is None
        or compatibility_chain_head_sha256 in link_records,
        "revoked_after_completion": revoked and closed_at is not None,
    }
    use = compatible_for_use(enrich_links(root, chain.get("links", [])), records, protocol_freeze_sha256)
    checks["compatible_for_current_use"] = not use
    return {
        "passed": all(checks.values()),
        "mode": "historical",
        "checks": checks,
        "original_freeze_version": original.get("protocol_version"),
        "problems": use,
    }


def lock_consistent(root: Path, status: dict[str, Any]) -> bool:
    """Final test lock check for historical audits (v1.0.5): untouched (LOCKED 0/1), or used within the
    campaign limit
    by test-stage attempts that are all backed by a final-test authority (no unauthorised attempt)."""
    if status["state"] == "LOCKED" and status["campaigns_executed"] == 0:
        return True
    if status["campaigns_executed"] > status["campaigns_allowed"]:
        return False
    from elliptic_gnn.experiments.cross_version import classify_ledger_attempts

    counts = classify_ledger_attempts(Path(root))["counts"]
    return bool(counts["UNAUTHORIZED"] == 0 and counts.get("AUTHORIZED_TEST", 0) > 0)
