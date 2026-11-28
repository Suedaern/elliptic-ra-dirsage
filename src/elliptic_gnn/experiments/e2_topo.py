"""E2-TOPO training-topology graphs (amendment v1.0.4; frozen ``e2_topo_protocol``, D-93).

Every development snapshot of F3 (training 1-28, validation 29-34) is replaced by its directed degree-
preserving
rewiring, generated once with ``graphs.perturb.rewire_edges`` and ``perturbation_rng(404, "P2", 1.0, t)``
(target ratio
1.0, attempt budget 100 x |E_t|); the one realisation is shared by both models and all seeds. Features,
labels and node
sets are unchanged. The graph code itself (``graphs/``) is not changed: this module only calls it, validates
the result
and stores it outside the frozen graph store index:

* ``artifacts/graphs/<root>/e2_topo/seed404/snapshot_XX.npz`` (write-once, git-ignored like every graph
  artifact);
* ``artifacts/graphs/<root>/e2_topo/e2_topo_manifest.json`` (per-snapshot original and rewired hashes,
  target, achieved
  ratio, attempts, accepted swaps, degree / self-loop / duplicate / edge-count checks, status; pooled edge-
  weighted
  ratio).

Failure policy: a generator error or an invalid graph is FAILED (no fallback, never the clean graph); a low
achieved
ratio is reported, never hidden. No test-period graph is built here.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np

from elliptic_gnn.config.hashing import config_hash
from elliptic_gnn.errors import IntegrityError

__all__ = [
    "E2_SEED",
    "E2_STEPS",
    "E2_TARGET",
    "apply_e2_topology",
    "build_e2_graphs",
    "e2_dir",
    "load_e2_manifest",
    "validate_rewired",
    "verify_e2_graphs",
]

E2_SEED = 404
E2_TARGET = 1.0
E2_STEPS = tuple(range(1, 35))  # F3 training 1-28 and validation 29-34; never the test period


def e2_dir(root: Path) -> Path:
    from elliptic_gnn.graphs.pipeline import GraphPipeline

    pipe = GraphPipeline(root)
    return Path(root) / "artifacts" / "graphs" / pipe.store.root_hash / "e2_topo"


def _edge_sha(ei: np.ndarray) -> str:
    from elliptic_gnn.models.data import edge_index_sha256

    return str(edge_index_sha256(np.asarray(ei, dtype=np.int64)))


def validate_rewired(original: np.ndarray, rewired: np.ndarray, n_nodes: int) -> dict[str, bool]:
    """Structural invariants of a degree-preserving rewiring (every value must be True)."""
    o, r = np.asarray(original, dtype=np.int64), np.asarray(rewired, dtype=np.int64)
    keys = r[0] * max(n_nodes, 1) + r[1] if r.size else np.zeros(0, np.int64)
    return {
        "edge_count_preserved": o.shape == r.shape,
        "nodes_in_range": bool(r.size == 0 or (r.min() >= 0 and r.max() < n_nodes)),
        "out_degree_preserved": bool(
            np.array_equal(np.bincount(o[0], minlength=n_nodes), np.bincount(r[0], minlength=n_nodes))
        ),
        "in_degree_preserved": bool(
            np.array_equal(np.bincount(o[1], minlength=n_nodes), np.bincount(r[1], minlength=n_nodes))
        ),
        "no_self_loops": bool(r.size == 0 or not np.any(r[0] == r[1])),
        "no_duplicate_edges": bool(np.unique(keys).size == keys.size),
    }


def _npz_bytes(ei: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, edge_index=np.asarray(ei, dtype=np.int64))
    return buf.getvalue()


def build_e2_graphs(root: Path, *, steps: tuple[int, ...] = E2_STEPS) -> dict[str, Any]:
    """Generate, validate and store the E2-TOPO graphs once (refuses if the manifest exists)."""
    from elliptic_gnn.graphs.perturb import perturbation_rng, rewire_edges
    from elliptic_gnn.graphs.pipeline import GraphPipeline
    from elliptic_gnn.infrastructure.atomic import atomic_write_bytes, atomic_write_json

    root = Path(root)
    pipe = GraphPipeline(root)
    out_dir = e2_dir(root)
    manifest_path = out_dir / "e2_topo_manifest.json"
    if manifest_path.exists():
        raise IntegrityError("E2-TOPO graphs exist; they are generated once and never overwritten")
    records = []
    failed: list[str] = []
    for t in steps:
        if t >= 35:
            raise IntegrityError("E2-TOPO graphs are development graphs only (steps 1-34)")
        topo = pipe.load_topology(t)
        ei = np.asarray(topo.edge_index, dtype=np.int64)
        n = int(topo.tx_ids.size)
        rec: dict[str, Any] = {
            "snapshot": t,
            "n_nodes": n,
            "n_edges": int(ei.shape[1]),
            "original_sha256": _edge_sha(ei),
        }
        try:
            res = rewire_edges(ei, n, E2_TARGET, perturbation_rng(E2_SEED, "P2", E2_TARGET, t))
            new = np.asarray(res.edge_index, dtype=np.int64)
            checks = validate_rewired(ei, new, n)
        except Exception as exc:  # generator error: FAILED, no fallback
            rec |= {"status": "FAILED", "error": f"{type(exc).__name__}: {exc}"}
            failed.append(f"snapshot {t}")
            records.append(rec)
            continue
        if not all(checks.values()):
            rec |= {"status": "FAILED", "checks": checks}
            failed.append(f"snapshot {t}: {[k for k, v in checks.items() if not v]}")
            records.append(rec)
            continue
        data = _npz_bytes(new)
        rel = Path("seed404") / f"snapshot_{t:02d}.npz"
        (out_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(out_dir / rel, data, overwrite=False)
        rec |= {
            "status": "ACHIEVED" if res.target_reached else "BELOW_TARGET",
            "file": rel.as_posix(),
            "file_sha256": hashlib.sha256(data).hexdigest(),
            "rewired_sha256": _edge_sha(new),
            "target_ratio": E2_TARGET,
            "achieved_ratio": float(res.achieved),
            "replaced_edges": int(res.removed_original),
            "attempts": int(res.attempts),
            "attempt_budget": 100 * int(ei.shape[1]),
            "accepted_swaps": int(getattr(res, "accepted", 0) or 0),
            "checks": checks,
        }
        records.append(rec)
    ok = [r for r in records if r["status"] != "FAILED"]
    edges = sum(r["n_edges"] for r in ok)
    pooled = sum(r["achieved_ratio"] * r["n_edges"] for r in ok) / edges if edges else 0.0
    body: dict[str, Any] = {
        "schema_id": "e2-topo-manifest/v1",
        "protocol": "e2_topo_protocol (D-93): directed double-edge swap, target 1.0, seed 404, "
        "100 x |E| attempts, one shared realisation",
        "graph_artifact_root": f"artifacts/graphs/{pipe.store.root_hash}",
        "graph_index_sha256": hashlib.sha256(pipe.store.index_path.read_bytes()).hexdigest(),
        "steps": list(steps),
        "status": "FAILED" if failed else "COMPLETE",
        "failures": failed,
        "pooled_edge_weighted_achieved_ratio": pooled,
        "snapshots": records,
        "test_period_graphs": "not constructed (phase 9 only, under test authorisation)",
    }
    body["manifest_sha256"] = config_hash(body)
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(manifest_path, body, overwrite=False)
    return body


def load_e2_manifest(root: Path) -> dict[str, Any] | None:
    path = e2_dir(root) / "e2_topo_manifest.json"
    if not path.is_file():
        return None
    body = json.loads(path.read_text(encoding="utf-8"))
    if config_hash({k: v for k, v in body.items() if k != "manifest_sha256"}) != body.get("manifest_sha256"):
        raise IntegrityError("E2-TOPO manifest self-hash mismatch")
    return dict(body)


def verify_e2_graphs(root: Path) -> dict[str, Any]:
    """Re-verify every stored E2-TOPO graph against the manifest and the clean topology."""
    from elliptic_gnn.graphs.pipeline import GraphPipeline

    try:
        body = load_e2_manifest(root)
    except IntegrityError as exc:
        return {"passed": False, "problems": [str(exc)]}
    if body is None:
        return {"passed": False, "problems": ["E2-TOPO manifest missing"]}
    pipe = GraphPipeline(root)
    problems = list(body["failures"])
    for rec in body["snapshots"]:
        if rec["status"] == "FAILED":
            continue
        path = e2_dir(root) / rec["file"]
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != rec["file_sha256"]:
            problems.append(f"snapshot {rec['snapshot']}: rewired graph file missing or changed")
            continue
        topo = pipe.load_topology(rec["snapshot"])
        if _edge_sha(topo.edge_index) != rec["original_sha256"]:
            problems.append(f"snapshot {rec['snapshot']}: clean graph differs from the recorded original")
        with np.load(path) as z:
            new = z["edge_index"]
        checks = validate_rewired(topo.edge_index, new, int(topo.tx_ids.size))
        if not all(checks.values()) or _edge_sha(new) != rec["rewired_sha256"]:
            problems.append(f"snapshot {rec['snapshot']}: invalid rewired graph {checks}")
    return {
        "passed": not problems and body["status"] == "COMPLETE",
        "problems": problems,
        "manifest_sha256": body["manifest_sha256"],
        "pooled_achieved_ratio": body["pooled_edge_weighted_achieved_ratio"],
    }


def apply_e2_topology(root: Path, fold: Any) -> tuple[Any, dict[str, Any]]:
    """The fold with every training and validation snapshot on its verified E2-TOPO graph.

    The E2-TOPO models (SAGE, Dir-SAGE) use no reliability proxies; a snapshot carrying proxies is refused
    instead of silently keeping proxies of the clean graph."""
    from dataclasses import replace

    body = load_e2_manifest(root)
    if body is None or body["status"] != "COMPLETE":
        raise IntegrityError("E2-TOPO graphs are missing or failed; no fallback to the clean graph")
    by_step = {r["snapshot"]: r for r in body["snapshots"]}
    snaps = []
    replaced: dict[str, str] = {}
    for s in fold.snapshots:
        rec = by_step.get(s.step)
        if rec is None:
            raise IntegrityError(f"step {s.step}: no E2-TOPO graph")
        if s.proxies is not None:
            raise IntegrityError(f"step {s.step}: E2-TOPO is defined for proxy-free models only")
        if _edge_sha(s.edge_index) != rec["original_sha256"]:
            raise IntegrityError(f"step {s.step}: clean graph differs from the E2-TOPO original")
        path = e2_dir(root) / rec["file"]
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != rec["file_sha256"]:
            raise IntegrityError(f"step {s.step}: E2-TOPO graph file missing or changed")
        with np.load(path) as z:
            new = np.ascontiguousarray(z["edge_index"], dtype=np.int64)
        if not all(validate_rewired(s.edge_index, new, s.n_nodes).values()):
            raise IntegrityError(f"step {s.step}: invalid E2-TOPO graph")
        replaced[str(s.step)] = _edge_sha(new)
        snaps.append(replace(s, edge_index=new))
    return replace(fold, snapshots=tuple(snaps)), {
        "e2_manifest_sha256": body["manifest_sha256"],
        "pooled_achieved_ratio": body["pooled_edge_weighted_achieved_ratio"],
        "active_graph_sha256": replaced,
    }
