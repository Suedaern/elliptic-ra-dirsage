"""Graph artifact store: safe ``.npz`` files with embedded cache keys, integrity hashes and stale-cache
refusal.

* Format: NumPy ``.npz`` written with ``np.savez`` and read with ``np.load(..., allow_pickle=False)``; no
  pickle
  and no ``torch.load``. Each file embeds its cache key as a JSON string array ``__meta__``.
* Versioned root: ``artifacts/graphs/<root_hash>/`` where ``root_hash`` covers the dataset manifest hash, the
  feature-mapping hash, the partition-manifest hash and the builder version. Upstream changes therefore never
  reuse old artifacts.
* Cache key fields (all required): dataset/feature-mapping/partition hashes, fold, feature set, snapshot,
  scaler hash, proxy scaler hash, graph representation, perturbation type/level/seed, builder version, kind.
* ``save`` never overwrites: an existing file with the same key and an intact hash is reused (counted); any
  other
  existing file raises :class:`StaleCacheError`. ``load`` verifies the file SHA-256 against the index and the
  embedded key against the expected key (cross-fold / cross-feature-set substitution is refused).
* Artifacts live on the CPU (NumPy); the directory is git-ignored.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np

from elliptic_gnn.config.hashing import canonical_json, config_hash
from elliptic_gnn.errors import IntegrityError
from elliptic_gnn.infrastructure.atomic import atomic_write_bytes, atomic_write_json
from elliptic_gnn.infrastructure.paths import resolve_within

__all__ = ["BUILDER_VERSION", "KEY_FIELDS", "GraphArtifactStore", "StaleCacheError", "content_hash"]

BUILDER_VERSION = "graph-builder/1"
KEY_FIELDS = (
    "kind",
    "dataset_manifest_sha256",
    "feature_mapping_sha256",
    "partition_manifest_sha256",
    "fold",
    "feature_set",
    "snapshot",
    "scaler_hash",
    "proxy_scaler_hash",
    "graph_representation",
    "perturbation_type",
    "perturbation_level",
    "perturbation_seed",
    "builder_version",
)


class StaleCacheError(IntegrityError):
    """An artifact's embedded key or hash does not match what the caller expects."""


def content_hash(arrays: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for name in sorted(arrays):
        a = np.ascontiguousarray(arrays[name])
        h.update(f"{name}|{a.dtype.str}|{a.shape}|".encode())
        h.update(a.tobytes())
    return h.hexdigest()


class GraphArtifactStore:
    def __init__(self, repo_root: Path, upstream: dict[str, str]) -> None:
        required = {"dataset_manifest_sha256", "feature_mapping_sha256", "partition_manifest_sha256"}
        if set(upstream) != required:
            raise ValueError(f"upstream hashes must be exactly {sorted(required)}")
        self.upstream = dict(upstream)
        self.root_hash = config_hash({**upstream, "builder_version": BUILDER_VERSION})[:16]
        self.base = Path(repo_root) / "artifacts" / "graphs" / self.root_hash
        self.index_path = self.base / "index.json"
        self.index: dict[str, dict[str, Any]] = (
            json.loads(self.index_path.read_text(encoding="utf-8")) if self.index_path.is_file() else {}
        )
        self.reused = 0
        self.written = 0

    def key(self, **fields: Any) -> dict[str, Any]:
        defaults = {
            "fold": None,
            "feature_set": None,
            "snapshot": None,
            "scaler_hash": None,
            "proxy_scaler_hash": None,
            "graph_representation": "directed",
            "perturbation_type": "none",
            "perturbation_level": 0.0,
            "perturbation_seed": None,
        }
        k = {**defaults, **self.upstream, "builder_version": BUILDER_VERSION, **fields}
        missing = set(KEY_FIELDS) - set(k)
        extra = set(k) - set(KEY_FIELDS)
        if missing or extra:
            raise ValueError(f"cache key fields: missing {sorted(missing)}, unknown {sorted(extra)}")
        return k

    def _path(self, rel: str) -> Path:
        self.base.mkdir(parents=True, exist_ok=True)
        return resolve_within(self.base, rel)

    def save(self, rel: str, arrays: dict[str, np.ndarray], key: dict[str, Any]) -> dict[str, Any]:
        if "__meta__" in arrays:
            raise ValueError("'__meta__' is reserved")
        key_hash = config_hash(key)
        path = self._path(rel)
        chash = content_hash(arrays)
        if path.exists():
            entry = self.index.get(rel)
            if (
                entry
                and entry["key_hash"] == key_hash
                and entry["content_sha256"] == chash
                and self._file_ok(path, entry)
            ):
                self.reused += 1
                return entry
            raise StaleCacheError(f"refusing to reuse or overwrite {rel}: different key or content")
        buf = io.BytesIO()
        np.savez(
            buf,
            __meta__=np.array(canonical_json({"key": key, "key_hash": key_hash, "content_sha256": chash})),
            **arrays,  # type: ignore[arg-type]  # numpy stub types **kwds as bool (allow_pickle)
        )
        data = buf.getvalue()
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(path, data, overwrite=False)
        entry = {
            "key": key,
            "key_hash": key_hash,
            "content_sha256": chash,
            "file_sha256": hashlib.sha256(data).hexdigest(),
            "size_bytes": len(data),
        }
        self.index[rel] = entry
        self.written += 1
        return entry

    @staticmethod
    def _file_ok(path: Path, entry: dict[str, Any]) -> bool:
        return bool(hashlib.sha256(path.read_bytes()).hexdigest() == entry["file_sha256"])

    def load(self, rel: str, expected_key: dict[str, Any]) -> dict[str, np.ndarray]:
        path = self._path(rel)
        entry = self.index.get(rel)
        if entry is None or not path.is_file():
            raise StaleCacheError(f"artifact not in index or missing: {rel}")
        if not self._file_ok(path, entry):
            raise StaleCacheError(f"artifact file hash mismatch: {rel}")
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["__meta__"]))
            arrays = {k: z[k] for k in z.files if k != "__meta__"}
        if meta["key_hash"] != config_hash(expected_key) or meta["key_hash"] != entry["key_hash"]:
            raise StaleCacheError(
                f"artifact {rel} was built for a different key (fold/feature set/scaler/...)"
            )
        if content_hash(arrays) != meta["content_sha256"]:
            raise StaleCacheError(f"artifact content hash mismatch: {rel}")
        return arrays

    def flush_index(self) -> None:
        self.base.mkdir(parents=True, exist_ok=True)
        atomic_write_json(self.index_path, self.index, overwrite=True)

    def verify_all(self) -> list[str]:
        problems = []
        for rel, entry in sorted(self.index.items()):
            path = self.base / rel
            if not path.is_file():
                problems.append(f"missing: {rel}")
            elif not self._file_ok(path, entry):
                problems.append(f"hash mismatch: {rel}")
        return problems

    def disk_usage(self) -> int:
        return sum(e["size_bytes"] for e in self.index.values())
