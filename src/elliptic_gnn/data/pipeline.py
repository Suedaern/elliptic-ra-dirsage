"""Phase 2 orchestration used by the ``elliptic-gnn data`` commands.

Outputs (committed, aggregate/metadata only): ``data/manifests/{license_record,dataset_manifest,
validation_report,feature_mapping,partition_manifest}.json`` and
``artifacts/metrics/phase2/development_eda.json``.
Git-ignored: ``data/raw/elliptic/`` and the split ID lists in ``data/manifests/splits/``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from elliptic_gnn.config.loader import load_protocol, load_research_config
from elliptic_gnn.config.protocol import ProtocolDocument
from elliptic_gnn.data.access import development_view, integrity_only_access
from elliptic_gnn.data.acquisition import OFFICIAL_DOWNLOAD_URL, download_archive, extract_archive
from elliptic_gnn.data.eda import development_eda
from elliptic_gnn.data.feature_mapping import FeatureMappingManifest, build_feature_mapping
from elliptic_gnn.data.license_gate import verify_license_record
from elliptic_gnn.data.manifest import DatasetManifest, FileEntry, load_manifest, verify_manifest
from elliptic_gnn.data.partitions import PartitionManifest, build_partitions
from elliptic_gnn.data.reader import CLASSES_FILE, EDGES_FILE, FEATURES_FILE, RawDataset, read_dataset
from elliptic_gnn.data.validation import ValidationReport, validate_dataset
from elliptic_gnn.errors import ArtifactExistsError, IntegrityError
from elliptic_gnn.infrastructure.artifacts import sha256_file
from elliptic_gnn.infrastructure.atomic import atomic_write_json
from elliptic_gnn.infrastructure.environment import environment_fingerprint, git_state
from elliptic_gnn.infrastructure.paths import audit_log_path

__all__ = ["DataPaths", "Phase2Pipeline"]

PARSER_CONFIG = {
    "features": {
        "header": None,
        "sep": ",",
        "txid": "string->int64 (regex-checked)",
        "time_step": "string->int64",
        "features": "float64",
        "on_bad_lines": "error",
        "skip_blank_lines": False,
    },
    "classes": {"header": 0, "sep": ",", "dtype": "string", "keep_default_na": False},
    "edgelist": {"header": 0, "sep": ",", "ids": "string->int64 (regex-checked)"},
    "engine": "pandas C parser",
}


@dataclass(frozen=True)
class DataPaths:
    root: Path

    @property
    def raw(self) -> Path:
        return self.root / "data" / "raw" / "elliptic"

    @property
    def archive(self) -> Path:
        return self.raw / "archive" / "elliptic-data-set_v1.zip"

    @property
    def manifests(self) -> Path:
        return self.root / "data" / "manifests"

    @property
    def splits(self) -> Path:
        return self.manifests / "splits"

    @property
    def eda(self) -> Path:
        return self.root / "artifacts" / "metrics" / "phase2" / "development_eda.json"

    def rel(self, p: Path) -> str:
        return p.resolve().relative_to(self.root.resolve()).as_posix()


class Phase2Pipeline:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.paths = DataPaths(self.root)
        cfg = load_research_config(self.root / "configs" / "project.yaml")
        self.protocol: ProtocolDocument = load_protocol(self.root / cfg.protocol_file)
        self.audit_log = audit_log_path(self.root, cfg.test_access.audit_log)

    # ---------------------------------------------------------------- helpers
    def _write(self, path: Path, obj: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(path, obj, overwrite=True)

    def _read(self) -> RawDataset:
        return read_dataset(self.paths.raw)

    # ---------------------------------------------------------------- commands
    def status(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        try:
            lic = verify_license_record(self.root)
            out["license"] = {"status": lic.status, "license": lic.license_identifier}
        except Exception as exc:
            out["license"] = {"status": "BLOCKED", "error": str(exc)}
        out["raw_files"] = {
            n: (self.paths.raw / n).is_file() for n in (FEATURES_FILE, CLASSES_FILE, EDGES_FILE)
        }
        out["archive_present"] = self.paths.archive.is_file()
        mpath = self.paths.manifests / "dataset_manifest.json"
        out["dataset_manifest"] = (
            "absent"
            if not mpath.is_file()
            else ("intact" if not verify_manifest(mpath, self.root, check_files=False) else "TAMPERED")
        )
        return out

    def download(self) -> dict[str, Any]:
        verify_license_record(self.root)
        if self.paths.archive.exists():
            raise ArtifactExistsError(f"archive already present: {self.paths.rel(self.paths.archive)}")
        digest = download_archive(self.paths.archive)
        files = extract_archive(self.paths.archive, self.paths.raw)
        return {"archive_sha256": digest, "files": {f.member: f.sha256 for f in files}}

    def validate(self) -> ValidationReport:
        verify_license_record(self.root)
        with integrity_only_access(
            self.audit_log,
            "phase2 dataset integrity validation",
            [
                "file_hashing",
                "schema_validation",
                "referential_integrity",
                "duplicate_checks",
                "dataset_wide_totals",
            ],
        ):
            report = validate_dataset(self._read(), self.protocol.dataset.expected)
        self._write(self.paths.manifests / "validation_report.json", report.model_dump(mode="json"))
        return report

    def build_manifest(self, *, rebuild: bool = False) -> DatasetManifest:
        mpath = self.paths.manifests / "dataset_manifest.json"
        if mpath.exists() and not rebuild:
            raise ArtifactExistsError("dataset manifest exists; use --verify, or --rebuild to regenerate it")
        lic_path = self.paths.manifests / "license_record.json"
        rep_path = self.paths.manifests / "validation_report.json"
        report = ValidationReport.model_validate(json.loads(rep_path.read_text(encoding="utf-8")))
        ds = self._read()
        entries = []
        for name, df, key in (
            (FEATURES_FILE, ds.features, FEATURES_FILE),
            (CLASSES_FILE, ds.classes, CLASSES_FILE),
            (EDGES_FILE, ds.edges, EDGES_FILE),
        ):
            p = self.paths.raw / name
            fmt = ds.formats[key]
            entries.append(
                FileEntry(
                    name=name,
                    path=self.paths.rel(p),
                    size_bytes=p.stat().st_size,
                    sha256=sha256_file(p),
                    rows=len(df),
                    columns=int(df.shape[1]),
                    header=fmt.has_header,
                    delimiter=fmt.delimiter,
                    encoding=fmt.encoding,
                )
            )
        a = self.paths.archive
        g = git_state(self.root)
        m = DatasetManifest(
            dataset_identifier="ellipticco/elliptic-data-set",
            dataset_version="1",
            source_url="https://www.kaggle.com/datasets/ellipticco/elliptic-data-set",
            download_endpoint=OFFICIAL_DOWNLOAD_URL,
            acquisition_date=datetime.fromtimestamp(a.stat().st_mtime, tz=UTC).date().isoformat(),
            license_record=self.paths.rel(lic_path),
            license_record_sha256=hashlib.sha256(lic_path.read_bytes()).hexdigest(),
            archive=FileEntry(
                name=a.name, path=self.paths.rel(a), size_bytes=a.stat().st_size, sha256=sha256_file(a)
            ),
            files=entries,
            parser_config=PARSER_CONFIG,
            validation_status=report.status,
            validation_report=self.paths.rel(rep_path),
            validation_report_sha256=hashlib.sha256(rep_path.read_bytes()).hexdigest(),
            git_commit=g["commit"],
            git_dirty=g["dirty"],
            environment_fingerprint=environment_fingerprint(include_driver=False)["fingerprint"],
        ).sealed()
        self._write(mpath, m.model_dump(mode="json"))
        return m

    def verify_dataset_manifest(self) -> list[str]:
        return verify_manifest(self.paths.manifests / "dataset_manifest.json", self.root)

    def feature_mapping(self) -> FeatureMappingManifest:
        ds = self._read()
        with integrity_only_access(
            self.audit_log,
            "phase2 feature mapping (structural checks)",
            ["structural_validation", "referential_integrity"],
        ):
            dev = development_view(ds.features, ds.classes, ds.edges)
            fm = build_feature_mapping(ds.features, ds.edges, dev.features, self.protocol.tx_feature_mapping)
        self._write(self.paths.manifests / "feature_mapping.json", fm.model_dump(mode="json"))
        return fm

    def split_validate(self) -> PartitionManifest:
        m = load_manifest(self.paths.manifests / "dataset_manifest.json")
        ds = self._read()
        with integrity_only_access(
            self.audit_log, "phase2 temporal partition membership", ["partition_membership"]
        ):
            pm = build_partitions(
                ds.features,
                ds.classes,
                self.protocol.temporal_protocol(),
                m.manifest_sha256,
                self.paths.splits,
            )
        self._write(self.paths.manifests / "partition_manifest.json", pm.model_dump(mode="json"))
        if not all(pm.checks.values()):
            raise IntegrityError(f"partition checks failed: {[k for k, v in pm.checks.items() if not v]}")
        return pm

    def eda(self) -> dict[str, Any]:
        ds = self._read()
        view = development_view(ds.features, ds.classes, ds.edges)
        out = development_eda(view, self.protocol.tx_feature_mapping)
        self._write(self.paths.eda, out)
        return out
