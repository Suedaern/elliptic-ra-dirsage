"""Phase 2 data modules on small synthetic CSV fixtures (the real dataset is never needed)."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import shutil
import urllib.error
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from pydantic import ValidationError

from elliptic_gnn.config.license import LicenseRecord
from elliptic_gnn.config.loader import load_protocol
from elliptic_gnn.config.protocol import TxFeatureMapping
from elliptic_gnn.config.schema import ExpectedCounts, TemporalProtocol
from elliptic_gnn.data import acquisition
from elliptic_gnn.data.access import development_view, integrity_only_access
from elliptic_gnn.data.acquisition import AcquisitionError, download_archive, extract_archive
from elliptic_gnn.data.eda import development_eda
from elliptic_gnn.data.feature_mapping import build_feature_mapping, feature_columns
from elliptic_gnn.data.license_gate import LicenseGateError, verify_license_record
from elliptic_gnn.data.manifest import DatasetManifest, FileEntry, verify_manifest
from elliptic_gnn.data.partitions import build_partitions
from elliptic_gnn.data.reader import RawDataError, read_dataset, sniff_format
from elliptic_gnn.data.validation import validate_dataset
from elliptic_gnn.errors import ArtifactExistsError, IntegrityError, TestAccessDenied

N_STEPS, PER_STEP = 49, 4
EXPECTED = ExpectedCounts(
    nodes=196,
    edges=147,
    feature_columns=166,
    time_steps=49,
    licit=49,
    illicit=49,
    unknown=98,
    cross_time_edges=0,
)


def feature_rows(seed: int = 0) -> list[list[Any]]:
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(1, N_STEPS + 1):
        for j in range(PER_STEP):
            vals = rng.normal(size=165)
            k5 = int(rng.integers(1, 5))
            k7 = int(rng.integers(1, k5 + 1))
            k6 = int(rng.integers(1, 6))
            k15 = int(rng.integers(1, k6 + 1))
            for col, k, scale in ((5, k5, 0.5), (7, k7, 0.7), (6, k6, 0.3), (15, k15, 0.4)):
                vals[col - 2] = (k - 2) * scale
            for col in (13, 14, 21, 22):
                vals[col - 2] = rng.uniform(-1, 1)
            rows.append([1000 * t + j, t, *vals.tolist()])
    return rows


def write_dataset(
    d: Path,
    rows: list[list[Any]] | None = None,
    classes: list[tuple[Any, str]] | None = None,
    edges: list[tuple[Any, Any]] | None = None,
) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    rows = rows if rows is not None else feature_rows()
    (d / "elliptic_txs_features.csv").write_text("".join(",".join(map(str, r)) + "\n" for r in rows))
    if classes is None:
        cycle = ["1", "2", "unknown", "unknown"]
        classes = [(r[0], cycle[i % 4]) for i, r in enumerate(rows)]
    (d / "elliptic_txs_classes.csv").write_text("txId,class\n" + "".join(f"{a},{b}\n" for a, b in classes))
    if edges is None:
        edges = [(1000 * t + j, 1000 * t + j + 1) for t in range(1, N_STEPS + 1) for j in range(PER_STEP - 1)]
    (d / "elliptic_txs_edgelist.csv").write_text("txId1,txId2\n" + "".join(f"{a},{b}\n" for a, b in edges))
    return d


def failed(
    rows: list[list[Any]] | None = None, classes: Any = None, edges: Any = None, tmp: Path | None = None
) -> set[str]:
    assert tmp is not None
    ds = read_dataset(write_dataset(tmp / "raw", rows, classes, edges))
    return {c.name for c in validate_dataset(ds, EXPECTED).failed()}


# ---------------------------------------------------------------- reader and validation
def test_synthetic_dataset_passes(tmp_path: Path) -> None:
    ds = read_dataset(write_dataset(tmp_path / "raw"))
    rep = validate_dataset(ds, EXPECTED)
    assert rep.status == "PASSED", rep.failed()
    assert rep.dataset_wide_totals["transactions"] == 196
    assert ds.features["c0"].dtype == np.int64


def test_large_ids_keep_precision(tmp_path: Path) -> None:
    rows = feature_rows()
    rows[0][0] = 987654321987654321  # beyond float64 integer precision
    classes = [(r[0], "unknown") for r in rows]
    edges = [(rows[0][0], rows[1][0])]
    ds = read_dataset(write_dataset(tmp_path / "raw", rows, classes, edges))
    assert int(ds.features["c0"].iloc[0]) == 987654321987654321
    assert int(ds.classes["txId"].iloc[0]) == 987654321987654321


def test_missing_file(tmp_path: Path) -> None:
    d = write_dataset(tmp_path / "raw")
    (d / "elliptic_txs_edgelist.csv").unlink()
    with pytest.raises(RawDataError, match="missing dataset file"):
        read_dataset(d)


def test_malformed_csv(tmp_path: Path) -> None:
    d = write_dataset(tmp_path / "raw")
    p = d / "elliptic_txs_features.csv"
    lines = p.read_text().splitlines()
    lines[5] += ",99,98"  # extra fields
    p.write_text("\n".join(lines) + "\n")
    with pytest.raises(RawDataError, match="malformed"):
        read_dataset(d)


def test_header_where_none_expected_and_empty_file(tmp_path: Path) -> None:
    d = write_dataset(tmp_path / "raw")
    p = d / "elliptic_txs_features.csv"
    p.write_text("txId,time\n" + p.read_text())
    with pytest.raises(RawDataError, match="header"):
        read_dataset(d)
    p.write_text("")
    with pytest.raises(RawDataError, match="empty"):
        sniff_format(p)


def test_wrong_column_count(tmp_path: Path) -> None:
    rows = [r[:-1] for r in feature_rows()]
    assert "features.column_count" in failed(rows, tmp=tmp_path)


def test_duplicate_transaction_id(tmp_path: Path) -> None:
    rows = feature_rows()
    rows[1][0] = rows[0][0]
    assert "features.txid_unique" in failed(rows, tmp=tmp_path)


def test_conflicting_and_duplicate_labels(tmp_path: Path) -> None:
    rows = feature_rows()
    classes = [(r[0], "unknown") for r in rows] + [(rows[0][0], "1")]
    out = failed(rows, classes, tmp=tmp_path)
    assert "classes.conflicting_labels" in out


def test_unknown_class_code_and_missing_label(tmp_path: Path) -> None:
    rows = feature_rows()
    classes = [(r[0], "3" if i == 0 else "unknown") for i, r in enumerate(rows[:-1])]
    out = failed(rows, classes, tmp=tmp_path)
    assert {"classes.class_values", "join.features_without_label_record"} <= out


def test_edge_problems(tmp_path: Path) -> None:
    base = [(1000 * t + j, 1000 * t + j + 1) for t in range(1, N_STEPS + 1) for j in range(PER_STEP - 1)]
    assert "edges.unknown_source" in failed(edges=[*base[:-1], (5, 1001)], tmp=tmp_path / "a")
    assert "edges.duplicate_directed" in failed(edges=[*base[:-1], base[0]], tmp=tmp_path / "b")
    assert "edges.self_loops" in failed(edges=[*base[:-1], (1001, 1001)], tmp=tmp_path / "c")
    assert "edges.cross_time_step" in failed(edges=[*base[:-1], (1001, 2001)], tmp=tmp_path / "d")


def test_invalid_time_step_and_nonfinite(tmp_path: Path) -> None:
    rows = feature_rows()
    rows[0][1] = 50
    rows[2][4] = float("nan")
    rows[3][5] = float("inf")
    out = failed(rows, tmp=tmp_path)
    assert {"features.time_step_range", "features.nan_values", "features.inf_values"} <= out


def test_non_integer_identifier_reported(tmp_path: Path) -> None:
    rows = feature_rows()
    rows[1][0] = "12.5"
    assert {"parse_issues", "features.txid_valid"} <= failed(rows, tmp=tmp_path)


# ---------------------------------------------------------------- access control
def test_development_view_and_locked_period(tmp_path: Path) -> None:
    ds = read_dataset(write_dataset(tmp_path / "raw"))
    dev = development_view(ds.features, ds.classes, ds.edges)
    assert int(dev.features["c1"].max()) == 34 and len(dev.features) == 34 * PER_STEP
    assert set(dev.edges["src"]) <= set(dev.features["c0"])
    with pytest.raises(TestAccessDenied, match="UNAUTHORIZED_EVALUATION"):
        development_view(ds.features, ds.classes, ds.edges, max_step=35)


def test_integrity_only_access_audit_and_scope(tmp_path: Path) -> None:
    log = tmp_path / "audit.jsonl"
    with integrity_only_access(log, "test", ["file_hashing"]):
        pass
    with pytest.raises(RuntimeError), integrity_only_access(log, "test", ["schema_validation"]):
        raise RuntimeError("boom")
    entries = [json.loads(x) for x in log.read_text().splitlines()]
    assert [e["outcome"] for e in entries] == ["started", "completed", "started", "aborted"]
    assert all(
        e["grants_training_or_evaluation"] is False and e["test_lock_state"] == "LOCKED" for e in entries
    )
    with (
        pytest.raises(TestAccessDenied, match="INTEGRITY_SCOPE_EXCEEDED"),
        integrity_only_access(log, "x", ["test_feature_export"]),
    ):
        pass


def test_eda_refuses_test_rows(tmp_path: Path, repo_root: Path) -> None:
    tx = load_protocol(repo_root / "configs/protocols/research_protocol_draft.yaml").tx_feature_mapping
    ds = read_dataset(write_dataset(tmp_path / "raw"))
    view = development_view(ds.features, ds.classes, ds.edges)
    out = development_eda(view, tx)
    assert out["steps"] == [1, 34] and out["totals"]["transactions"] == 136
    assert out["feature_sets"]["TX"]["dimensionality"] == 21
    leaky = type(view)(ds.features, ds.classes, ds.edges, 34)  # forged view containing test rows
    with pytest.raises(TestAccessDenied, match="locked-period rows"):
        development_eda(leaky, tx)
    with pytest.raises(TestAccessDenied):
        development_eda(type(view)(ds.features, ds.classes, ds.edges, 40), tx)
    with pytest.raises(TestAccessDenied):
        development_eda(ds, tx)  # type: ignore[arg-type]


# ---------------------------------------------------------------- feature mapping
@pytest.fixture
def tx(repo_root: Path) -> TxFeatureMapping:
    return load_protocol(repo_root / "configs/protocols/research_protocol_draft.yaml").tx_feature_mapping


def test_feature_mapping_verified_on_synthetic(tmp_path: Path, tx: TxFeatureMapping) -> None:
    ds = read_dataset(write_dataset(tmp_path / "raw"))
    dev = development_view(ds.features, ds.classes, ds.edges)
    fm = build_feature_mapping(ds.features, ds.edges, dev.features, tx)
    assert fm.tx_mapping_status == "VERIFIED", fm.signature_checks
    sets = {s.name: s for s in fm.feature_sets}
    assert sets["TX"].included_csv_columns == list(range(2, 23))
    assert sets["TX"].zero_based_after_dropping_txid_and_time == list(range(0, 21))
    assert (sets["LOCAL"].feature_count, sets["FULL"].feature_count) == (93, 165)
    assert all(0 not in s.included_csv_columns and 1 not in s.included_csv_columns for s in fm.feature_sets)


def test_feature_mapping_partial_and_failed(tmp_path: Path, tx: TxFeatureMapping) -> None:
    rows = feature_rows()
    for r in rows:
        r[7] = float(np.random.default_rng(int(r[0])).normal())  # break the count lattice of Feature 5
    ds = read_dataset(write_dataset(tmp_path / "a", rows))
    dev = development_view(ds.features, ds.classes, ds.edges)
    assert build_feature_mapping(ds.features, ds.edges, dev.features, tx).tx_mapping_status == "PARTIAL"
    ds2 = read_dataset(
        write_dataset(tmp_path / "b", edges=[(1001, 2001)])
    )  # time step not constant along edge
    dev2 = development_view(ds2.features, ds2.classes, ds2.edges)
    fm2 = build_feature_mapping(ds2.features, ds2.edges, dev2.features, tx)
    assert fm2.tx_mapping_status == "FAILED" and not fm2.structural_checks["col1_constant_along_every_edge"]


def test_txid_or_time_never_model_features(tx: TxFeatureMapping) -> None:
    hacked = tx.model_copy(
        update={"zero_based_csv_columns": tx.zero_based_csv_columns.model_copy(update={"start": 0})}
    )
    with pytest.raises(ValueError, match="never be model features"):
        feature_columns("TX", hacked)
    hacked1 = tx.model_copy(
        update={"zero_based_csv_columns": tx.zero_based_csv_columns.model_copy(update={"start": 1})}
    )
    with pytest.raises(ValueError, match="never be model features"):
        feature_columns("TX", hacked1)
    with pytest.raises(ValueError, match="needs the protocol"):
        feature_columns("TX")


# ---------------------------------------------------------------- partitions
def test_partitions(tmp_path: Path, repo_root: Path) -> None:
    proto = load_protocol(repo_root / "configs/protocols/research_protocol_draft.yaml")
    ds = read_dataset(write_dataset(tmp_path / "raw"))
    pm = build_partitions(ds.features, ds.classes, proto.temporal_protocol(), "0" * 64, tmp_path / "splits")
    assert all(pm.checks.values())
    test = next(p for p in pm.partitions if p.role == "test")
    assert test.n_labelled is None and test.n_transactions == 15 * PER_STEP
    assert pm.manifest_sha256 == pm.compute_hash()
    text = (tmp_path / "splits" / "F3_val.txt").read_text()
    assert (
        hashlib.sha256(text.encode()).hexdigest()
        == next(p for p in pm.partitions if p.fold == "F3" and p.role == "val").id_list_sha256
    )
    pm2 = build_partitions(
        ds.features, ds.classes, proto.temporal_protocol(), "0" * 64, tmp_path / "x", write_lists=False
    )
    assert not (tmp_path / "x").exists() and pm2.manifest_sha256 == pm.manifest_sha256


def test_overlapping_partitions_rejected() -> None:
    with pytest.raises(ValidationError, match="overlap"):
        TemporalProtocol.model_validate(
            {
                "test": [35, 49],
                "folds": [{"id": "F1", "train": [1, 30], "val": [31, 36], "use": ["hpo"]}],
                "final_fold": "F1",
            }
        )


# ---------------------------------------------------------------- manifest tampering
def test_dataset_manifest_tamper_detection(tmp_path: Path) -> None:
    root = tmp_path
    raw = write_dataset(root / "data" / "raw" / "elliptic")
    (root / "data" / "manifests").mkdir(parents=True)
    lic = root / "data" / "manifests" / "license_record.json"
    lic.write_text("{}")
    rep = root / "data" / "manifests" / "validation_report.json"
    rep.write_text("{}")

    def entry(p: Path) -> FileEntry:
        return FileEntry(
            name=p.name,
            path=p.relative_to(root).as_posix(),
            size_bytes=p.stat().st_size,
            sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
        )

    files = sorted(raw.glob("*.csv"))
    m = DatasetManifest(
        dataset_identifier="ellipticco/elliptic-data-set",
        dataset_version="1",
        source_url="u",
        download_endpoint="u",
        acquisition_date="2026-11-26",
        license_record=lic.relative_to(root).as_posix(),
        license_record_sha256=hashlib.sha256(lic.read_bytes()).hexdigest(),
        archive=entry(files[0]),
        files=[entry(f) for f in files],
        parser_config={},
        validation_status="PASSED",
        validation_report=rep.relative_to(root).as_posix(),
        validation_report_sha256=hashlib.sha256(rep.read_bytes()).hexdigest(),
        git_commit=None,
        git_dirty=None,
        environment_fingerprint="x",
    ).sealed()
    mpath = root / "data" / "manifests" / "dataset_manifest.json"
    mpath.write_text(m.model_dump_json())
    assert verify_manifest(mpath, root) == []
    with (raw / "elliptic_txs_classes.csv").open("a") as fh:
        fh.write("1,1\n")
    assert any("hash mismatch" in p for p in verify_manifest(mpath, root))
    data = json.loads(mpath.read_text())
    data["validation_status"] = "FAILED"
    mpath.write_text(json.dumps(data))
    assert "manifest self-hash mismatch (manifest edited)" in verify_manifest(mpath, root, check_files=False)
    rep.write_text('{"edited": true}')
    lic.unlink()
    probs = verify_manifest(mpath, root, check_files=False)
    assert any("missing" in p for p in probs) and any("validation_report" in p for p in probs)
    mpath.write_text("not json")
    with pytest.raises(IntegrityError, match="malformed"):
        verify_manifest(mpath, root)
    with pytest.raises(IntegrityError, match="not found"):
        verify_manifest(root / "nope.json", root)


# ---------------------------------------------------------------- licence gate
@pytest.fixture
def lic_root(tmp_path: Path, repo_root: Path) -> Path:
    for rel in (
        "data/manifests/license_record.json",
        "docs/evidence/kaggle_api_dataset_view_2026-11-26.json",
    ):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo_root / rel, tmp_path / rel)
    return tmp_path


def edit_record(root: Path, **changes: Any) -> None:
    p = root / "data/manifests/license_record.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    for k, v in changes.items():
        if k.startswith("api__"):
            d["api_evidence"][k[5:]] = v
        else:
            d[k] = v
    p.write_text(json.dumps(d), encoding="utf-8")


def test_license_gate_passes_on_real_evidence(lic_root: Path) -> None:
    v = verify_license_record(lic_root)
    assert (v.status, v.license_identifier, v.dataset_version) == (
        "CONFIRMED_OFFICIAL_API",
        "CC BY-NC-ND 4.0",
        1,
    )


def test_license_gate_rejects_tampered_evidence(lic_root: Path) -> None:
    ev = lic_root / "docs/evidence/kaggle_api_dataset_view_2026-11-26.json"
    ev.write_bytes(ev.read_bytes().replace(b"NoDerivatives", b"Derivatives"))
    with pytest.raises(LicenseGateError, match="hash mismatch"):
        verify_license_record(lic_root)


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        (
            {
                "verification_status": "API_METADATA_ONLY",
                "reviewer_approval": {"status": "PENDING", "reviewer_role": "o", "decided_on": None},
            },
            "gate closed",
        ),
        (
            {
                "api__dataset_identifier": "someone/elliptic-copy",
                "official_source_url": "https://www.kaggle.com/datasets/someone/elliptic-copy",
                "api__api_source": "https://www.kaggle.com/api/v1/datasets/view/someone/elliptic-copy",
            },
            "not 'ellipticco",
        ),
        (
            {"license_identifier": "CC BY 4.0", "api__license_name_raw": "CC BY 4.0"},
            "differs from the expected",
        ),
        ({"api__dataset_version": 2}, "version"),
        (
            {
                "api__license_name_raw": "Attribution-NonCommercial-NoDerivatives 4.0 International "
                "(CC BY-NC-ND 4.0) "
            },
            "license_name_raw differs",
        ),
    ],
)
def test_license_gate_inconsistencies(lic_root: Path, changes: dict[str, Any], match: str) -> None:
    edit_record(lic_root, **changes)
    with pytest.raises(LicenseGateError, match=match):
        verify_license_record(lic_root)


def test_license_gate_missing_and_invalid(tmp_path: Path, lic_root: Path) -> None:
    with pytest.raises(LicenseGateError, match="not found"):
        verify_license_record(tmp_path / "empty")
    (lic_root / "docs/evidence/kaggle_api_dataset_view_2026-11-26.json").unlink()
    with pytest.raises(LicenseGateError, match="missing"):
        verify_license_record(lic_root)
    (lic_root / "data/manifests/license_record.json").write_text("{bad")
    with pytest.raises(LicenseGateError, match="invalid"):
        verify_license_record(lic_root)


def test_license_gate_raw_content_checks(lic_root: Path) -> None:
    ev = lic_root / "docs/evidence/kaggle_api_dataset_view_2026-11-26.json"

    def replace_evidence(obj: Any) -> None:
        raw = json.dumps(obj).encode()
        ev.write_bytes(raw)
        edit_record(lic_root, api__raw_metadata_sha256=hashlib.sha256(raw).hexdigest())

    meta = json.loads(ev.read_text(encoding="utf-8"))
    replace_evidence({**meta, "ownerRef": "mirror"})
    with pytest.raises(LicenseGateError, match="expected dataset and owner"):
        verify_license_record(lic_root)
    replace_evidence({**meta, "licenseName": "CC BY 4.0"})
    with pytest.raises(LicenseGateError, match="do not state"):
        verify_license_record(lic_root)
    replace_evidence(["not", "a", "dict"])
    with pytest.raises(LicenseGateError, match="unexpected structure"):
        verify_license_record(lic_root)
    raw = b"{not json"
    ev.write_bytes(raw)
    edit_record(lic_root, api__raw_metadata_sha256=hashlib.sha256(raw).hexdigest())
    with pytest.raises(LicenseGateError, match="not valid JSON"):
        verify_license_record(lic_root)


def test_license_schema_invalid_evidence(repo_root: Path) -> None:
    rec = json.loads((repo_root / "data/manifests/license_record.json").read_text(encoding="utf-8"))
    LicenseRecord.model_validate(rec)
    cases = [
        ({"verification_status": "CONFIRMED_OFFICIAL_PAGE"}, "official_page_screenshot"),
        ({"api_evidence": None}, "requires kaggle_api_metadata"),
        ({"evidence_files": []}, "must be listed"),
        ({"license_identifier": "CC BY 4.0"}, "does not appear"),
        ({"official_source_url": "https://www.kaggle.com/datasets/x/y"}, "differ"),
        ({"license_evidence_type": ["publication_statement"]}, "requires kaggle_api_metadata"),
    ]
    for change, match in cases:
        with pytest.raises(ValidationError, match=match):
            LicenseRecord.model_validate({**rec, **change})
    cc_link_only = {
        **rec,
        "api_evidence": {
            **rec["api_evidence"],
            "api_source": "https://creativecommons.org/licenses/by-nc-nd/4.0/",
        },
    }
    with pytest.raises(ValidationError, match="official Kaggle API"):
        LicenseRecord.model_validate(cc_link_only)
    third_party = {
        **rec,
        "api_evidence": {
            **rec["api_evidence"],
            "api_source": "https://www.kaggle.com/api/v1/datasets/view/other/thing",
        },
    }
    with pytest.raises(ValidationError, match="exact dataset identifier"):
        LicenseRecord.model_validate(third_party)
    pending_page = {**rec, "verification_status": "API_METADATA_ONLY"}
    with pytest.raises(ValidationError, match="approval requires"):
        LicenseRecord.model_validate(pending_page)


# ---------------------------------------------------------------- acquisition
def make_zip(path: Path, members: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in members.items():
            z.writestr(name, data)
    return path


GOOD = {m: f"data-{i}".encode() for i, m in enumerate(acquisition.EXPECTED_MEMBERS)}


def test_extract_archive_safely(tmp_path: Path) -> None:
    out = extract_archive(make_zip(tmp_path / "a.zip", GOOD), tmp_path / "raw")
    assert sorted(f.path.name for f in out) == sorted(Path(m).name for m in GOOD)
    assert all(f.sha256 == hashlib.sha256(f.path.read_bytes()).hexdigest() for f in out)
    with pytest.raises(ArtifactExistsError):
        extract_archive(tmp_path / "a.zip", tmp_path / "raw")


@pytest.mark.parametrize(
    ("members", "match"),
    [
        ({**GOOD, "elliptic_bitcoin_dataset/extra.csv": b"x"}, "unexpected archive members"),
        ({"../evil.csv": b"x"}, "unexpected archive members"),
    ],
)
def test_extract_rejects_unexpected(tmp_path: Path, members: dict[str, bytes], match: str) -> None:
    with pytest.raises(AcquisitionError, match=match):
        extract_archive(make_zip(tmp_path / "a.zip", members), tmp_path / "raw")


def test_extract_rejects_traversal_and_bad_zip(tmp_path: Path) -> None:
    from elliptic_gnn.errors import PathSecurityError

    with pytest.raises(PathSecurityError):
        extract_archive(
            make_zip(tmp_path / "t.zip", {"../x.csv": b"1"}), tmp_path / "raw", expected=("../x.csv",)
        )
    (tmp_path / "bad.zip").write_bytes(b"not a zip")
    with pytest.raises(AcquisitionError, match="not a valid zip"):
        extract_archive(tmp_path / "bad.zip", tmp_path / "raw")


def test_extract_rejects_corrupt_member(tmp_path: Path) -> None:
    p = make_zip(tmp_path / "c.zip", dict.fromkeys(acquisition.EXPECTED_MEMBERS, b"A" * 5000))
    with zipfile.ZipFile(p) as z:
        info = z.infolist()[0]
        offset = info.header_offset + 30 + len(info.filename) + len(info.extra) + 5
    raw = bytearray(p.read_bytes())
    raw[offset] ^= 0xFF
    p.write_bytes(bytes(raw))
    with pytest.raises(AcquisitionError, match=r"corrupt|CRC"):
        extract_archive(p, tmp_path / "raw")


def test_download_with_fake_opener(tmp_path: Path) -> None:
    payload = b"zipbytes" * 1000
    digest = download_archive(tmp_path / "a" / "x.zip", opener=lambda url: io.BytesIO(payload))
    assert digest == hashlib.sha256(payload).hexdigest()
    assert (tmp_path / "a" / "x.zip").read_bytes() == payload
    with pytest.raises(ArtifactExistsError):
        download_archive(tmp_path / "a" / "x.zip", opener=lambda url: io.BytesIO(payload))
    with pytest.raises(AcquisitionError, match="only the official"):
        download_archive(tmp_path / "b.zip", url="https://mirror.example/elliptic.zip")


@pytest.mark.parametrize(("code", "match"), [(403, "requires authentication"), (500, "HTTP 500")])
def test_download_http_errors(tmp_path: Path, code: int, match: str) -> None:
    def opener(url: str) -> io.BytesIO:
        raise urllib.error.HTTPError(url, code, "x", {}, None)  # type: ignore[arg-type]

    with pytest.raises(AcquisitionError, match=match):
        download_archive(tmp_path / "x.zip", opener=opener)
    assert not (tmp_path / "x.zip").exists() and not (tmp_path / "x.zip.part").exists()


def test_download_interrupted_cleans_partial(tmp_path: Path) -> None:
    class Broken(io.BytesIO):
        def read(self, n: int = -1) -> bytes:
            raise ConnectionError("reset")

    (tmp_path / "x.zip.part").write_bytes(b"stale")
    with pytest.raises(ConnectionError):
        download_archive(tmp_path / "x.zip", opener=lambda url: Broken())
    assert not (tmp_path / "x.zip.part").exists()


def test_redirect_guard_refuses_foreign_host() -> None:
    guard = acquisition._RedirectGuard()
    with pytest.raises(AcquisitionError, match="non-Kaggle host"):
        guard.redirect_request(None, None, 302, "Found", {}, "https://evil.example/archive.zip")


def test_copy_manual_archive(tmp_path: Path) -> None:
    src = tmp_path / "manual.zip"
    src.write_bytes(b"z")
    acquisition.copy_manual_archive(src, tmp_path / "dst" / "a.zip")
    with pytest.raises(ArtifactExistsError):
        acquisition.copy_manual_archive(src, tmp_path / "dst" / "a.zip")


# ---------------------------------------------------------------- pipeline end-to-end (synthetic repo)
@pytest.fixture
def synth_repo(tmp_path: Path, repo_root: Path, lic_root: Path) -> Path:
    root = lic_root
    shutil.copytree(repo_root / "configs", root / "configs")
    shutil.copy2(repo_root / "pyproject.toml", root / "pyproject.toml")
    # FAZ 6C: edit the protocol file the project configuration points to (the frozen v1 file since FAZ 6C)
    project = yaml.safe_load((root / "configs/project.yaml").read_text(encoding="utf-8"))
    proto_path = root / project["protocol_file"]
    proto = yaml.safe_load(proto_path.read_text(encoding="utf-8"))
    proto["dataset"]["expected"] = EXPECTED.model_dump()
    proto_path.write_text(yaml.safe_dump(proto, sort_keys=False), encoding="utf-8")
    write_dataset(root / "data/raw/elliptic")
    archive = root / "data/raw/elliptic/archive/elliptic-data-set_v1.zip"
    archive.parent.mkdir(parents=True)
    make_zip(archive, GOOD)
    return root


def test_pipeline_end_to_end(synth_repo: Path) -> None:
    from elliptic_gnn.data.pipeline import Phase2Pipeline

    pipe = Phase2Pipeline(synth_repo)
    st = pipe.status()
    assert st["license"]["status"] == "CONFIRMED_OFFICIAL_API" and st["dataset_manifest"] == "absent"
    assert pipe.validate().status == "PASSED"
    m = pipe.build_manifest()
    assert m.manifest_sha256 == m.compute_hash()
    with pytest.raises(ArtifactExistsError):
        pipe.build_manifest()
    assert pipe.verify_dataset_manifest() == []
    assert pipe.status()["dataset_manifest"] == "intact"
    assert pipe.feature_mapping().tx_mapping_status == "VERIFIED"
    pm = pipe.split_validate()
    assert pm.dataset_manifest_sha256 == m.manifest_sha256
    eda = pipe.eda()
    assert eda["steps"] == [1, 34]
    with pytest.raises(ArtifactExistsError, match="archive already present"):
        pipe.download()
    audit = (synth_repo / "artifacts/manifests/test_access_audit.jsonl").read_text().splitlines()
    assert {json.loads(x)["event"] for x in audit} == {"integrity_only_access"}
    pipe.build_manifest(rebuild=True)
    (synth_repo / "data/manifests/license_record.json").write_text("{}")
    assert pipe.status()["license"]["status"] == "BLOCKED"


def test_pipeline_split_validate_failure(synth_repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from elliptic_gnn.data import pipeline as pl

    pipe = pl.Phase2Pipeline(synth_repo)
    pipe.validate()
    pipe.build_manifest()
    real = pl.build_partitions

    def broken(*a: Any, **k: Any) -> Any:
        pm = real(*a, **k)
        return pm.model_copy(update={"checks": {**pm.checks, "F1.train_val_disjoint": False}})

    monkeypatch.setattr(pl, "build_partitions", broken)
    with pytest.raises(IntegrityError, match="partition checks failed"):
        pipe.split_validate()


def test_pipeline_download_uses_gate(synth_repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from elliptic_gnn.data import pipeline as pl

    archive = synth_repo / "data/raw/elliptic/archive/elliptic-data-set_v1.zip"
    payload = archive.read_bytes()
    archive.unlink()
    for f in (synth_repo / "data/raw/elliptic").glob("*.csv"):
        f.unlink()
    monkeypatch.setattr(
        pl,
        "download_archive",
        lambda target: (target.write_bytes(payload), hashlib.sha256(payload).hexdigest())[1],
    )
    out = pl.Phase2Pipeline(synth_repo).download()
    assert out["archive_sha256"] == hashlib.sha256(payload).hexdigest() and len(out["files"]) == 3
    edit_record(
        synth_repo,
        verification_status="UNVERIFIED",
        reviewer_approval={"status": "PENDING", "reviewer_role": "o", "decided_on": None},
    )
    with pytest.raises(LicenseGateError):
        pl.Phase2Pipeline(synth_repo).download()


def test_cli_data_commands(synth_repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from elliptic_gnn.cli.main import EXIT_FAILED, EXIT_NOT_IMPLEMENTED, EXIT_OK, main

    r = ["--root", str(synth_repo)]
    assert main([*r, "data", "status"]) == EXIT_OK
    assert main([*r, "data", "validate", "--json"]) == EXIT_OK
    assert main([*r, "data", "manifest"]) == EXIT_OK
    assert main([*r, "data", "manifest", "--verify"]) == EXIT_OK
    assert main([*r, "data", "feature-mapping"]) == EXIT_OK
    assert main([*r, "data", "split-validate"]) == EXIT_OK
    assert main([*r, "data", "eda"]) == EXIT_OK
    assert (
        main([*r, "data", "download"]) == EXIT_FAILED
    )  # archive already present: refused, nothing overwritten
    with (synth_repo / "data/raw/elliptic/elliptic_txs_edgelist.csv").open("a") as fh:
        fh.write("1001,1001\n")
    assert main([*r, "data", "manifest", "--verify"]) == EXIT_FAILED
    assert main([*r, "data", "validate"]) == EXIT_FAILED
    for cmd in ("train", "optimize", "evaluate"):
        assert main([cmd]) == EXIT_NOT_IMPLEMENTED
    capsys.readouterr()


def test_cli_feature_mapping_failure_exit(synth_repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from elliptic_gnn.cli.main import EXIT_FAILED, main

    p = synth_repo / "data/raw/elliptic/elliptic_txs_edgelist.csv"
    p.write_text(p.read_text() + "1001,2001\n")
    assert main(["--root", str(synth_repo), "data", "feature-mapping"]) == EXIT_FAILED
    capsys.readouterr()


def test_class_mapping_is_official() -> None:
    from elliptic_gnn.data.validation import CLASS_MAPPING

    assert CLASS_MAPPING == {"1": "illicit", "2": "licit", "unknown": "unknown"}


def test_unknown_labels_not_negative(tmp_path: Path) -> None:
    ds = read_dataset(write_dataset(tmp_path / "raw"))
    view = development_view(ds.features, ds.classes, ds.edges)
    assert set(view.classes["class"]) == {"1", "2", "unknown"}
    assert copy.deepcopy(ds.classes["class"].value_counts()["unknown"]) == 98
    assert pd.api.types.is_string_dtype(ds.classes["class"])


# ---------------------------------------------------------------- reader edge cases
def test_reader_format_errors(tmp_path: Path) -> None:
    from elliptic_gnn.data.reader import read_classes, read_edges, read_features

    p = tmp_path / "f.csv"
    p.write_bytes(b"\xff\xfe\x00bad")
    with pytest.raises(RawDataError, match="UTF-8"):
        sniff_format(p)
    p.write_text("justonefield\n")
    with pytest.raises(RawDataError, match="no delimiter"):
        sniff_format(p)
    p.write_text("1,2\n3,4\n")
    with pytest.raises(RawDataError, match="at least 3 columns"):
        read_features(p)
    p.write_text("1,1,0.5\n2,1,abc\n")
    df, _, issues = read_features(p)
    assert any("non-numeric" in i for i in issues) and df["c2"].isna().sum() == 1
    p.write_text("1,1,0.5\n,1,0.7\n")
    _, _, issues = read_features(p)
    assert any("missing identifiers" in i for i in issues)
    c = tmp_path / "c.csv"
    c.write_text("txId,class,extra\n1,1,x\n")
    with pytest.raises(RawDataError, match="expected 2 columns"):
        read_classes(c)
    c.write_text("txId,class\n1,1\n2,2,3\n")
    with pytest.raises(RawDataError, match="malformed"):
        read_classes(c)
    e = tmp_path / "e.csv"
    e.write_text("txId1,txId2,w\n1,2,3\n")
    with pytest.raises(RawDataError, match="expected 2 columns"):
        read_edges(e)
    e.write_text("txId1,txId2\n1,2\n1,2,3\n")
    with pytest.raises(RawDataError, match="malformed"):
        read_edges(e)


def test_license_gate_page_evidence(lic_root: Path) -> None:
    shot = lic_root / "docs/evidence/kaggle_license_2026-11-26.png"
    edit_record(
        lic_root,
        verification_status="CONFIRMED_OFFICIAL_PAGE",
        license_evidence_type=["kaggle_api_metadata", "official_page_screenshot"],
        evidence_files=[
            "docs/evidence/kaggle_api_dataset_view_2026-11-26.json",
            "docs/evidence/kaggle_license_2026-11-26.png",
        ],
    )
    with pytest.raises(LicenseGateError, match="evidence file missing"):
        verify_license_record(lic_root)
    shot.write_bytes(b"png")
    assert verify_license_record(lic_root).status == "CONFIRMED_OFFICIAL_PAGE"


def test_extract_member_checks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = make_zip(tmp_path / "a.zip", GOOD)
    monkeypatch.setattr(acquisition, "MAX_MEMBER_BYTES", 2)
    with pytest.raises(AcquisitionError, match="too large"):
        extract_archive(p, tmp_path / "raw")
    monkeypatch.undo()
    link = tmp_path / "l.zip"
    with zipfile.ZipFile(link, "w") as z:
        for i, m in enumerate(acquisition.EXPECTED_MEMBERS):
            info = zipfile.ZipInfo(m)
            if i == 0:
                info.external_attr = 0o120777 << 16  # symlink mode bits
            z.writestr(info, b"x")
    with pytest.raises(AcquisitionError, match="symbolic link"):
        extract_archive(link, tmp_path / "raw2")


def test_redirect_guard_allows_kaggle_storage() -> None:
    import urllib.request

    guard = acquisition._RedirectGuard()
    req = urllib.request.Request(acquisition.OFFICIAL_DOWNLOAD_URL)  # noqa: S310 - fixed official https URL
    new = guard.redirect_request(
        req, None, 302, "Found", {}, "https://storage.googleapis.com/kaggle-data-sets/1/2/x.zip"
    )
    assert new is not None and new.full_url.startswith("https://storage.googleapis.com/kaggle-data-sets/")
