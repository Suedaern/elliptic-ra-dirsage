"""Dataset-wide integrity validation (integrity-only access; aggregate results only).

Every statistic is computed from the files and only then compared with the literature values. Nothing is
removed, repaired or reordered. The report contains dataset-wide totals and pass/fail checks only: no
test-period per-step distributions, no feature values, no identifiers.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import Field

from elliptic_gnn.config.schema import ExpectedCounts, StrictModel
from elliptic_gnn.data.reader import CLASSES_FILE, EDGES_FILE, FEATURES_FILE, RawDataset

__all__ = ["CLASS_MAPPING", "Check", "ValidationReport", "validate_dataset"]

#: Official encoding (Kaggle dataset description and Weber et al. 2019): class1 = illicit, class2 = licit.
CLASS_MAPPING: dict[str, Literal["illicit", "licit", "unknown"]] = {
    "1": "illicit",
    "2": "licit",
    "unknown": "unknown",
}
EXPECTED_FEATURE_COLUMNS = 167  # txId + 166 features (time step = Feature 1)
N_STEPS = 49

Status = Literal["PASS", "FAIL", "INFO"]


class Check(StrictModel):
    name: str
    status: Status
    observed: int | float | str | bool | None = None
    expected: int | float | str | bool | None = None
    detail: str = ""


class ValidationReport(StrictModel):
    schema_id: Literal["dataset-validation/v1"] = "dataset-validation/v1"
    status: Literal["PASSED", "FAILED"]
    access_mode: Literal["integrity_only_access"] = "integrity_only_access"
    generated_at: str
    checks: list[Check] = Field(min_length=1)
    dataset_wide_totals: dict[str, int]
    parse_issues: list[str]

    def failed(self) -> list[Check]:
        return [c for c in self.checks if c.status == "FAIL"]


def validate_dataset(ds: RawDataset, expected: ExpectedCounts) -> ValidationReport:
    checks: list[Check] = []

    def add(name: str, ok: bool | None, observed: Any = None, exp: Any = None, detail: str = "") -> None:
        status: Status = "INFO" if ok is None else ("PASS" if ok else "FAIL")
        checks.append(Check(name=name, status=status, observed=observed, expected=exp, detail=detail))

    f, c, e = ds.features, ds.classes, ds.edges
    fmt_f, fmt_c, fmt_e = (ds.formats.get(n) for n in (FEATURES_FILE, CLASSES_FILE, EDGES_FILE))
    # ---------------------------------------------------------------- formats
    if fmt_f is not None:
        add("features.header_absent", not fmt_f.has_header, fmt_f.has_header, False)
        add("features.delimiter", fmt_f.delimiter == ",", fmt_f.delimiter, ",")
        add(
            "features.encoding",
            fmt_f.encoding in {"ascii", "utf-8"} and not fmt_f.bom,
            fmt_f.encoding,
            "ascii/utf-8 without BOM",
        )
    if fmt_c is not None:
        add(
            "classes.header",
            fmt_c.has_header and fmt_c.first_fields[:2] == ("txId", "class"),
            ",".join(fmt_c.first_fields),
            "txId,class",
        )
        add("classes.delimiter", fmt_c.delimiter == ",", fmt_c.delimiter, ",")
    if fmt_e is not None:
        add(
            "edges.header",
            fmt_e.has_header and fmt_e.first_fields[:2] == ("txId1", "txId2"),
            ",".join(fmt_e.first_fields),
            "txId1,txId2",
        )
        add("edges.delimiter", fmt_e.delimiter == ",", fmt_e.delimiter, ",")
    add("parse_issues", not ds.issues, len(ds.issues), 0, "; ".join(ds.issues[:5]))

    # ---------------------------------------------------------------- features
    add(
        "features.column_count",
        f.shape[1] == EXPECTED_FEATURE_COLUMNS,
        int(f.shape[1]),
        EXPECTED_FEATURE_COLUMNS,
    )
    add("features.row_count", len(f) == expected.nodes, len(f), expected.nodes)
    ids = f["c0"].to_numpy()
    add("features.txid_valid", bool((ids >= 0).all()), int((ids < 0).sum()), 0, "invalid identifiers")
    dup_ids = int(pd.Series(ids).duplicated().sum())
    add("features.txid_unique", dup_ids == 0, dup_ids, 0)
    steps = f["c1"].to_numpy()
    in_range = (steps >= 1) & (steps <= N_STEPS)
    add("features.time_step_range", bool(in_range.all()), int((~in_range).sum()), 0, "rows outside 1..49")
    n_steps = int(pd.Series(steps[in_range]).nunique())
    add("features.time_step_count", n_steps == expected.time_steps, n_steps, expected.time_steps)
    values = f.iloc[:, 2:].to_numpy(dtype=np.float64, copy=False)
    n_nan = int(np.isnan(values).sum())
    n_inf = int(np.isinf(values).sum())
    add("features.nan_values", n_nan == 0, n_nan, 0)
    add("features.inf_values", n_inf == 0, n_inf, 0)
    empty_rows = int(np.isnan(values).all(axis=1).sum()) if values.size else len(f)
    add("features.empty_rows", empty_rows == 0, empty_rows, 0)

    # ---------------------------------------------------------------- classes
    add("classes.row_count", len(c) == expected.nodes, len(c), expected.nodes)
    cid = c["txId"]
    dup_records = int(c.duplicated().sum())
    add("classes.duplicate_records", dup_records == 0, dup_records, 0)
    per_id = c.groupby("txId")["class"].nunique()
    conflicting = int((per_id > 1).sum())
    add("classes.conflicting_labels", conflicting == 0, conflicting, 0)
    unexpected = sorted(set(c["class"].unique()) - set(CLASS_MAPPING))
    add("classes.class_values", not unexpected, ",".join(unexpected) or "none", "1,2,unknown")
    feature_ids = pd.Index(ids)
    missing_label = int((~feature_ids.isin(cid)).sum())
    orphan_label = int((~cid.isin(feature_ids)).sum())
    add("join.features_without_label_record", missing_label == 0, missing_label, 0, "joined on explicit txId")
    add("join.labels_without_feature_record", orphan_label == 0, orphan_label, 0, "joined on explicit txId")

    counts = {CLASS_MAPPING.get(k, f"unexpected:{k}"): int(v) for k, v in c["class"].value_counts().items()}
    for name, exp in (
        ("illicit", expected.illicit),
        ("licit", expected.licit),
        ("unknown", expected.unknown),
    ):
        add(
            f"totals.{name}",
            counts.get(name, 0) == exp,
            counts.get(name, 0),
            exp,
            "dataset-wide total (published)",
        )

    # ---------------------------------------------------------------- edges
    add("edges.row_count", len(e) == expected.edges, len(e), expected.edges)
    unknown_src = int((~e["src"].isin(feature_ids)).sum())
    unknown_dst = int((~e["dst"].isin(feature_ids)).sum())
    add("edges.unknown_source", unknown_src == 0, unknown_src, 0)
    add("edges.unknown_target", unknown_dst == 0, unknown_dst, 0)
    dup_edges = int(e.duplicated().sum())
    add("edges.duplicate_directed", dup_edges == 0, dup_edges, 0)
    self_loops = int((e["src"] == e["dst"]).sum())
    add("edges.self_loops", self_loops == 0, self_loops, 0)
    fwd = pd.MultiIndex.from_frame(e[["src", "dst"]])
    rev = pd.MultiIndex.from_arrays([e["dst"], e["src"]])
    reverse_pairs = int(fwd.isin(rev).sum())
    add(
        "edges.reverse_pairs",
        None,
        reverse_pairs,
        None,
        "edges whose reverse also exists (reported, not an error)",
    )
    step_of = pd.Series(steps, index=feature_ids)
    if not step_of.index.has_duplicates:
        s_src = e["src"].map(step_of)
        s_dst = e["dst"].map(step_of)
        known = s_src.notna() & s_dst.notna()
        cross = int((s_src[known] != s_dst[known]).sum())
        add("edges.cross_time_step", cross == expected.cross_time_edges, cross, expected.cross_time_edges)
    else:
        add(
            "edges.cross_time_step",
            False,
            None,
            expected.cross_time_edges,
            "not computable: duplicate transaction IDs",
        )

    totals = {
        "transactions": len(f),
        "directed_edges": len(e),
        "time_steps": n_steps,
        "illicit": counts.get("illicit", 0),
        "licit": counts.get("licit", 0),
        "unknown": counts.get("unknown", 0),
        "feature_columns_including_txid": int(f.shape[1]),
    }
    status: Literal["PASSED", "FAILED"] = "FAILED" if any(ch.status == "FAIL" for ch in checks) else "PASSED"
    return ValidationReport(
        status=status,
        generated_at=datetime.now(tz=UTC).isoformat(timespec="seconds"),
        checks=checks,
        dataset_wide_totals=totals,
        parse_issues=ds.issues,
    )
