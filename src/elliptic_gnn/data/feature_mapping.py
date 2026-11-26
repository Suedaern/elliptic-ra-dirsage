"""TX / LOCAL / FULL feature mapping: structural verification against the CSV and semantic-signature checks.

Two kinds of evidence are kept apart:

* **Mapping (index) verification**, from the file itself: column 0 is a unique integer transaction ID that
  joins to the label and edge files; column 1 is an integer in 1..49 that keeps every edge within one value
  (the defining property of the time step); the file has 1 + 166 columns. With L09's numbering
  (Feature 1 = time step), published Feature k is therefore CSV column k.
* **Semantic verification** is impossible from the anonymised values. We only test *signatures* that L09's
  semantics imply (count features lie on an integer lattice; "unique addresses <= inputs/outputs";
  correlation features are bounded), computed on development rows (steps 1-34) only.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from pydantic import Field

from elliptic_gnn.config.protocol import TxFeatureMapping
from elliptic_gnn.config.schema import StrictModel

__all__ = [
    "FeatureMappingManifest",
    "FeatureSetMapping",
    "SignatureCheck",
    "build_feature_mapping",
    "feature_columns",
]

N_COLUMNS = 167
LOCAL_RANGE = (2, 94)  # Features 2-94 (local, excluding Feature 1 = time step)
FULL_RANGE = (2, 166)  # Features 2-166
ADDRESS_RANGE = (23, 94)
AGGREGATED_RANGE = (95, 166)


class FeatureSetMapping(StrictModel):
    name: Literal["TX", "LOCAL", "FULL"]
    included_csv_columns: list[int] = Field(min_length=1)
    excluded_csv_columns: list[int]
    feature_count: int
    zero_based_after_dropping_txid_and_time: list[int]
    indexing_convention: str
    literature_evidence: list[str]
    verification_status: Literal["VERIFIED_STRUCTURAL", "FAILED"]
    semantic_status: Literal["SUPPORTED_BY_SIGNATURES", "NOT_INDEPENDENTLY_VERIFIABLE", "CONTRADICTED"]
    known_leakage_limitations: list[str]


class SignatureCheck(StrictModel):
    name: str
    columns: list[int]
    passed: bool
    value: float
    criterion: str


class FeatureMappingManifest(StrictModel):
    schema_id: Literal["feature-mapping/v1"] = "feature-mapping/v1"
    csv_column_count: int
    txid_column: int
    time_step_column: int
    published_numbering: str
    structural_checks: dict[str, bool]
    signature_checks: list[SignatureCheck]
    feature_sets: list[FeatureSetMapping]
    tx_mapping_status: Literal["VERIFIED", "PARTIAL", "FAILED"]
    notes: list[str]


def feature_columns(
    name: Literal["TX", "LOCAL", "FULL"], mapping: TxFeatureMapping | None = None
) -> list[int]:
    """CSV column indices for a feature set. txId (0) and the time step (1) are never included."""
    if name == "TX":
        if mapping is None:
            raise ValueError("the TX set needs the protocol's tx_feature_mapping")
        r = mapping.zero_based_csv_columns
        cols = list(range(r.start, r.end + 1))
    elif name == "LOCAL":
        cols = list(range(LOCAL_RANGE[0], LOCAL_RANGE[1] + 1))
    else:
        cols = list(range(FULL_RANGE[0], FULL_RANGE[1] + 1))
    if 0 in cols or 1 in cols:
        raise ValueError("txId and the time step can never be model features")
    return cols


def _lattice_residual(z: np.ndarray) -> float:
    u = np.unique(z)
    d = np.diff(u)
    d = d[d > 1e-12]
    if d.size == 0:
        return 0.0
    step = d.min()
    return float(np.abs(d / step - np.round(d / step)).max())


def _counts(z: np.ndarray) -> np.ndarray:
    u = np.unique(z)
    d = np.diff(u)
    step = d[d > 1e-12].min() if (d > 1e-12).any() else 1.0
    out: np.ndarray = np.round((z - u.min()) / step)
    return out


def build_feature_mapping(
    features: pd.DataFrame, edges: pd.DataFrame, dev_features: pd.DataFrame, tx: TxFeatureMapping
) -> FeatureMappingManifest:
    """``features``/``edges`` feed only structural (integrity-level) checks; signatures use dev rows."""
    ids = features["c0"]
    steps = features["c1"]
    step_of = pd.Series(steps.to_numpy(), index=ids.to_numpy())
    cross = (
        (edges["src"].map(step_of) != edges["dst"].map(step_of)).sum()
        if not step_of.index.has_duplicates
        else -1
    )
    structural = {
        "column_count_is_1_plus_166": features.shape[1] == N_COLUMNS,
        "col0_unique_integer_ids": bool(ids.is_unique and (ids >= 0).all()),
        "col0_joins_edges": bool(edges["src"].isin(ids).all() and edges["dst"].isin(ids).all()),
        "col1_integer_1_to_49": bool(steps.between(1, 49).all() and steps.nunique() == 49),
        "col1_constant_along_every_edge": bool(cross == 0),
        "tx_mapping_internally_consistent": tx.csv_txid_column == 0
        and tx.csv_time_step_column == 1
        and tx.csv_column_minus_published_number == 0,
        "tx_excludes_address_aggregates": not set(feature_columns("TX", tx))
        & set(range(ADDRESS_RANGE[0], ADDRESS_RANGE[1] + 1)),
    }
    f = dev_features
    sig: list[SignatureCheck] = []
    for k in (5, 6, 7, 15):
        r = _lattice_residual(f[f"c{k}"].to_numpy())
        sig.append(
            SignatureCheck(
                name=f"integer_lattice_feature_{k}",
                columns=[k],
                passed=r < 1e-6,
                value=r,
                criterion="count feature: gaps between distinct values are integer multiples "
                "(residual < 1e-6)",
            )
        )
    for a, b, label in (
        (7, 5, "unique input addresses <= inputs"),
        (15, 6, "unique output addresses <= outputs"),
    ):
        frac = float((_counts(f[f"c{a}"].to_numpy()) <= _counts(f[f"c{b}"].to_numpy())).mean())
        sig.append(
            SignatureCheck(
                name=f"order_feature_{a}_le_{b}",
                columns=[a, b],
                passed=frac == 1.0,
                value=frac,
                criterion=f"{label}, on the reconstructed lattice (fraction of rows; assumes equal minima)",
            )
        )
    for k in (13, 14, 21, 22):
        span = float(f[f"c{k}"].max() - f[f"c{k}"].min())
        sig.append(
            SignatureCheck(
                name=f"bounded_feature_{k}",
                columns=[k],
                passed=span < 6.0,
                value=span,
                criterion="correlation feature: bounded range of standardised values (span < 6)",
            )
        )
    struct_ok = all(structural.values())
    sig_ok = all(s.passed for s in sig)
    tx_cols = feature_columns("TX", tx)
    common_lit = [
        "Weber et al. 2019 (L01) and Kaggle description: 166 features; the first 94 are local "
        "and include the time step; 72 aggregated"
    ]
    sets = [
        FeatureSetMapping(
            name="TX",
            included_csv_columns=tx_cols,
            excluded_csv_columns=[0, 1, *range(ADDRESS_RANGE[0], N_COLUMNS)],
            feature_count=len(tx_cols),
            zero_based_after_dropping_txid_and_time=[c - 2 for c in tx_cols],
            indexing_convention="CSV column k (zero-based) = published Feature k "
            "(L09: Feature 1 = time step)",
            literature_evidence=[
                *common_lit,
                "Šafář et al. 2026 (L09) §3.2 and companion repository: Features 2-22 transaction-scoped",
            ],
            verification_status="VERIFIED_STRUCTURAL" if struct_ok else "FAILED",
            semantic_status="SUPPORTED_BY_SIGNATURES" if sig_ok else "CONTRADICTED",
            known_leakage_limitations=[
                "not leakage-free: entity overlap (M3) and truncated neighbourhoods (M4) remain",
                "semantics of Features 4, 8, 16 not recovered by L09",
            ],
        ),
        FeatureSetMapping(
            name="LOCAL",
            included_csv_columns=feature_columns("LOCAL"),
            excluded_csv_columns=[0, 1, *range(95, N_COLUMNS)],
            feature_count=93,
            zero_based_after_dropping_txid_and_time=list(range(0, 93)),
            indexing_convention="CSV columns 2-94 = published Features 2-94",
            literature_evidence=common_lit,
            verification_status="VERIFIED_STRUCTURAL" if struct_ok else "FAILED",
            semantic_status="NOT_INDEPENDENTLY_VERIFIABLE",
            known_leakage_limitations=[
                "contains Features 23-94: address aggregates computed after the test period (L09 M2)"
            ],
        ),
        FeatureSetMapping(
            name="FULL",
            included_csv_columns=feature_columns("FULL"),
            excluded_csv_columns=[0, 1],
            feature_count=165,
            zero_based_after_dropping_txid_and_time=list(range(0, 165)),
            indexing_convention="CSV columns 2-166 = published Features 2-166",
            literature_evidence=common_lit,
            verification_status="VERIFIED_STRUCTURAL" if struct_ok else "FAILED",
            semantic_status="NOT_INDEPENDENTLY_VERIFIABLE",
            known_leakage_limitations=[
                "contains M2 address aggregates",
                "Features 95-166 are precomputed one-hop neighbourhood aggregates, including forward "
                "neighbours and neighbours outside the release (L09 §3.2)",
            ],
        ),
    ]
    tx_status: Literal["VERIFIED", "PARTIAL", "FAILED"] = (
        "FAILED" if not struct_ok else ("VERIFIED" if sig_ok else "PARTIAL")
    )
    return FeatureMappingManifest(
        csv_column_count=int(features.shape[1]),
        txid_column=0,
        time_step_column=1,
        published_numbering="L09 companion repository: Feature 1 = time step, "
        "Features 2-166 follow in CSV order",
        structural_checks=structural,
        signature_checks=sig,
        feature_sets=sets,
        tx_mapping_status=tx_status,
        notes=[
            "Mapping verification is structural; semantic meaning cannot be verified from anonymised values.",
            "Signature checks use development rows (steps 1-34) only.",
            "VERIFIED means: index mapping verified structurally and L09-implied signatures hold; "
            "it does not mean the semantics were independently established.",
        ],
    )
