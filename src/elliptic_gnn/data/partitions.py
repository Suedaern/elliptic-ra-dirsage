"""Temporal partition manifest (membership by time step; ID lists git-ignored, hashes committed).

For the locked test partition only the transaction count and the hash of the ID list are recorded
(structural membership); no labels, no features.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from elliptic_gnn.config.hashing import config_hash
from elliptic_gnn.config.schema import StepRange, StrictModel, TemporalProtocol
from elliptic_gnn.infrastructure.atomic import atomic_write_text

__all__ = ["Partition", "PartitionManifest", "build_partitions"]


class Partition(StrictModel):
    fold: str
    role: Literal["train", "val", "test"]
    steps: StepRange
    n_transactions: int
    n_labelled: int | None  # None for the locked test partition
    id_list_file: str
    id_list_sha256: str


class PartitionManifest(StrictModel):
    schema_id: Literal["partition-manifest/v1"] = "partition-manifest/v1"
    dataset_manifest_sha256: str
    partitions: list[Partition]
    checks: dict[str, bool]
    expected_overlaps: list[str]
    manifest_sha256: str = ""

    def compute_hash(self) -> str:
        return config_hash(self.model_dump(mode="json", exclude={"manifest_sha256"}))


def _ids_text(ids: np.ndarray) -> str:
    return "".join(f"{i}\n" for i in np.sort(ids))


def build_partitions(
    features: pd.DataFrame,
    classes: pd.DataFrame,
    protocol: TemporalProtocol,
    dataset_manifest_sha256: str,
    split_dir: Path,
    *,
    write_lists: bool = True,
) -> PartitionManifest:
    steps = features["c1"].to_numpy()
    ids = features["c0"].to_numpy()
    labelled = set(classes.loc[classes["class"] != "unknown", "txId"].to_numpy().tolist())
    parts: list[Partition] = []
    members: dict[tuple[str, str], set[int]] = {}

    def add(fold: str, role: Literal["train", "val", "test"], rng: StepRange) -> None:
        sel = ids[(steps >= rng.start) & (steps <= rng.end)]
        text = _ids_text(sel)
        name = f"{fold}_{role}.txt" if role != "test" else "TEST_locked.txt"
        if write_lists:
            split_dir.mkdir(parents=True, exist_ok=True)
            atomic_write_text(split_dir / name, text, overwrite=True)
        members[(fold, role)] = set(sel.tolist())
        n_lab = None if role == "test" else sum(1 for i in sel.tolist() if i in labelled)
        parts.append(
            Partition(
                fold=fold,
                role=role,
                steps=rng,
                n_transactions=int(sel.size),
                n_labelled=n_lab,
                id_list_file=f"data/manifests/splits/{name}",
                id_list_sha256=hashlib.sha256(text.encode()).hexdigest(),
            )
        )

    for fold in protocol.folds:
        add(fold.id, "train", fold.train)
        add(fold.id, "val", fold.val)
    add("TEST", "test", protocol.test)
    test = members[("TEST", "test")]
    checks: dict[str, bool] = {}
    for fold in protocol.folds:
        tr, va = members[(fold.id, "train")], members[(fold.id, "val")]
        checks[f"{fold.id}.train_val_disjoint"] = not (tr & va)
        checks[f"{fold.id}.train_test_disjoint"] = not (tr & test)
        checks[f"{fold.id}.val_test_disjoint"] = not (va & test)
    covered = set().union(*members.values())
    checks["every_transaction_in_some_partition"] = covered == set(ids.tolist())
    checks["no_duplicate_transaction_ids"] = len(set(ids.tolist())) == len(ids)
    trains = [members[(f.id, "train")] for f in protocol.folds]
    expected = []
    for a, b, fa, fb in zip(trains, trains[1:], protocol.folds, protocol.folds[1:], strict=False):
        checks[f"{fa.id}.train_subset_of_{fb.id}.train"] = a <= b
        expected.append(f"{fa.id} train ⊂ {fb.id} train (rolling origin; expected overlap across folds)")
    m = PartitionManifest(
        dataset_manifest_sha256=dataset_manifest_sha256,
        partitions=parts,
        checks=checks,
        expected_overlaps=expected,
    )
    return m.model_copy(update={"manifest_sha256": m.compute_hash()})
