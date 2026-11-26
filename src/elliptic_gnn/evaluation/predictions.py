"""Unified prediction artifacts (restricted data; never committed).

One ``.npz`` (``allow_pickle=False``) holds the arrays; the embedded JSON metadata records experiment/run IDs,
model,
seed, fold, feature set, score type, threshold reference, checkpoint hash, dataset manifest hash, graph
artifact
hash, preprocessing hash and perturbation condition. Loading re-validates uniqueness, alignment and score
range
(through :class:`PredictionSet`) and refuses tampered or mismatched files.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import Field

from elliptic_gnn.config.hashing import canonical_json
from elliptic_gnn.config.schema import StrictModel
from elliptic_gnn.errors import IntegrityError
from elliptic_gnn.infrastructure.atomic import atomic_write_bytes
from elliptic_gnn.models.data import PredictionSet

__all__ = ["PredictionArtifactMeta", "align_predictions", "load_predictions", "save_predictions"]


class PredictionArtifactMeta(StrictModel):
    schema_id: Literal["prediction-artifact/v1"] = "prediction-artifact/v1"
    experiment_id: str
    run_id: str
    model_id: str
    model_seed: int
    fold: str
    feature_set: str
    split: Literal["train", "val"]
    score_type: Literal["probability", "logit"]
    threshold_reference: str | None = None
    checkpoint_sha256: str
    dataset_manifest_sha256: str | None
    graph_artifact_sha256: str | None = None
    preprocessing_hash: str
    perturbation: str = "clean"
    synthetic: bool
    n_rows: int = Field(ge=1)


def save_predictions(path: Path, pred: PredictionSet, meta: PredictionArtifactMeta) -> str:
    if meta.n_rows != pred.node_ids.size or meta.model_id != pred.model_id or meta.model_seed != pred.seed:
        raise IntegrityError("prediction metadata does not describe the prediction set")
    buf = io.BytesIO()
    np.savez(
        buf,
        __meta__=np.array(canonical_json(meta.model_dump(mode="json"))),
        steps=pred.steps,
        node_ids=pred.node_ids,
        labels=pred.labels,
        scores=pred.scores,
    )
    data = buf.getvalue()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(Path(path), data, overwrite=False)
    return hashlib.sha256(data).hexdigest()


def load_predictions(
    path: Path, *, expected_sha256: str, expected: dict[str, Any] | None = None
) -> tuple[PredictionSet, PredictionArtifactMeta]:
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise IntegrityError("prediction artifact hash mismatch")
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        meta = PredictionArtifactMeta.model_validate(json.loads(str(z["__meta__"])))
        arrays = {k: z[k] for k in ("steps", "node_ids", "labels", "scores")}
    for k, v in (expected or {}).items():
        if getattr(meta, k) != v:
            raise IntegrityError(f"prediction artifact {k}={getattr(meta, k)!r} differs from expected {v!r}")
    pred = PredictionSet(
        meta.model_id,
        meta.model_seed,
        meta.fold,
        meta.feature_set,
        meta.score_type,
        arrays["steps"],
        arrays["node_ids"],
        arrays["labels"],
        arrays["scores"],
        {"split": meta.split},
    )
    return pred, meta


def align_predictions(a: PredictionSet, b: PredictionSet) -> None:
    """Fail closed unless both sets cover the same (snapshot, transaction) population with equal labels."""
    if a.key_set() != b.key_set():
        raise IntegrityError("prediction sets cover different populations (missing or extra rows)")
    oa = np.lexsort((a.node_ids, a.steps))
    ob = np.lexsort((b.node_ids, b.steps))
    if not np.array_equal(a.labels[oa], b.labels[ob]):
        raise IntegrityError("prediction sets disagree on labels")
