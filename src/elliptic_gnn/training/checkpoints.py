"""Checkpoint serialisation with integrity metadata (CHECKPOINT_MANAGEMENT.md).

* PyTorch (Phase 4 neural baselines and the Phase 5 directional models): ``state_dict`` saved with
  ``torch.save``; loaded with ``torch.load(weights_only=True)`` (restricted unpickler) and
  ``load_state_dict(strict=True)`` into a network rebuilt from the stored configuration.
* XGBoost: native UBJSON model format (``save_model``/``load_model``).
* Random Forest: scikit-learn has no pickle-free format in the pinned environment (``skops`` is not installed
  and not added without approval). It is serialised with ``pickle`` and **only locally generated, trusted**
  files are loaded: the SHA-256 recorded at save time is verified **before** unpickling.
* Every checkpoint has a metadata file with model ID, config hash, feature set, fold, seed, fit status,
  training population hash, preprocessing hash, git commit, environment fingerprint and the artifact SHA-256.
  Files are never overwritten; wrong model/feature set/fold/config or a tampered file is refused.
"""

from __future__ import annotations

import hashlib
import io
import json
import pickle
import tempfile
from pathlib import Path
from typing import Any, Literal

import torch
from pydantic import Field
from xgboost import XGBClassifier

from elliptic_gnn.config.schema import Hex64, StrictModel
from elliptic_gnn.errors import IntegrityError
from elliptic_gnn.infrastructure.atomic import atomic_write_bytes, atomic_write_json
from elliptic_gnn.models.baselines import Baseline, NeuralBaseline, RFBaseline, XGBBaseline, make_baseline
from elliptic_gnn.models.config import (
    DIRECTIONAL_IDS,
    DirectionalConfig,
    GNNConfig,
    MLPConfig,
    RFConfig,
    XGBConfig,
)

__all__ = ["CheckpointMetadata", "CheckpointMismatchError", "load_checkpoint", "save_checkpoint"]


class CheckpointMismatchError(IntegrityError):
    """A checkpoint does not match what the caller expects, or its file was modified."""


class CheckpointMetadata(StrictModel):
    schema_id: Literal["baseline-checkpoint/v1"] = "baseline-checkpoint/v1"
    model_id: str
    config: dict[str, Any]
    config_hash: Hex64
    feature_set: str
    fold: str
    seed: int
    fit_status: str
    best_epoch: int | None = None
    training_population_sha256: str
    preprocessing_hash: str
    synthetic: bool
    git_commit: str | None
    environment_fingerprint: str | None
    format: Literal["torch-state-dict", "xgboost-ubj", "pickle-trusted-local"]
    artifact_file: str
    artifact_sha256: Hex64
    size_bytes: int = Field(ge=0)


Format = Literal["torch-state-dict", "xgboost-ubj", "pickle-trusted-local"]


def _serialise(model: Baseline) -> tuple[bytes, Format, str]:
    if isinstance(model, NeuralBaseline):
        buf = io.BytesIO()
        torch.save(model.net.state_dict(), buf)
        return buf.getvalue(), "torch-state-dict", ".pt"
    if isinstance(model, XGBBaseline):
        if model.model is None:
            raise IntegrityError("model is not fitted")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.ubj"
            model.model.save_model(p)
            return p.read_bytes(), "xgboost-ubj", ".ubj"
    if model.model is None:
        raise IntegrityError("model is not fitted")
    return pickle.dumps(model.model, protocol=pickle.HIGHEST_PROTOCOL), "pickle-trusted-local", ".pkl"


def save_checkpoint(
    model: Baseline,
    directory: Path,
    name: str,
    *,
    feature_set: str,
    fold: str,
    synthetic: bool,
    preprocessing_hash: str,
    git_commit: str | None = None,
    environment_fingerprint: str | None = None,
) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    data, fmt, ext = _serialise(model)
    art = directory / f"{name}{ext}"
    atomic_write_bytes(art, data, overwrite=False)
    info = model.fit_info
    meta = CheckpointMetadata(
        model_id=model.model_id,
        config=model.config.model_dump(mode="json"),
        config_hash=model.config.config_hash(),
        feature_set=feature_set,
        fold=fold,
        seed=model.config.seed,
        fit_status="fitted" if info else "unfitted",
        best_epoch=info.get("best_epoch"),
        training_population_sha256=str(info.get("training_population_sha256", "")),
        preprocessing_hash=preprocessing_hash,
        synthetic=synthetic,
        git_commit=git_commit,
        environment_fingerprint=environment_fingerprint,
        format=fmt,
        artifact_file=art.name,
        artifact_sha256=hashlib.sha256(data).hexdigest(),
        size_bytes=len(data),
    )
    meta_path = directory / f"{name}.meta.json"
    atomic_write_json(meta_path, meta.model_dump(mode="json"), overwrite=False)
    return meta_path


def load_checkpoint(meta_path: Path, *, expected: dict[str, Any]) -> tuple[Baseline, CheckpointMetadata]:
    """Verify metadata against ``expected`` (model_id, feature_set, fold, config_hash, ...) and the hash."""
    meta = CheckpointMetadata.model_validate(json.loads(Path(meta_path).read_text(encoding="utf-8")))
    for k, v in expected.items():
        if getattr(meta, k) != v:
            raise CheckpointMismatchError(f"checkpoint {k}={getattr(meta, k)!r} differs from expected {v!r}")
    art = Path(meta_path).parent / meta.artifact_file
    data = art.read_bytes()
    if hashlib.sha256(data).hexdigest() != meta.artifact_sha256:
        raise CheckpointMismatchError("checkpoint file hash mismatch (modified or corrupted)")
    cfg = meta.config
    if meta.format == "torch-state-dict":
        conf: MLPConfig | GNNConfig | DirectionalConfig
        if cfg["model_id"] == "mlp":
            conf = MLPConfig(**cfg)
        elif cfg["model_id"] in DIRECTIONAL_IDS:
            conf = DirectionalConfig(**cfg)
        else:
            conf = GNNConfig(**cfg)
        if conf.config_hash() != meta.config_hash:
            raise CheckpointMismatchError("stored configuration does not match its hash")
        model = make_baseline(conf)
        if not isinstance(model, NeuralBaseline):  # pragma: no cover - neural configs build neural models
            raise CheckpointMismatchError("configuration does not describe a neural model")
        state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        try:
            model.net.load_state_dict(state, strict=True)
        except RuntimeError as exc:
            raise CheckpointMismatchError(f"state dict does not fit the architecture: {exc}") from exc
        model.fit_info = {"loaded_from": art.name}
        return model, meta
    if meta.format == "xgboost-ubj":
        xconf = XGBConfig(**cfg)
        xm = XGBBaseline(xconf)
        clf = XGBClassifier()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.ubj"
            p.write_bytes(data)
            clf.load_model(p)
        xm.model = clf
        xm.fit_info = {"loaded_from": art.name}
        return xm, meta
    rconf = RFConfig(**cfg)
    rm = RFBaseline(rconf)
    rm.model = pickle.loads(data)  # noqa: S301 - hash verified above; trusted local artifact only
    rm.fit_info = {"loaded_from": art.name}
    return rm, meta
