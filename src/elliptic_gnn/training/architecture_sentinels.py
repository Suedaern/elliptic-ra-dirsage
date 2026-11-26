"""Phase 5 architecture leakage and fairness sentinels A1-A12 (synthetic only; LEAKAGE_SENTINELS.md).

Label mutations are applied to inputs of the gate and of the proxy computation only. That the training loss
changes when labels change is expected and is not tested as leakage.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
import torch

from elliptic_gnn.errors import IntegrityError, TestAccessDenied
from elliptic_gnn.graphs.permutation import sp_permutation
from elliptic_gnn.graphs.snapshot import availability_masks
from elliptic_gnn.infrastructure.seeds import derive_seed
from elliptic_gnn.models.adapter import (
    AdapterRequest,
    ExpectedIdentity,
    SyntheticArtifactSource,
    build_fold,
)
from elliptic_gnn.models.baselines import make_baseline
from elliptic_gnn.models.config import NeuralTraining, config_for
from elliptic_gnn.models.data import FoldData, SnapshotData, make_synthetic_fold
from elliptic_gnn.models.gnn.directional import DirectionalLayer, DirectionalNet, availability_mask
from elliptic_gnn.models.proposed import DirectionalModel
from elliptic_gnn.models.proxy_inputs import attach_proxies, perturb_fold, sp_shuffle
from elliptic_gnn.training.authorization import TrainingNotAuthorizedError, assert_authorized

__all__ = ["architecture_sentinels", "synthetic_proxy_fold"]


def _r(ok: bool, detail: str) -> dict[str, Any]:
    return {"passed": bool(ok), "detail": detail}


def synthetic_proxy_fold(
    seed: int = 21, *, dim: int = 21, feature_set: str = "TX", fold: str = "F3"
) -> FoldData:
    return attach_proxies(
        replace(make_synthetic_fold(seed=seed, dim=dim, feature_set=feature_set), fold=fold)
    )


def _flip_labels(f: FoldData) -> FoldData:
    def flip(s: SnapshotData) -> SnapshotData:
        y = s.labels.copy()
        y[s.labels == 1], y[s.labels == 0] = 0, 1
        return replace(s, labels=y)

    return replace(f, snapshots=tuple(flip(s) for s in f.snapshots))


def _quick(model_id: str, fold: FoldData, seed: int = 42) -> DirectionalModel:
    tr = NeuralTraining(lr=1e-2, max_epochs=6, patience=6, batch_snapshots=2)
    m = make_baseline(
        config_for(
            model_id, seed=seed, in_dim=fold.in_dim, feature_set=fold.feature_set, hidden_dim=8, training=tr
        )
    )
    assert isinstance(m, DirectionalModel)
    return m


def _refused(fn: Callable[[], object], *errors: type[BaseException]) -> bool:
    try:
        fn()
    except errors:
        return True
    return False


def architecture_sentinels() -> dict[str, dict[str, Any]]:
    fold = synthetic_proxy_fold()
    flipped_raw = _flip_labels(replace(make_synthetic_fold(seed=21, dim=21), fold="F3"))
    res: dict[str, dict[str, Any]] = {}

    # A1 gate never sees labels: signature has no label argument; label mutation leaves fusion weights
    # unchanged
    sig = set(inspect.signature(DirectionalNet.forward).parameters) | set(
        inspect.signature(DirectionalLayer.forward).parameters
    )
    m = _quick("ra_dirsage", fold)
    m.fit(fold)
    d1 = m.gate_diagnostics(fold, "val")
    d2 = m.gate_diagnostics(attach_proxies(flipped_raw), "val")
    res["A1_no_labels_in_gate"] = _r(
        not any("label" in p or p == "y" for p in sig) and np.array_equal(d1.alphas, d2.alphas),
        (
            "gate inputs exclude labels (forward signatures); flipping "
            "every label leaves all fusion weights unchanged"
        ),
    )

    # A2 proxies never see labels
    f2 = attach_proxies(flipped_raw)
    same = all(
        np.array_equal(a.proxies, b.proxies)  # type: ignore[arg-type]
        for a, b in zip(fold.snapshots, f2.snapshots, strict=True)
    )
    res["A2_no_labels_in_proxies"] = _r(
        same and fold.proxy_scaler_hash == f2.proxy_scaler_hash,
        "flipping every label leaves proxies and the proxy-scaler hash unchanged",
    )

    # A3 a TX model cannot read LOCAL/FULL features
    local = synthetic_proxy_fold(dim=93, feature_set="LOCAL")
    tx_model = _quick("ra_dirsage", fold)
    refusals = [
        _refused(lambda: config_for("ra_dirsage", in_dim=93, feature_set="TX"), ValueError),
        _refused(lambda: config_for("ri_dirsage_g", in_dim=25, feature_set="TX"), ValueError),
        _refused(lambda: tx_model.fit(local), IntegrityError),
        _refused(lambda: tx_model.predict(local, "val"), IntegrityError),
    ]
    res["A3_feature_set_isolation"] = _r(
        all(refusals),
        f"TX config with 93/25 inputs, TX model on a LOCAL fold (fit, predict) refused: {refusals}",
    )

    # A4 the proxy scaler is never fitted on validation data (or on perturbed graphs)
    def scramble_val(s: SnapshotData) -> SnapshotData:
        return (
            replace(s, x=s.x * 3.0 + 1.0, edge_index=s.edge_index[:, ::2].copy()) if s.split == "val" else s
        )

    base = replace(make_synthetic_fold(seed=21, dim=21), fold="F3")
    f_val = attach_proxies(replace(base, snapshots=tuple(scramble_val(s) for s in base.snapshots)))
    pert = perturb_fold(fold, "P1", 0.5, 101)
    res["A4_proxy_scaler_training_only"] = _r(
        f_val.proxy_scaler_hash == fold.proxy_scaler_hash
        and pert.fold.proxy_scaler_hash == fold.proxy_scaler_hash,
        (
            "changing validation features/edges or perturbing validation "
            "graphs leaves the proxy scaler unchanged"
        ),
    )

    # A5 no future snapshot access: proxies of a snapshot depend on that snapshot only
    last = fold.snapshots[-1].step

    def scramble_last(s: SnapshotData) -> SnapshotData:
        return replace(s, x=-s.x, edge_index=s.edge_index[::-1].copy()) if s.step == last else s

    f_fut = attach_proxies(replace(base, snapshots=tuple(scramble_last(s) for s in base.snapshots)))
    unchanged = all(
        np.array_equal(a.proxies, b.proxies)  # type: ignore[arg-type]
        for a, b in zip(fold.snapshots, f_fut.snapshots, strict=True)
        if a.step != last
    )
    res["A5_no_future_snapshot_access"] = _r(
        unchanged, f"changing snapshot {last} leaves the proxies of every other snapshot unchanged"
    )

    # A6 availability masks: network masks equal the Phase 3 masks; masked channels get exactly zero weight
    ok_masks = all(
        np.array_equal(
            availability_mask(torch.from_numpy(s.edge_index), s.n_nodes).numpy(),
            np.stack(list(availability_masks(s.edge_index, s.n_nodes).values()), axis=1),
        )
        for s in fold.snapshots
    )
    v = d1.validate()
    res["A6_availability_masking"] = _r(
        ok_masks and v["masked_channels_exactly_zero"] and v["isolated_nodes_self_weight_one"],
        f"network masks equal graphs.snapshot.availability_masks; gate validation {v['passed']}",
    )

    # A7 SP permutation scope
    shuffled, hashes = sp_shuffle(fold.split("val"), 42)
    within = all(
        sorted(map(tuple, a.proxies.tolist())) == sorted(map(tuple, b.proxies.tolist()))  # type: ignore[union-attr]
        for a, b in zip(fold.split("val"), shuffled, strict=True)
    )
    seeds_ok = all(
        sp_permutation(42, s.step, s.n_nodes)[1] == derive_seed(42, "sp", s.step) for s in shuffled
    )
    _, hashes_flip = sp_shuffle(f2.split("val"), 42)
    _, hashes_pert = sp_shuffle(pert.fold.split("val"), 42)
    edges_kept = all(
        np.array_equal(a.edge_index, b.edge_index) for a, b in zip(fold.split("val"), shuffled, strict=True)
    )
    res["A7_sp_permutation_scope"] = _r(
        within and seeds_ok and hashes == hashes_flip == hashes_pert and edges_kept,
        "rows permuted jointly within each snapshot; derive_seed(seed, "
        "'sp', t); label-independent; identical on "
        "clean and perturbed graphs; edges (hence masks) untouched",
    )

    # A8 equal RA / SP parameter count and shapes
    ra, sp = _quick("ra_dirsage", fold), _quick("sp_dirsage", fold)
    shapes = [(k, tuple(t.shape)) for k, t in ra.net.state_dict().items()]
    res["A8_equal_ra_sp_parameters"] = _r(
        ra.complexity()["total"] == sp.complexity()["total"]
        and shapes == [(k, tuple(t.shape)) for k, t in sp.net.state_dict().items()],
        (
            f"RA {ra.complexity()['total']} = SP {sp.complexity()['total']} "
            f"trainable parameters; identical shapes"
        ),
    )

    # A9 shared perturbation graph identity (independent of model, seed and feature set)
    rng = np.random.default_rng(5)
    same_graph_local = attach_proxies(
        replace(
            base,
            feature_set="LOCAL",
            snapshots=tuple(
                replace(s, x=rng.normal(size=(s.n_nodes, 93)).astype(np.float32)) for s in base.snapshots
            ),
        )
    )
    p_a = perturb_fold(fold, "P2", 0.25, 202)
    p_b = perturb_fold(same_graph_local, "P2", 0.25, 202)
    res["A9_shared_perturbation_graphs"] = _r(
        p_a.edge_sha256 == p_b.edge_sha256,
        "same snapshot graph + (type, level, base seed) -> identical "
        "perturbed edge sets for TX and LOCAL inputs "
        "(the generator never sees features, labels or models)",
    )

    # A10 active graph / proxy consistency
    s0 = fold.split("val")[0]
    mismatch = _refused(lambda: replace(s0, edge_index=s0.edge_index[:, 1:].copy()), IntegrityError)
    p2 = perturb_fold(fold, "P2", 0.5, 101)
    p1 = perturb_fold(fold, "P1", 0.5, 101)
    deg_same = all(
        np.array_equal(a.proxies[:, :2], b.proxies[:, :2])  # type: ignore[index]
        for a, b in zip(fold.split("val"), p2.fold.split("val"), strict=True)
    )
    deg_p1_changed = any(
        not np.array_equal(a.proxies[:, :2], b.proxies[:, :2])  # type: ignore[index]
        for a, b in zip(fold.split("val"), p1.fold.split("val"), strict=True)
    )
    res["A10_active_graph_proxy_consistency"] = _r(
        mismatch and deg_same and deg_p1_changed,
        (
            "proxies paired with another edge index are refused; "
            "P2 keeps degree proxies exactly, P1 changes them"
        ),
    )

    # A11 real-data execution denied (models and adapter)
    dev = replace(
        fold,
        provenance="development",
        provenance_id="dev",
        dataset_manifest_sha256="x" * 64,
        graph_artifact_root="artifacts/graphs/x",
    )
    src = SyntheticArtifactSource(fold)
    src.provenance = "development"
    exp = ExpectedIdentity(None, fold.preprocessing_hash, fold.proxy_scaler_hash)
    denied = [
        _refused(lambda: m.fit(dev), TrainingNotAuthorizedError),
        _refused(lambda: m.predict(dev, "val"), TrainingNotAuthorizedError),
        _refused(lambda: m.gate_diagnostics(dev, "val"), TrainingNotAuthorizedError),
        _refused(lambda: build_fold(src, AdapterRequest("F3", "TX"), exp), TrainingNotAuthorizedError),
    ]
    res["A11_real_data_denied"] = _r(
        all(denied) and not src.accessed,
        f"fit/predict/gate diagnostics on a development fold and the adapter on a development source denied "
        f"{sum(denied)}/4; artifacts accessed: {len(src.accessed)}",
    )

    # A12 final-test execution denied
    test_src = SyntheticArtifactSource(fold, tamper="test_period")
    final = [
        _refused(lambda: assert_authorized("final_test"), TrainingNotAuthorizedError),
        _refused(lambda: replace(s0, split="test"), TestAccessDenied),  # type: ignore[arg-type]
        _refused(lambda: build_fold(test_src, AdapterRequest("F3", "TX"), exp), TestAccessDenied),
    ]
    res["A12_final_test_denied"] = _r(
        all(final), f"final-test authorisation, test split and test-period adapter: {final}"
    )
    return res
