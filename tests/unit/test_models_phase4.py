"""Phase 4 baselines, training engine, authorisation guard and checkpoints (synthetic data only)."""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from pydantic import ValidationError
from torch import nn

from elliptic_gnn.errors import IntegrityError, TestAccessDenied
from elliptic_gnn.models import baselines as bl
from elliptic_gnn.models.baselines import NeuralBaseline, RFBaseline, XGBBaseline, make_baseline
from elliptic_gnn.models.config import (
    SEARCH_SPACES,
    GNNConfig,
    MLPConfig,
    NeuralTraining,
    RFConfig,
    XGBConfig,
    check_in_search_space,
    config_for,
)
from elliptic_gnn.models.data import FoldData, PredictionSet, SnapshotData, make_synthetic_fold
from elliptic_gnn.models.describe import describe_model
from elliptic_gnn.models.gnn.networks import BaselineNet, DirSAGEConv, build_network, count_parameters
from elliptic_gnn.training import engine
from elliptic_gnn.training.authorization import (
    AUTHORIZED_REQUESTS,
    TrainingNotAuthorizedError,
    assert_authorized,
    assert_fold_allowed,
)
from elliptic_gnn.training.checkpoints import CheckpointMismatchError, load_checkpoint, save_checkpoint
from elliptic_gnn.training.engine import (
    TrainingFailureError,
    compute_pos_weight,
    iter_batches,
    predict_logits,
    resolve_device,
    train_network,
)

FAST = NeuralTraining(lr=1e-2, max_epochs=15, patience=5, batch_snapshots=2)


@pytest.fixture(scope="module")
def fold() -> FoldData:
    return make_synthetic_fold(seed=7)


def dev_fold(fold: FoldData) -> FoldData:
    """Same arrays, but labelled as a development (real-data) fold: must be refused in Phase 4."""
    return replace(
        fold,
        provenance="development",
        provenance_id="dev",
        dataset_manifest_sha256="a" * 64,
        graph_artifact_root="artifacts/graphs/x",
    )


def snap(step: int = 1, split: str = "train", n: int = 3, **kw: object) -> SnapshotData:
    args: dict[str, object] = {
        "tx_ids": np.arange(n, dtype=np.int64),
        "x": np.zeros((n, 2), np.float32),
        "edge_index": np.zeros((2, 0), np.int64),
        "labels": np.array([1, 0, -1][:n], np.int8),
    }
    args.update(kw)
    return SnapshotData(step, split, **args)  # type: ignore[arg-type]


# ---------------------------------------------------------------- configuration
def test_config_validation_and_search_space() -> None:
    assert config_for("rf").model_id == "rf"
    assert isinstance(config_for("sage", in_dim=4), GNNConfig)
    with pytest.raises(ValueError, match="unknown model ID"):  # Phase 5: ra_dirsage is now implemented
        config_for("not_a_model")
    with pytest.raises(ValidationError):  # Phase 5 configs need an explicit input dimension
        config_for("ra_dirsage")
    with pytest.raises(ValidationError):
        RFConfig(max_features=1.5)
    with pytest.raises(ValidationError):
        RFConfig(unknown_field=1)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        MLPConfig(in_dim=0)
    with pytest.raises(ValidationError):
        XGBConfig(device="tpu")  # type: ignore[arg-type]
    check_in_search_space("rf", {"max_features": 0.3, "class_weight": None})
    with pytest.raises(ValueError, match="not an approved HPO dimension"):
        check_in_search_space("mlp", {"num_layers": 3})
    with pytest.raises(ValueError, match="outside the approved values"):
        check_in_search_space("sage", {"hidden_dim": 256})
    with pytest.raises(
        ValueError, match="no approved search space"
    ):  # Phase 5: RI/SP inherit RA's configuration
        check_in_search_space("ri_dirsage_g", {})
    assert set(SEARCH_SPACES) == {"rf", "xgb", "mlp", "sage", "dirsage", "dirsage_g", "ra_dirsage"}
    a, b = MLPConfig(in_dim=4), MLPConfig(in_dim=4, dropout=0.5)
    assert a.config_hash() == MLPConfig(in_dim=4).config_hash() != b.config_hash()


# ---------------------------------------------------------------- data contract
def test_snapshot_contract() -> None:
    with pytest.raises(TestAccessDenied):
        snap(split="test")
    with pytest.raises(IntegrityError, match="shapes"):
        snap(x=np.zeros((2, 2), np.float32))
    with pytest.raises(IntegrityError, match="strictly increasing"):
        snap(tx_ids=np.array([0, 2, 1], np.int64))
    with pytest.raises(IntegrityError, match="labels"):
        snap(labels=np.array([1, 0, 2], np.int8))
    with pytest.raises(IntegrityError, match=r"shape \(2, E\)"):
        snap(edge_index=np.zeros((3, 1), np.int64))
    with pytest.raises(IntegrityError, match="outside the snapshot"):
        snap(edge_index=np.array([[0], [3]], np.int64))
    with pytest.raises(IntegrityError, match="non-finite"):
        snap(x=np.array([[np.nan, 0], [0, 0], [0, 0]], np.float32))
    s = snap(edge_index=np.array([[0], [1]], np.int64))
    assert s.n_nodes == 3 and s.undirected_edge_index().shape[1] == 2


def test_fold_contract(fold: FoldData) -> None:
    a, b = snap(1), snap(2, "val")
    with pytest.raises(IntegrityError, match="duplicate"):
        FoldData("F", "TX", (a, snap(1)), "synthetic", "synthetic:x")
    with pytest.raises(IntegrityError, match="feature dimension"):
        FoldData("F", "TX", (a, snap(2, x=np.zeros((3, 5), np.float32))), "synthetic", "synthetic:x")
    with pytest.raises(IntegrityError, match="cannot reference the real dataset"):
        FoldData("F", "TX", (a, b), "synthetic", "synthetic:x", dataset_manifest_sha256="a" * 64)
    with pytest.raises(IntegrityError, match="cannot reference the real dataset"):
        FoldData("F", "TX", (a, b), "synthetic", "real")
    with pytest.raises(IntegrityError, match="development fold"):
        FoldData("F", "TX", (a, b), "development", "dev")
    x, y = fold.labeled_xy("train")
    n_lab = sum(int((s.labels >= 0).sum()) for s in fold.split("train"))
    assert x.shape[0] == y.size == n_lab and (y >= 0).all()
    assert fold.population_hash("train") != fold.population_hash("val")


def test_prediction_set_contract() -> None:
    one = np.ones(3, np.int64)
    ids = np.arange(3, dtype=np.int64)
    lab = np.array([1, 0, -1], np.int8)

    def make(**kw: object) -> PredictionSet:
        args: dict[str, object] = {
            "steps": one,
            "node_ids": ids,
            "labels": lab,
            "scores": np.array([0.1, 0.5, 0.9]),
        }
        args.update(kw)
        return PredictionSet("m", 0, "F", "TX", kw.pop("score_type", "probability"), **args)  # type: ignore[arg-type]

    with pytest.raises(IntegrityError, match="empty"):
        make(steps=one[:0], node_ids=ids[:0], labels=lab[:0], scores=np.zeros(0))
    with pytest.raises(IntegrityError, match="different lengths"):
        make(scores=np.zeros(2))
    with pytest.raises(IntegrityError, match="non-finite"):
        make(scores=np.array([0.1, np.nan, 0.2]))
    with pytest.raises(IntegrityError, match="invalid labels"):
        make(labels=np.array([1, 0, 5], np.int8))
    with pytest.raises(IntegrityError, match="outside"):
        make(scores=np.array([0.1, 1.5, 0.2]))
    with pytest.raises(IntegrityError, match="duplicate"):
        make(node_ids=np.array([0, 0, 1], np.int64))
    logit = PredictionSet("m", 0, "F", "TX", "logit", one, ids, lab, np.array([0.0, 2.0, -2.0]))
    np.testing.assert_allclose(logit.probabilities(), 1 / (1 + np.exp(-np.array([0.0, 2.0, -2.0]))))
    assert make().key_set() == {(1, 0), (1, 1), (1, 2)}


# ---------------------------------------------------------------- networks
def test_mlp_forward_backward_and_shapes() -> None:
    torch.manual_seed(0)
    net = build_network("mlp", 5, 8, dropout=0.0)
    x = torch.randn(7, 5)
    out = net(x)
    assert out.shape == (7,)
    assert torch.equal(out, net(x, torch.tensor([[0], [1]])))  # MLP ignores edges
    out.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    with pytest.raises(ValueError, match="unknown neural baseline"):
        build_network("gat", 5, 8)


def test_graphsage_mean_aggregation_matches_formula() -> None:
    from elliptic_gnn.graphs.representations import undirected_view

    torch.manual_seed(1)
    net = build_network("sage", 3, 4, dropout=0.0)
    layer = net.layers[0]
    h = torch.randn(4, 4)
    directed = np.array([[0, 1], [1, 2]], dtype=np.int64)  # 0 -> 1 -> 2, node 3 isolated
    ei = torch.from_numpy(undirected_view(directed))
    out = layer(h, ei)
    mean_nb = torch.stack([h[1], (h[0] + h[2]) / 2, h[1], torch.zeros(4)])
    expected = layer.lin_l(mean_nb) + layer.lin_r(h)
    torch.testing.assert_close(out, expected)
    assert torch.isfinite(out[3]).all()


def test_dirsage_orientation_reversal_and_isolated_nodes() -> None:
    h = torch.tensor([[1.0, 0.0], [0.0, 1.0], [2.0, 2.0], [5.0, 5.0]])
    ei = torch.tensor([[0, 1], [1, 2]])  # a=0 -> b=1 -> c=2; node 3 isolated
    m_in, m_out = DirSAGEConv.neighbour_means(h, ei)
    torch.testing.assert_close(m_in, torch.stack([torch.zeros(2), h[0], h[1], torch.zeros(2)]))
    torch.testing.assert_close(m_out, torch.stack([h[1], h[2], torch.zeros(2), torch.zeros(2)]))
    r_in, r_out = DirSAGEConv.neighbour_means(h, ei.flip(0))  # reversing all edges swaps the two channels
    torch.testing.assert_close(r_in, m_out)
    torch.testing.assert_close(r_out, m_in)
    conv = DirSAGEConv(2, 3)
    out = conv(h, ei)
    torch.testing.assert_close(out[3], conv.lin_self(h[3]))  # empty neighbourhoods contribute zero, no NaN
    # mean (not sum): two in-neighbours average
    m2, _ = DirSAGEConv.neighbour_means(h, torch.tensor([[0, 2], [1, 1]]))
    torch.testing.assert_close(m2[1], (h[0] + h[2]) / 2)
    assert conv.lin_in.bias is None and conv.lin_out.bias is None and conv.lin_self.bias is not None


@pytest.mark.parametrize(
    ("kind", "per_layer"),
    [("mlp", lambda d: d * d + d), ("sage", lambda d: 2 * d * d + d), ("dirsage", lambda d: 3 * d * d + d)],
)
def test_parameter_accounting(kind: str, per_layer: object) -> None:
    d_in, d = 21, 64
    c = count_parameters(build_network(kind, d_in, d))
    assert c["message_passing_layers"] == 2 * per_layer(d)  # type: ignore[operator]
    assert c["total"] == c["message_passing_layers"] + (d_in * d + d) + (d + 1)
    assert count_parameters(nn.Linear(2, 2)) == {"total": 6, "message_passing_layers": 0}


def test_describe_model() -> None:
    for m in ("rf", "xgb", "mlp", "sage", "dirsage"):
        info = describe_model(m)
        assert info["model_id"] == m
    assert describe_model("dirsage")["trainable_parameters"]["TX_d64"]["message_passing_layers"] == 2 * (
        3 * 64 * 64 + 64
    )


# ---------------------------------------------------------------- engine
def test_device_resolution_has_no_silent_fallback(monkeypatch: pytest.MonkeyPatch, fold: FoldData) -> None:
    assert resolve_device("cpu").type == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(TrainingFailureError, match="no silent CPU fallback"):
        resolve_device("cuda")
    m = make_baseline(
        config_for(
            "mlp", in_dim=fold.in_dim, hidden_dim=8, training=NeuralTraining(device="cuda", max_epochs=1)
        )
    )
    with pytest.raises(TrainingFailureError):
        m.fit(fold)
    x = make_baseline(config_for("xgb", device="cuda", n_estimators=5))
    with pytest.raises(TrainingFailureError, match="XGBoost device 'cuda'"):
        x.fit(fold)


def test_pos_weight_from_labelled_training_nodes_only() -> None:
    s = snap(labels=np.array([1, 0, -1], np.int8))
    s2 = snap(2, labels=np.array([0, 0, -1], np.int8))
    pw, n_pos, n_neg = compute_pos_weight((s, s2))
    assert (pw, n_pos, n_neg) == (3.0, 1, 3)
    with pytest.raises(IntegrityError, match="both classes"):
        compute_pos_weight((s2,))
    with pytest.raises(IntegrityError):
        compute_pos_weight(())


def test_disjoint_union_batching(fold: FoldData) -> None:
    snaps = fold.split("train")
    batches = list(iter_batches(snaps, 4, "directed", torch.device("cpu")))
    assert [b.steps for b in batches] == [[1, 2, 3, 4], [5, 6]]
    b = batches[0]
    assert b.x.shape[0] == sum(s.n_nodes for s in snaps[:4])
    assert torch.equal(b.snapshot_of_node[b.edge_index[0]], b.snapshot_of_node[b.edge_index[1]])
    assert b.edge_index.shape[1] == sum(s.edge_index.shape[1] for s in snaps[:4])
    und = next(iter_batches(snaps, 1, "undirected", torch.device("cpu")))
    assert und.edge_index.shape[1] == snaps[0].undirected_edge_index().shape[1]
    none = next(iter_batches(snaps, 2, "none", torch.device("cpu")))
    assert none.edge_index.shape == (2, 0)
    logits = predict_logits(
        build_network("dirsage", fold.in_dim, 8), fold.split("val"), "directed", torch.device("cpu"), 2
    )
    assert [z.size for z in logits] == [s.n_nodes for s in fold.split("val")]


def test_loss_is_node_level_mean_independent_of_grouping(fold: FoldData) -> None:
    torch.manual_seed(3)
    base = build_network("sage", fold.in_dim, 8, dropout=0.0)
    train = fold.split("train")
    pw, n_pos, n_neg = compute_pos_weight(train)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw), reduction="sum")
    expected = 0.0
    with torch.no_grad():
        for s in train:  # forward per snapshot (no cross-snapshot edges, so identical to the union forward)
            z = base(torch.from_numpy(s.x), torch.from_numpy(s.undirected_edge_index()))
            m = torch.from_numpy(s.labels >= 0)
            expected += float(loss_fn(z[m], torch.from_numpy(s.labels[s.labels >= 0]).float()))
    expected /= n_pos + n_neg
    nets, results = [], []
    for group in (1, 4, 6):
        net = copy.deepcopy(base)
        cfg = NeuralTraining(lr=1e-3, weight_decay=0.0, max_epochs=1, patience=1, batch_snapshots=group)
        results.append(train_network(net, train, fold.split("val"), cfg, "undirected"))
        nets.append(net)
    for r in results:
        assert r.history[0].train_loss == pytest.approx(expected, rel=1e-5)
        assert r.n_train_labeled == n_pos + n_neg
    for p1, p2 in zip(nets[0].parameters(), nets[2].parameters(), strict=True):
        torch.testing.assert_close(p1, p2, rtol=1e-4, atol=1e-6)


def test_unknown_nodes_never_enter_the_loss(fold: FoldData) -> None:
    def change_unknown(s: SnapshotData) -> SnapshotData:
        x = s.x.copy()
        x[s.labels < 0] += 100.0
        return replace(s, x=x)

    mutated = replace(fold, snapshots=tuple(change_unknown(s) for s in fold.snapshots))
    a = make_baseline(config_for("mlp", in_dim=fold.in_dim, hidden_dim=8, training=FAST))
    b = make_baseline(config_for("mlp", in_dim=fold.in_dim, hidden_dim=8, training=FAST))
    a.fit(fold)
    b.fit(mutated)
    assert a.fit_info["history"] == b.fit_info["history"]


def test_early_stopping_ties_and_restoration(monkeypatch: pytest.MonkeyPatch, fold: FoldData) -> None:
    seq = iter([0.5, 0.6, 0.6, 0.55, 0.59, 0.9])
    snapshots: list[dict[str, torch.Tensor]] = []

    def fake_ap(net: nn.Module, *a: object) -> float:
        snapshots.append({k: v.clone() for k, v in net.state_dict().items()})
        return next(seq)

    monkeypatch.setattr(engine, "_val_ap", fake_ap)
    net = build_network("mlp", fold.in_dim, 8)
    r = train_network(
        net, fold.split("train"), fold.split("val"), NeuralTraining(max_epochs=10, patience=3), "none"
    )
    assert (r.best_epoch, r.epochs_run, r.stopped_early, r.best_val_ap) == (2, 5, True, 0.6)
    for k, v in net.state_dict().items():
        torch.testing.assert_close(
            v, snapshots[1][k]
        )  # weights of the selected (earliest best) epoch restored
    seq2 = iter([0.5, 0.6, 0.64])
    monkeypatch.setattr(engine, "_val_ap", lambda *a: next(seq2))
    r2 = train_network(
        build_network("mlp", fold.in_dim, 8),
        fold.split("train"),
        fold.split("val"),
        NeuralTraining(max_epochs=3, patience=5, min_delta=0.15),
        "none",
    )
    assert r2.best_epoch == 1 and not r2.stopped_early


def test_training_failures(fold: FoldData) -> None:
    net = build_network("mlp", fold.in_dim, 8)
    with torch.no_grad():
        net.inp.weight.fill_(float("nan"))
    with pytest.raises(TrainingFailureError, match="non-finite loss"):
        train_network(net, fold.split("train"), fold.split("val"), NeuralTraining(max_epochs=2), "none")
    one_class = tuple(
        replace(s, labels=np.where(s.labels == 1, 0, s.labels).astype(np.int8)) for s in fold.split("val")
    )
    with pytest.raises(TrainingFailureError, match="validation AP undefined"):
        train_network(
            build_network("mlp", fold.in_dim, 8),
            fold.split("train"),
            one_class,
            NeuralTraining(max_epochs=2),
            "none",
        )
    m = make_baseline(config_for("mlp", in_dim=fold.in_dim + 1, training=FAST))
    with pytest.raises(IntegrityError, match="feature dimension"):
        m.fit(fold)


# ---------------------------------------------------------------- tabular baselines
def test_random_forest(fold: FoldData) -> None:
    rf = RFBaseline(RFConfig(n_estimators=20, n_jobs=1, class_weight="balanced_subsample"))
    assert rf.complexity()["fitted"] is False
    with pytest.raises(IntegrityError, match="not fitted"):
        rf.predict(fold, "val")
    info = rf.fit(fold)
    assert info["fit_population"] == fold.labeled_xy("train")[1].size and info["sample_weights"] is None
    p = rf.predict(fold, "val")
    assert p.score_type == "probability" and p.node_ids.size == sum(s.n_nodes for s in fold.split("val"))
    assert rf.complexity()["n_estimators"] == 20
    assert rf.model is not None
    np.testing.assert_allclose(
        p.scores[: fold.split("val")[0].n_nodes],
        rf.model.predict_proba(fold.split("val")[0].x)[:, list(rf.model.classes_).index(1)],
    )


def test_xgboost_and_imbalance_policy(fold: FoldData) -> None:
    x = XGBBaseline(
        XGBConfig(n_estimators=30, early_stopping_rounds=5, n_jobs=1, scale_pos_weight_policy="neg_pos_ratio")
    )
    assert x.complexity()["fitted"] is False
    with pytest.raises(IntegrityError, match="not fitted"):
        x.predict(fold, "val")
    info = x.fit(fold)
    assert info["scale_pos_weight"] == pytest.approx(info["n_neg"] / info["n_pos"])
    assert x.complexity()["trees_used"] == info["best_iteration"] + 1
    assert x.predict(fold, "val").scores.min() >= 0
    plain = XGBBaseline(XGBConfig(n_estimators=5, n_jobs=1)).fit(fold)
    assert plain["scale_pos_weight"] == 1.0


def test_xgboost_cuda_fallback_is_refused(monkeypatch: pytest.MonkeyPatch, fold: FoldData) -> None:
    """XGBoost switches CUDA -> CPU with only a warning; the baseline reads the booster device and fails."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(bl, "booster_device", lambda model: "cpu")
    x = XGBBaseline(XGBConfig(n_estimators=5, n_jobs=1, device="cuda"))
    with pytest.raises(TrainingFailureError, match="fell back from CUDA"):
        x.fit(fold)
    assert x.model is None
    cpu = XGBBaseline(XGBConfig(n_estimators=5, n_jobs=1))
    monkeypatch.undo()
    assert cpu.fit(fold)["device_actual"] == "cpu"


def test_label_and_class_column_guards() -> None:
    with pytest.raises(IntegrityError, match="unknown labels"):
        bl._check_fit_labels(np.array([1, 0, -1], np.int8))
    with pytest.raises(IntegrityError, match="both classes"):
        bl._check_fit_labels(np.array([0, 0], np.int8))
    assert bl._positive_column(np.array([0, 1])) == 1
    assert bl._positive_column(np.array([1, 0])) == 0
    with pytest.raises(IntegrityError, match="positive class"):
        bl._positive_column(np.array([0, 2]))


def test_neural_baselines_fit_and_predict(fold: FoldData) -> None:
    for kind in ("mlp", "sage", "dirsage"):
        m = make_baseline(config_for(kind, in_dim=fold.in_dim, hidden_dim=8, training=FAST))
        assert isinstance(m, NeuralBaseline)
        info = m.fit(fold)
        assert 1 <= info["best_epoch"] <= info["epochs_run"] <= FAST.max_epochs
        p = m.predict(fold, "val")
        assert p.meta["graph"] == m.net.graph and ((p.scores >= 0) & (p.scores <= 1)).all()
        assert (
            m.complexity()["graph_input"]
            == {"mlp": "none", "sage": "undirected", "dirsage": "directed"}[kind]
        )


# ---------------------------------------------------------------- authorisation
def test_real_data_fit_and_inference_are_denied(fold: FoldData) -> None:
    dev = dev_fold(fold)
    # Phase 6A (D-76): adapter validation added; it grants no model execution (checked below and by R5)
    assert frozenset({"synthetic_test", "adapter_validation"}) == AUTHORIZED_REQUESTS
    for req in ("real_fit", "real_inference", "hpo", "pilot", "main_experiment", "final_test"):
        with pytest.raises(TrainingNotAuthorizedError):
            assert_authorized(req)  # type: ignore[arg-type]
    assert_fold_allowed(fold)
    rf = RFBaseline(RFConfig(n_estimators=5, n_jobs=1))
    models = [
        rf,
        XGBBaseline(XGBConfig(n_estimators=5, n_jobs=1)),
        make_baseline(config_for("dirsage", in_dim=fold.in_dim, hidden_dim=8, training=FAST)),
    ]
    for m in models:
        with pytest.raises(TrainingNotAuthorizedError, match="real_fit"):
            m.fit(dev)
    rf.fit(fold)
    with pytest.raises(TrainingNotAuthorizedError, match="real_inference"):
        rf.predict(dev, "val")


# ---------------------------------------------------------------- checkpoints
@pytest.mark.parametrize("model_id", ["rf", "xgb", "mlp", "dirsage"])
def test_checkpoint_round_trip(tmp_path: Path, fold: FoldData, model_id: str) -> None:
    cfgs = {
        "rf": config_for("rf", n_estimators=10, n_jobs=1),
        "xgb": config_for("xgb", n_estimators=10, early_stopping_rounds=5, n_jobs=1),
        "mlp": config_for("mlp", in_dim=fold.in_dim, hidden_dim=8, training=FAST),
        "dirsage": config_for("dirsage", in_dim=fold.in_dim, hidden_dim=8, training=FAST),
    }
    m = make_baseline(cfgs[model_id])
    m.fit(fold)
    meta = save_checkpoint(
        m, tmp_path, "ck", feature_set="TX", fold="SYN", synthetic=True, preprocessing_hash="none"
    )
    expected = {
        "model_id": model_id,
        "feature_set": "TX",
        "fold": "SYN",
        "config_hash": m.config.config_hash(),
    }
    loaded, md = load_checkpoint(meta, expected=expected)
    assert md.fit_status == "fitted" and md.synthetic
    np.testing.assert_allclose(loaded.predict(fold, "val").scores, m.predict(fold, "val").scores, atol=1e-7)
    with pytest.raises(FileExistsError):
        save_checkpoint(
            m, tmp_path, "ck", feature_set="TX", fold="SYN", synthetic=True, preprocessing_hash="none"
        )
    for key, wrong in (
        ("fold", "F1"),
        ("feature_set", "FULL"),
        ("model_id", "sage"),
        ("config_hash", "0" * 64),
    ):
        with pytest.raises(CheckpointMismatchError, match=key):
            load_checkpoint(meta, expected={**expected, key: wrong})
    art = tmp_path / md.artifact_file
    art.write_bytes(art.read_bytes() + b"x")
    with pytest.raises(CheckpointMismatchError, match="hash mismatch"):
        load_checkpoint(meta, expected=expected)


def test_checkpoint_architecture_and_config_checks(tmp_path: Path, fold: FoldData) -> None:
    m = make_baseline(config_for("mlp", in_dim=fold.in_dim, hidden_dim=8, training=FAST))
    meta_path = save_checkpoint(
        m, tmp_path, "ck", feature_set="TX", fold="SYN", synthetic=True, preprocessing_hash="none"
    )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["config"]["hidden_dim"] = 16  # config edited without its hash
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(CheckpointMismatchError, match="does not match its hash"):
        load_checkpoint(meta_path, expected={})
    other = MLPConfig(**meta["config"])
    meta["config_hash"] = other.config_hash()  # consistent metadata, but the weights have another shape
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(CheckpointMismatchError, match="does not fit the architecture"):
        load_checkpoint(meta_path, expected={})
    for unfitted in (RFBaseline(RFConfig()), XGBBaseline(XGBConfig())):
        with pytest.raises(IntegrityError, match="not fitted"):
            save_checkpoint(
                unfitted,
                tmp_path,
                "u",
                feature_set="TX",
                fold="SYN",
                synthetic=True,
                preprocessing_hash="none",
            )


def test_baseline_net_graph_attribute() -> None:
    assert [BaselineNet(k, 3, 4, 2, 0.1).graph for k in ("mlp", "sage", "dirsage")] == [
        "none",
        "undirected",
        "directed",
    ]
