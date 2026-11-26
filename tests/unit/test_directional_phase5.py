"""Phase 5 directional layers, models, proxies, diagnostics, adapter and checkpoints (synthetic data only)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from elliptic_gnn.errors import IntegrityError, TestAccessDenied
from elliptic_gnn.graphs.permutation import permutation_hash, sp_permutation
from elliptic_gnn.models import adapter as ad
from elliptic_gnn.models.baselines import make_baseline
from elliptic_gnn.models.config import (
    DIRECTIONAL_IDS,
    MODEL_ALIASES,
    DirectionalConfig,
    NeuralTraining,
    canonical_model_id,
    config_for,
)
from elliptic_gnn.models.data import SnapshotData, edge_index_sha256, make_synthetic_fold
from elliptic_gnn.models.describe import describe_model, parameter_table
from elliptic_gnn.models.gnn.diagnostics import GateDiagnostics, gate_entropy
from elliptic_gnn.models.gnn.directional import (
    DirectionalLayer,
    DirectionalNet,
    GateInputError,
    availability_mask,
    masked_softmax,
    parameter_breakdown,
)
from elliptic_gnn.models.gnn.selfcheck import FIXTURES, architecture_math_checks, brute_force_means
from elliptic_gnn.models.proposed import DirectionalModel
from elliptic_gnn.models.proxy_inputs import attach_proxies, perturb_fold, sp_shuffle, with_active_graph
from elliptic_gnn.training.architecture_sentinels import architecture_sentinels, synthetic_proxy_fold
from elliptic_gnn.training.authorization import TrainingNotAuthorizedError
from elliptic_gnn.training.checkpoints import CheckpointMismatchError, load_checkpoint, save_checkpoint
from elliptic_gnn.training.engine import iter_batches

TR = NeuralTraining(lr=1e-2, max_epochs=8, patience=8, batch_snapshots=2)


def _model(mid: str, fold: object, **kw: object) -> DirectionalModel:
    cfg = config_for(mid, in_dim=21, feature_set="TX", hidden_dim=8, training=TR, **kw)  # type: ignore[arg-type]
    m = make_baseline(cfg)
    assert isinstance(m, DirectionalModel)
    return m


@pytest.fixture(scope="module")
def pfold():  # type: ignore[no-untyped-def]
    return synthetic_proxy_fold(seed=3)


# ---------------------------------------------------------------- masked softmax
@pytest.mark.parametrize(
    ("mask", "expected_zero"),
    [([1, 1, 1], []), ([1, 1, 0], [2]), ([1, 0, 1], [1]), ([1, 0, 0], [1, 2])],
)
def test_masked_softmax_patterns(mask: list[int], expected_zero: list[int]) -> None:
    m = torch.tensor([mask], dtype=torch.bool)
    logits = torch.tensor([[0.5, 2.0, -1.0]], requires_grad=True)
    a = masked_softmax(logits, m)
    a[0, 0].backward()
    assert logits.grad is not None
    assert abs(float(a.sum()) - 1.0) < 1e-6 and bool((a >= 0).all())
    for c in expected_zero:
        assert float(a[0, c]) == 0.0 and float(logits.grad[0, c]) == 0.0
    if mask == [1, 0, 0]:
        assert a.tolist() == [[1.0, 0.0, 0.0]]
    assert torch.allclose(a[m], torch.softmax(logits.detach()[m], 0))


def test_masked_softmax_invalid_and_extreme() -> None:
    with pytest.raises(GateInputError, match="all-masked"):
        masked_softmax(torch.zeros(2, 3), torch.tensor([[True, False, False], [False, False, False]]))
    with pytest.raises(GateInputError, match="non-finite"):
        masked_softmax(torch.tensor([[float("nan"), 0, 0]]), torch.ones(1, 3, dtype=torch.bool))
    with pytest.raises(GateInputError, match="non-finite"):
        masked_softmax(torch.tensor([[float("-inf"), 0, 0]]), torch.ones(1, 3, dtype=torch.bool))
    with pytest.raises(GateInputError, match="shape"):
        masked_softmax(torch.zeros(2, 3), torch.ones(2, 2, dtype=torch.bool))
    x = torch.tensor([[3e38, -3e38, 0.0], [1e4, -1e4, 5.0]], requires_grad=True)
    a = masked_softmax(x, torch.tensor([[True, True, True], [True, True, False]]))
    (a[:, 1] + a[:, 0]).sum().backward()
    assert x.grad is not None and bool(torch.isfinite(a).all()) and bool(torch.isfinite(x.grad).all())
    assert a[1, 2] == 0.0
    # unchecked mode still masks exactly
    b = masked_softmax(torch.zeros(1, 3), torch.tensor([[True, False, True]]), check=False)
    assert b.tolist() == [[0.5, 0.0, 0.5]]


@pytest.mark.gpu
def test_masked_softmax_cuda() -> None:
    m = torch.tensor([[True, False, True], [True, False, False]], device="cuda")
    logits = torch.randn(2, 3, device="cuda", requires_grad=True)
    a = masked_softmax(logits, m)
    a.sum().backward()
    assert logits.grad is not None and bool(torch.isfinite(logits.grad).all())
    assert a[1].tolist() == [1.0, 0.0, 0.0] and float(a[0, 1]) == 0.0


# ---------------------------------------------------------------- layers and networks
@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_directional_means_and_masks_match_brute_force(name: str) -> None:
    n, edges = FIXTURES[name]
    ei = torch.tensor(edges, dtype=torch.long).T if edges else torch.zeros(2, 0, dtype=torch.long)
    h = np.random.default_rng(1).normal(size=(n, 2))
    lay = DirectionalLayer(2, 2, "uniform").double()
    z = lay.channels(torch.tensor(h), ei)
    r_in, r_out = brute_force_means(h, n, edges)
    assert np.allclose(z[:, 1].detach().numpy(), r_in @ lay.lin_in.weight.detach().numpy().T)
    assert np.allclose(z[:, 2].detach().numpy(), r_out @ lay.lin_out.weight.detach().numpy().T)
    mask = availability_mask(ei, n)
    assert mask[:, 0].all()
    assert mask[:, 1].tolist() == [any(w == v for _, w in edges) for v in range(n)]
    assert mask[:, 2].tolist() == [any(u == v for u, _ in edges) for v in range(n)]
    out, alpha = lay(torch.tensor(h), ei, mask)
    assert alpha is not None and torch.isfinite(out).all()
    assert torch.allclose(alpha.sum(1), torch.ones(n, dtype=torch.float64))


def test_layer_construction_and_errors() -> None:
    with pytest.raises(ValueError, match="unknown fusion"):
        DirectionalLayer(2, 2, "max")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="only defined for the gate"):
        DirectionalLayer(2, 2, "uniform", gate_proxy_dim=4)
    lay = DirectionalLayer(2, 3, "gate", gate_proxy_dim=4)
    ei = torch.tensor([[0], [1]])
    with pytest.raises(GateInputError, match="proxy matrix"):
        lay(torch.zeros(2, 2), ei, availability_mask(ei, 2), None)
    with pytest.raises(IntegrityError, match="no gate"):
        DirectionalLayer(2, 2, "sum").gate_logits(torch.zeros(1, 3, 2), None)
    s, alpha = DirectionalLayer(2, 2, "sum")(torch.zeros(2, 2), ei, availability_mask(ei, 2))
    assert alpha is None and s.shape == (2, 2)
    with pytest.raises(ValueError, match="unknown directional variant"):
        DirectionalNet("gat", 3, 4)
    net = DirectionalNet("ra_dirsage", 3, 4)
    with pytest.raises(GateInputError):
        net(torch.zeros(2, 3), ei)
    with pytest.raises(GateInputError):
        net(torch.zeros(2, 3), ei, torch.zeros(2, 3))


def test_default_forward_returns_logits_only_and_gates_on_request() -> None:
    torch.manual_seed(0)
    net = DirectionalNet("dirsage_g", 3, 4).eval()
    ei = torch.tensor([[0, 1], [1, 2]])
    out = net(torch.randn(4, 3), ei)
    assert isinstance(out, torch.Tensor) and out.shape == (4,)
    _, trace = net(torch.randn(4, 3), ei, return_gates=True)  # type: ignore[misc]
    assert len(trace.alphas) == 2 and trace.mask.shape == (4, 3) and not trace.alphas[0].requires_grad
    assert trace.alphas[0][3].tolist() == [1.0, 0.0, 0.0]  # isolated node 3


def test_math_checks_all_pass() -> None:
    res = architecture_math_checks(include_cuda=False)
    failed = {k: v for k, v in res.items() if not v["passed"]}
    assert not failed, failed
    assert len(res) == 12  # 13 with the CUDA masked-softmax check


def test_backward_finite_gradients_every_variant() -> None:
    fold = synthetic_proxy_fold(seed=5)
    b = next(iter_batches(fold.split("train"), 6, "directed", torch.device("cpu"), with_proxies=True))
    for mid in DIRECTIONAL_IDS:
        torch.manual_seed(1)
        net = DirectionalNet(mid, 21, 8)
        out = net(b.x, b.edge_index, b.proxies)
        assert isinstance(out, torch.Tensor)
        out.sum().backward()
        grads = [p.grad for p in net.parameters()]
        assert all(g is not None and bool(torch.isfinite(g).all()) for g in grads), mid


# ---------------------------------------------------------------- configuration and accounting
def test_directional_config_validation() -> None:
    c = config_for("ra-dirsage", in_dim=21)
    assert isinstance(c, DirectionalConfig) and c.model_id == "ra_dirsage" and c.uses_proxies
    assert canonical_model_id("sp-dirsage") == "sp_dirsage" and set(MODEL_ALIASES.values()) == set(
        DIRECTIONAL_IDS
    )
    assert config_for("dirsage_g", in_dim=93, feature_set="LOCAL").proxy_mode == "none"
    assert config_for("ri_dirsage_g", in_dim=165, feature_set="FULL").proxy_mode == "input_aligned"
    for bad in (
        {"in_dim": 25},  # RI's 21 + 4 is not the base dimension
        {"in_dim": 21, "proxy_mode": "gate_aligned"},
        {"in_dim": 21, "fusion": "sum"},
        {"in_dim": 21, "feature_set": "ALL"},
        {"in_dim": 21, "num_layers": 3},
    ):
        with pytest.raises(ValidationError):
            config_for("ri_dirsage_g", **bad)
    a, b = config_for("ra_dirsage", in_dim=21), config_for("sp_dirsage", in_dim=21)
    assert a.config_hash() != b.config_hash()


def test_parameter_accounting() -> None:
    t = parameter_table("TX", 64)
    assert t["dirsage"]["total"] == 26_177 == t["dirsage_uniform"]["total"]
    assert t["dirsage_g"]["total"] == 27_335 and t["dirsage_g"]["gates"] == 2 * 579
    assert t["ra_dirsage"]["total"] - t["dirsage_g"]["total"] == 24 == 2 * 4 * 3
    assert t["sp_dirsage"] == t["ra_dirsage"]
    assert t["ri_dirsage_g"]["total"] - t["dirsage_g"]["total"] == 4 * 64
    assert t["ri_dirsage_g"]["message_passing_layers"] == t["dirsage_g"]["message_passing_layers"]
    b = parameter_breakdown(DirectionalNet("ra_dirsage", 21, 64))
    assert (
        b["layer1_transforms"] == 3 * 64 * 64
        and b["layer1_bias"] == 64
        and b["layer1_gate"] == 3 * (3 * 64 + 4) + 3
    )
    assert b["total"] == 27_359
    d = describe_model("ri-dirsage-g")
    assert d["proxy_route"] == "input" and d["trainable_parameters"]["TX_d64"]["total"] == 27_591
    assert "E-UNI" in describe_model("dirsage_uniform")["status"]  # Phase 6A: D-69 approved (265-run budget)
    assert describe_model("mlp")["model_id"] == "mlp"


# ---------------------------------------------------------------- data contract and proxies
def test_snapshot_proxy_contract(pfold) -> None:  # type: ignore[no-untyped-def]
    s = pfold.split("val")[0]
    with pytest.raises(IntegrityError, match="active edge index"):
        replace(s, edge_index=s.edge_index[:, 1:].copy())
    with pytest.raises(IntegrityError, match="finite"):
        replace(s, proxies=s.proxies[:, :3])
    with pytest.raises(IntegrityError, match="without proxies"):
        replace(s, proxies=None)
    with pytest.raises(IntegrityError, match="every snapshot"):
        replace(pfold, snapshots=(replace(s, proxies=None, proxy_source_sha256=None), *pfold.snapshots[1:]))
    with pytest.raises(IntegrityError, match="proxy scaler they were"):
        replace(pfold, proxy_scaler=None)
    with pytest.raises(IntegrityError, match="another fold"):
        replace(pfold, fold="F1")
    assert edge_index_sha256(s.edge_index) == s.proxy_source_sha256
    assert pfold.has_proxies and pfold.proxy_scaler_hash
    assert not make_synthetic_fold().has_proxies and make_synthetic_fold().proxy_scaler_hash is None


def test_attach_and_active_graph(pfold) -> None:  # type: ignore[no-untyped-def]
    again = attach_proxies(
        replace(
            pfold,
            proxy_scaler=None,
            snapshots=tuple(replace(s, proxies=None, proxy_source_sha256=None) for s in pfold.snapshots),
        )
    )
    assert again.proxy_scaler_hash == pfold.proxy_scaler_hash
    reused = attach_proxies(again, scaler=pfold.proxy_scaler)
    assert reused.proxy_scaler is pfold.proxy_scaler
    s = pfold.split("val")[0]
    plain = replace(s, proxies=None, proxy_source_sha256=None)
    assert with_active_graph(plain, s.edge_index[:, :2], None).proxies is None
    with pytest.raises(IntegrityError, match="training-fitted"):
        with_active_graph(s, s.edge_index[:, :2], None)
    val_only = tuple(replace(v, proxies=None, proxy_source_sha256=None) for v in pfold.split("val"))
    with pytest.raises(IntegrityError, match="without training"):
        attach_proxies(replace(pfold, snapshots=val_only, proxy_scaler=None))
    with pytest.raises(IntegrityError, match="needs proxies"):
        sp_shuffle((plain,), 42)


def test_perturbation_integration(pfold) -> None:  # type: ignore[no-untyped-def]
    for ptype in ("P1", "P2"):
        pf = perturb_fold(pfold, ptype, 0.5, 101)  # type: ignore[arg-type]
        assert pf.fold.proxy_scaler_hash == pfold.proxy_scaler_hash  # never refitted
        for a, b in zip(pfold.snapshots, pf.fold.snapshots, strict=True):
            assert np.array_equal(a.tx_ids, b.tx_ids) and np.array_equal(a.x, b.x)
            assert np.array_equal(a.labels, b.labels)
            if a.split == "train":
                assert np.array_equal(a.edge_index, b.edge_index) and np.array_equal(a.proxies, b.proxies)
            else:
                assert b.proxy_source_sha256 == edge_index_sha256(b.edge_index) == pf.edge_sha256[b.step]
                assert not np.array_equal(a.edge_index, b.edge_index)
                if ptype == "P2":  # exact directed degree preservation
                    assert np.array_equal(a.proxies[:, :2], b.proxies[:, :2])
        assert pf.realised_ratio and all(0 <= v <= 1 for v in pf.realised_ratio.values())
    p1 = perturb_fold(pfold, "P1", 0.5, 101, steps=(pfold.snapshots[0].step,))
    assert set(p1.edge_sha256) == {pfold.snapshots[0].step}
    # masks recomputed by the network on the active graph
    s, t = pfold.split("val")[0], perturb_fold(pfold, "P1", 0.9, 303).fold.split("val")[0]
    m0 = availability_mask(torch.from_numpy(s.edge_index), s.n_nodes)
    m1 = availability_mask(torch.from_numpy(t.edge_index), t.n_nodes)
    assert m1.sum() < m0.sum()


def test_sp_shuffle_policy(pfold) -> None:  # type: ignore[no-untyped-def]
    snaps, hashes = sp_shuffle(pfold.split("val"), 123)
    for a, b in zip(pfold.split("val"), snaps, strict=True):
        perm, _ = sp_permutation(123, a.step, a.n_nodes)
        assert np.array_equal(b.proxies, a.proxies[perm]) and hashes[a.step] == permutation_hash(perm)
        assert np.array_equal(a.edge_index, b.edge_index) and b.proxy_source_sha256 == a.proxy_source_sha256
    pert = perturb_fold(pfold, "P2", 0.25, 202)
    _, hp = sp_shuffle(pert.fold.split("val"), 123)
    assert hp == hashes  # same permutation on clean and perturbed graphs


# ---------------------------------------------------------------- models
def test_model_fit_predict_and_gates(pfold) -> None:  # type: ignore[no-untyped-def]
    for mid in DIRECTIONAL_IDS:
        m = _model(mid, pfold)
        info = m.fit(pfold)
        p = m.predict(pfold, "val")
        assert info["best_epoch"] >= 1 and p.meta["proxy_mode"] == m.config.proxy_mode
        assert p.meta["proxy_scaler_hash"] == pfold.proxy_scaler_hash
        cx = m.complexity()
        assert cx["parameter_breakdown"]["total"] == cx["total"]
        assert cx["network_input_dim"] == 21 + (4 if mid == "ri_dirsage_g" else 0)
        d = m.gate_diagnostics(pfold, "val")
        assert d.validate()["passed"] and d.alphas.shape[0] == 2
        assert np.array_equal(d.node_ids, p.node_ids) and np.array_equal(d.steps, p.steps)
    sp = _model("sp_dirsage", pfold)
    sp.fit(pfold)
    assert set(sp.permutation_hashes) == {s.step for s in pfold.snapshots}


def test_model_refuses_wrong_inputs(pfold) -> None:  # type: ignore[no-untyped-def]
    ra = _model("ra_dirsage", pfold)
    no_proxies = make_synthetic_fold(seed=3, dim=21)
    with pytest.raises(IntegrityError, match="needs proxies"):
        ra.fit(replace(no_proxies, fold="F3"))
    g = _model("dirsage_g", pfold)
    g.fit(replace(no_proxies, fold="F3"))  # Dir-SAGE-G needs no proxies
    local = synthetic_proxy_fold(dim=93, feature_set="LOCAL")
    with pytest.raises(IntegrityError, match="configured for TX"):
        g.predict(local, "val")
    dev = replace(
        pfold,
        provenance="development",
        provenance_id="dev",
        dataset_manifest_sha256="a" * 64,
        graph_artifact_root="artifacts/graphs/x",
    )
    for call in (
        lambda: ra.fit(dev),
        lambda: ra.predict(dev, "val"),
        lambda: ra.gate_diagnostics(dev, "val"),
    ):
        with pytest.raises(TrainingNotAuthorizedError):
            call()


def test_ra_and_sp_share_initialisation(pfold) -> None:  # type: ignore[no-untyped-def]
    ra, sp = _model("ra_dirsage", pfold), _model("sp_dirsage", pfold)
    assert all(
        torch.equal(a, b)
        for a, b in zip(ra.net.state_dict().values(), sp.net.state_dict().values(), strict=True)
    )
    assert not np.allclose(ra.predict(pfold, "val").scores, sp.predict(pfold, "val").scores)


def test_checkpoint_round_trip_and_refusals(tmp_path: Path, pfold) -> None:  # type: ignore[no-untyped-def]
    for mid in ("ra_dirsage", "sp_dirsage", "ri_dirsage_g"):
        m = _model(mid, pfold)
        m.fit(pfold)
        meta = save_checkpoint(
            m,
            tmp_path / mid,
            "m",
            feature_set="TX",
            fold=pfold.fold,
            synthetic=True,
            preprocessing_hash="none",
        )
        exp = {
            "model_id": mid,
            "feature_set": "TX",
            "fold": pfold.fold,
            "config_hash": m.config.config_hash(),
        }
        back, _ = load_checkpoint(meta, expected=exp)
        assert isinstance(back, DirectionalModel)
        assert np.array_equal(back.predict(pfold, "val").scores, m.predict(pfold, "val").scores)
        assert np.array_equal(
            back.gate_diagnostics(pfold, "val").alphas, m.gate_diagnostics(pfold, "val").alphas
        )
    with pytest.raises(CheckpointMismatchError):
        load_checkpoint(meta, expected={"model_id": "ra_dirsage"})
    wrong = make_baseline(config_for("dirsage_g", in_dim=21, hidden_dim=8, training=TR))
    assert isinstance(wrong, DirectionalModel)
    import json

    d = json.loads(meta.read_text(encoding="utf-8"))
    d["config"]["model_id"] = "dirsage_g"
    d["config"]["proxy_mode"] = "none"
    d["config_hash"] = wrong.config.model_copy(update={"hidden_dim": 8}).config_hash()
    bad = tmp_path / "ri_dirsage_g" / "bad.meta.json"
    bad.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(CheckpointMismatchError):
        load_checkpoint(bad, expected={})


# ---------------------------------------------------------------- diagnostics
def test_gate_entropy_and_summary() -> None:
    mask = np.array([[1, 1, 1], [1, 1, 0], [1, 0, 0]], bool)
    alpha = np.array([[1 / 3] * 3, [0.5, 0.5, 0.0], [1.0, 0.0, 0.0]])
    ent = gate_entropy(alpha, mask)
    assert np.allclose(ent, [np.log(3), np.log(2), 0.0])
    d = GateDiagnostics("x", "gate", np.ones(3, np.int64), np.arange(3, dtype=np.int64), mask, alpha[None])
    v, s = d.validate(), d.summary()
    assert v["passed"] and v["isolated_nodes"] == 1
    lay = s["layers"][0]
    assert lay["normalised_entropy_mean_k_ge_2"] == pytest.approx(1.0)
    assert lay["nodes_with_single_available_channel"] == 1
    assert s["availability_patterns"] == {"self_only": 1, "self_in": 1, "self_out": 0, "self_in_out": 1}
    assert lay["mean_weight_by_availability_pattern"]["self_out"] is None
    bad = GateDiagnostics(
        "x",
        "gate",
        np.ones(3, np.int64),
        np.arange(3, dtype=np.int64),
        mask,
        np.array([[[0.2, 0.3, 0.5], [0.5, 0.4, 0.1], [0.9, 0.1, 0.0]]]),
    )
    vb = bad.validate()
    assert (
        not vb["passed"]
        and not vb["masked_channels_exactly_zero"]
        and not vb["isolated_nodes_self_weight_one"]
    )
    with pytest.raises(IntegrityError):
        GateDiagnostics("x", "gate", np.ones(3, np.int64), np.arange(3, dtype=np.int64), mask, alpha)


# ---------------------------------------------------------------- adapter
def _adapter_fold():  # type: ignore[no-untyped-def]
    return attach_proxies(replace(make_synthetic_fold(seed=1, dim=21), fold="F3"))


def test_adapter_builds_and_matches_fixture() -> None:
    f = _adapter_fold()
    exp = ad.ExpectedIdentity(None, f.preprocessing_hash, f.proxy_scaler_hash)
    src = ad.SyntheticArtifactSource(f)
    out = ad.build_fold(src, ad.AdapterRequest("F3", "TX", sp_model_seed=42), exp)
    assert out.synthetic and out.proxy_scaler_hash == f.proxy_scaler_hash
    for a, b in zip(f.snapshots, out.snapshots, strict=True):
        assert np.array_equal(a.proxies, b.proxies) and np.array_equal(a.edge_index, b.edge_index)
    pert = ad.build_fold(
        ad.SyntheticArtifactSource(f), ad.AdapterRequest("F3", "TX", perturbation=("P2", 0.25, 101)), exp
    )
    ref = perturb_fold(f, "P2", 0.25, 101)
    for a, b in zip(ref.fold.snapshots, pert.snapshots, strict=True):
        assert np.array_equal(a.edge_index, b.edge_index) and np.allclose(a.proxies, b.proxies)
    no_proxy = ad.build_fold(
        ad.SyntheticArtifactSource(f), ad.AdapterRequest("F3", "TX", with_proxies=False), exp
    )
    assert not no_proxy.has_proxies
    assert (
        ad.ALLOWED_FEATURE_SETS
        == __import__("elliptic_gnn.graphs.pipeline", fromlist=["x"]).FOLD_FEATURE_SETS
    )


@pytest.mark.parametrize(
    ("tamper", "error"),
    [
        ("test_period", TestAccessDenied),
        ("feature_scaler", IntegrityError),
        ("proxy_scaler", IntegrityError),
        ("node_order", IntegrityError),
        ("proxy_rows", IntegrityError),
        ("proxy_rows_count", IntegrityError),
        ("masks", IntegrityError),
        ("similarity", IntegrityError),
        ("perturbation", IntegrityError),
        ("perturbation_nodes", IntegrityError),
        ("sp_permutation", IntegrityError),
    ],
)
def test_adapter_refuses_tampered_artifacts(tamper: str, error: type[Exception]) -> None:
    f = _adapter_fold()
    exp = ad.ExpectedIdentity(None, f.preprocessing_hash, f.proxy_scaler_hash)
    req = ad.AdapterRequest("F3", "TX", perturbation=("P1", 0.25, 101), sp_model_seed=42)
    with pytest.raises(error):
        ad.build_fold(ad.SyntheticArtifactSource(f, tamper=tamper), req, exp)


def test_adapter_identity_checks() -> None:
    f = _adapter_fold()
    exp = ad.ExpectedIdentity(None, f.preprocessing_hash, f.proxy_scaler_hash)
    src = ad.SyntheticArtifactSource(f)
    with pytest.raises(IntegrityError, match="manifest hash"):
        ad.build_fold(src, ad.AdapterRequest("F3", "TX"), replace(exp, dataset_manifest_sha256="d" * 64))
    with pytest.raises(IntegrityError, match="not built for fold"):
        ad.build_fold(src, ad.AdapterRequest("F1", "LOCAL"), exp)
    with pytest.raises(IntegrityError, match="directed graph only"):
        ad.build_fold(src, ad.AdapterRequest("F3", "TX", graph_representation="undirected"), exp)
    other = attach_proxies(replace(make_synthetic_fold(seed=1, dim=21), fold="F2"))
    with pytest.raises(IntegrityError, match="another fold"):
        ad.build_fold(
            ad.SyntheticArtifactSource(other),
            ad.AdapterRequest("F3", "TX"),
            ad.ExpectedIdentity(None, other.preprocessing_hash, other.proxy_scaler_hash),
        )
    dev = ad.SyntheticArtifactSource(f)
    dev.provenance = "development"
    with pytest.raises(TrainingNotAuthorizedError):
        ad.build_fold(dev, ad.AdapterRequest("F3", "TX"), exp)
    assert dev.accessed == []  # refused before any artifact access
    with pytest.raises(IntegrityError, match="synthetic fold with proxies"):
        ad.SyntheticArtifactSource(make_synthetic_fold())

    class BadRanges(ad.SyntheticArtifactSource):
        def fold_steps(self, fold: str) -> tuple[tuple[int, int], tuple[int, int]]:
            return (1, 6), (8, 9)

    with pytest.raises(IntegrityError, match="contiguous"):
        ad.build_fold(BadRanges(f), ad.AdapterRequest("F3", "TX"), exp)
    s0 = f.snapshots[0]
    assert ad.node_order_sha256(s0.tx_ids) == ad.node_order_sha256(s0.tx_ids.copy())
    assert isinstance(s0, SnapshotData)


def test_architecture_sentinels_all_pass() -> None:
    res = architecture_sentinels()
    assert len(res) == 12
    failed = {k: v for k, v in res.items() if not v["passed"]}
    assert not failed, failed


def test_engine_refuses_missing_proxies_for_proxy_networks() -> None:
    plain = make_synthetic_fold(seed=2, dim=21)
    with pytest.raises(IntegrityError, match="needs proxies"):
        next(iter_batches(plain.split("train"), 2, "directed", torch.device("cpu"), with_proxies=True))
