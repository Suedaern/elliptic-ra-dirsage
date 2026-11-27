"""Amendment v1.0.2 numerical validation policy: tolerance scope, diagnostics, decisions (synthetic only)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from elliptic_gnn.errors import IntegrityError
from elliptic_gnn.experiments import numerical_validation as nv
from elliptic_gnn.experiments.pilot_runner import ROUNDTRIP_ATOL
from elliptic_gnn.models.data import make_synthetic_fold


def test_tolerance_scope_is_narrow() -> None:
    assert nv.STRICT_ATOL == ROUNDTRIP_ATOL == 1e-6
    for m in ("sage", "dirsage", "dirsage_g", "ra_dirsage", "ri_dirsage_g", "sp_dirsage", "dirsage_uniform"):
        assert nv.tolerance_for(m, "cuda") == (1e-5, "cuda-message-passing-1e-5")
        assert nv.tolerance_for(m, "cpu") == (1e-6, "strict-1e-6")
    for m in ("mlp", "rf", "xgb"):
        assert nv.tolerance_for(m, "cuda")[0] == nv.tolerance_for(m, "cpu")[0] == 1e-6


def test_decide_integrity_first() -> None:
    assert nv.decide({"a": True}, 0.0, 1e-5) == "PASS"
    assert nv.decide({"a": True}, 1e-5, 1e-5) == "PASS"
    assert nv.decide({"a": True}, 1.1e-5, 1e-5) == "NUMERICAL_TOLERANCE"
    assert nv.decide({"a": True, "b": False}, 0.0, 1e-5) == "SYSTEMIC"
    assert nv.decide({"b": False}, 1.0, 1e-5) == "SYSTEMIC"


def test_prediction_diagnostics() -> None:
    y = np.array([1, 0, 0, 1, -1, 0, 1, 0], dtype=np.int8)
    s = np.array([0.9, 0.1, 0.45, 0.8, 0.5, 0.2, 0.55, 0.3])
    same = nv.prediction_diagnostics(s, s.copy(), y, {"t": 0.5})
    assert same["exactly_equal"] and same["max_abs_diff"] == 0.0 and same["rows_differing"] == 0
    assert same["ranking"]["rows_with_rank_change"] == 0 and same["ranking"]["top_k_labelled_overlap"] == 1.0
    assert same["thresholds"]["t"]["crossings_all_rows"] == 0 and same["pooled_ap_difference"] == 0.0
    moved = s.copy()
    moved[2] = 0.51  # licit row crosses 0.5 upwards (new false positive)
    moved[6] = 0.49  # illicit row drops below 0.5 (new false negative)
    d = nv.prediction_diagnostics(s, moved, y, {"t": 0.5})
    t = d["thresholds"]["t"]
    assert t["crossings_all_rows"] == 2 and t["crossings_labelled"] == 2
    assert t["confusion_difference"] == {"tn": -1, "fp": 1, "fn": 1, "tp": -1}
    assert d["ranking"]["rows_with_rank_change"] > 0 and d["pooled_ap_difference"] < 0
    assert set(d["abs_diff_quantiles"]) == {"0.5", "0.9", "0.99", "0.999", "1.0"}
    one_class = nv.prediction_diagnostics(s, s, np.zeros(8, dtype=np.int8), {})
    assert one_class["pooled_ap_reference"] is None and one_class["pooled_ap_difference"] is None
    assert one_class["ranking"]["top_k_labelled_overlap"] is None


def test_inputs_sha256_detects_any_input_change() -> None:
    fold = make_synthetic_fold(seed=1)
    other = make_synthetic_fold(seed=2)
    val = fold.split("val")
    assert nv.inputs_sha256(val) == nv.inputs_sha256(fold.split("val"))
    assert nv.inputs_sha256(val) != nv.inputs_sha256(other.split("val"))
    snap = val[0]
    x = snap.x.copy()
    x[0, 0] += 1e-6
    assert nv.inputs_sha256((replace(snap, x=x), *val[1:])) != nv.inputs_sha256(val)
    from elliptic_gnn.models.proxy_inputs import attach_proxies

    assert nv.inputs_sha256(attach_proxies(fold).split("val")) != nv.inputs_sha256(val)


def _cpu_model(tmp_path: Path, model_id: str = "sage") -> tuple[Any, Any, Any, Path, str]:
    from elliptic_gnn.models.baselines import make_baseline
    from elliptic_gnn.models.config import NeuralTraining, config_for
    from elliptic_gnn.training.checkpoints import load_checkpoint, save_checkpoint

    fold = replace(make_synthetic_fold(seed=3, dim=8), fold="F3")
    training = NeuralTraining(device="cpu", max_epochs=2, patience=5)
    cfg = config_for(model_id, seed=42, in_dim=8, hidden_dim=16, dropout=0.0, training=training)
    model: Any = make_baseline(cfg)
    model.fit(fold)
    meta = save_checkpoint(
        model, tmp_path, "model", feature_set="TX", fold="F3", synthetic=True, preprocessing_hash="p" * 64
    )
    reloaded: Any = load_checkpoint(meta, expected={"config_hash": cfg.config_hash()})[0]
    ck = json.loads(meta.read_text(encoding="utf-8"))
    return model, reloaded, fold, tmp_path / ck["artifact_file"], ck["artifact_sha256"]


def _run(model: Any, reloaded: Any, fold: Any, ck: Path, sha: str, **kw: Any) -> dict[str, Any]:
    first = kw.pop("first", None) or model.predict(fold, "val")
    second = kw.pop("second", None) or reloaded.predict(fold, "val")
    inp = nv.inputs_sha256(fold.split("val"))
    args = {
        "job_id": "J-synthetic",
        "model": model,
        "reloaded": reloaded,
        "expected_config_hash": model.config.config_hash(),
        "checkpoint_file": ck,
        "checkpoint_sha256": sha,
        "device": "cpu",
        "first": first,
        "second": second,
        "first_inputs_sha256": inp,
        "second_inputs_sha256": inp,
        "thresholds": {"default": 0.5},
    }
    return nv.roundtrip_validation(**(args | kw))


def test_roundtrip_validation_cpu_paths(tmp_path: Path) -> None:
    model, reloaded, fold, ck, sha = _cpu_model(tmp_path)
    ok = _run(model, reloaded, fold, ck, sha)
    assert ok["decision"] == "PASS" and ok["policy"] == "strict-1e-6" and ok["parameters_bitwise_equal"]
    assert ok["integrity_checks"]["evaluation_mode"] and ok["integrity_checks"]["device_correct"]
    first = model.predict(fold, "val")
    shifted = nv._with_arrays(first, np.clip(first.scores + 5e-6, 0, 1))
    with pytest.raises(nv.NumericalToleranceError) as exc:  # strict on CPU even for a GNN
        _run(model, reloaded, fold, ck, sha, first=first, second=shifted)
    assert exc.value.diagnostics["decision"] == "NUMERICAL_TOLERANCE"
    with pytest.raises(IntegrityError, match="device_correct"):
        _run(model, reloaded, fold, ck, sha, device="cuda")
    with pytest.raises(IntegrityError, match="configuration_identical"):
        _run(model, reloaded, fold, ck, sha, expected_config_hash="0" * 64)
    with pytest.raises(IntegrityError, match="inputs_identical"):
        _run(model, reloaded, fold, ck, sha, second_inputs_sha256="0" * 64)
    with pytest.raises(IntegrityError, match="checkpoint_hash_valid"):
        _run(model, reloaded, fold, ck, "0" * 64)
    nan = first.scores.copy()
    nan[0] = np.nan
    with pytest.raises(IntegrityError, match="finite"):
        _run(model, reloaded, fold, ck, sha, first=first, second=nv._with_arrays(first, nan))
    rolled = nv._with_arrays(first, first.scores, node_ids=np.roll(first.node_ids, 1))
    with pytest.raises(IntegrityError, match="alignment_equal"):
        _run(model, reloaded, fold, ck, sha, first=first, second=rolled)
    out_of_range = first.scores.copy()
    out_of_range[0] = 1.5
    with pytest.raises(IntegrityError, match="probability_range"):
        _run(model, reloaded, fold, ck, sha, first=first, second=nv._with_arrays(first, out_of_range))
    import torch

    with torch.no_grad():
        next(reloaded.net.parameters()).view(-1)[0] += 1e-7
    with pytest.raises(IntegrityError, match="parameters_and_buffers_identical"):
        _run(model, reloaded, fold, ck, sha)
    reloaded.net.train()
    with pytest.raises(IntegrityError, match="evaluation_mode"):
        _run(model, reloaded, fold, ck, sha, second=first)


def test_roundtrip_validation_tree_models(tmp_path: Path) -> None:
    from elliptic_gnn.models.baselines import make_baseline
    from elliptic_gnn.models.config import config_for
    from elliptic_gnn.training.checkpoints import load_checkpoint, save_checkpoint

    fold = replace(make_synthetic_fold(seed=4, dim=8), fold="F3")
    for model_id, kw in (("rf", {"n_estimators": 10}), ("xgb", {"n_estimators": 10})):
        cfg = config_for(model_id, seed=42, **kw)
        model: Any = make_baseline(cfg)
        model.fit(fold)
        d = tmp_path / model_id
        meta = save_checkpoint(
            model, d, "model", feature_set="TX", fold="F3", synthetic=True, preprocessing_hash="p" * 64
        )
        reloaded: Any = load_checkpoint(meta, expected={"config_hash": cfg.config_hash()})[0]
        ck = json.loads(meta.read_text(encoding="utf-8"))
        rt = _run(model, reloaded, fold, d / ck["artifact_file"], ck["artifact_sha256"])
        assert rt["decision"] == "PASS" and rt["parameters_bitwise_equal"] is None
        assert "parameters_and_buffers_identical" not in rt["integrity_checks"]


@pytest.mark.gpu
def test_synthetic_assessment_small() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        rep = nv.synthetic_assessment(
            Path(d),
            models=("mlp", "ra_dirsage"),
            hiddens=(64, 128),
            epochs=2,
            repeats=2,
            size={"n_train": 4, "n_val": 2, "nodes": 300, "dim": 21},
        )
    assert rep["all_injected_cases_classified_as_expected"], rep
    assert rep["evidence_supports_policy"]
    assert set(rep["results"]) == {"mlp/h64", "mlp/h128", "ra_dirsage/h64", "ra_dirsage/h128"}
    assert rep["results"]["mlp/h64"]["cases"]["difference_between_1e-6_and_1e-5"]["observed"] == (
        "NUMERICAL_TOLERANCE"
    )
    assert rep["results"]["ra_dirsage/h64"]["cases"]["difference_between_1e-6_and_1e-5"]["observed"] == "PASS"
    for r in rep["results"].values():
        assert r["cases"]["corrupted_buffers"]["observed"] == "SYSTEMIC"
        assert r["cases"]["wrong_graph_input"]["observed"] == "SYSTEMIC"
        assert r["parameters_and_buffers_identical_after_reload"]
