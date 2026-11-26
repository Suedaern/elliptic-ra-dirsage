"""Phase 5 end-to-end synthetic validation: CPU/CUDA training, checkpoints, gates, robustness inference,
XGBoost
exact-AP early stopping and the CLI. Synthetic metrics are not research results."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from elliptic_gnn.cli.main import EXIT_OK, main
from elliptic_gnn.models.baselines import ExactAPEarlyStopping, XGBBaseline, make_baseline
from elliptic_gnn.models.config import NeuralTraining, config_for
from elliptic_gnn.models.data import make_synthetic_fold
from elliptic_gnn.models.proposed import DirectionalModel
from elliptic_gnn.models.proxy_inputs import attach_proxies, perturb_fold
from elliptic_gnn.training import runner
from elliptic_gnn.training.checkpoints import load_checkpoint, save_checkpoint

PHASE5 = ("dirsage_g", "ra_dirsage", "ri_dirsage_g", "sp_dirsage", "dirsage_uniform")


def check(r: dict[str, Any], model_id: str, device: str) -> None:
    assert r["model_id"] == model_id and r["device"] == device and r["synthetic"] is True
    assert r["ledger_status"] == "COMPLETED"
    assert r["reload_max_abs_score_diff"] <= 1e-5
    assert r["gates"]["validation"]["passed"] and r["gates"]["reload_max_abs_alpha_diff"] <= 1e-5
    assert (
        r["proxy_scaler_hash"] and r["complexity"]["total"] == r["complexity"]["parameter_breakdown"]["total"]
    )
    assert 0 <= r["val_pooled_ap"] <= 1 and r["fit"]["best_epoch"] >= 1
    assert r["inference"]["model_only_latency_s_median"] > 0


@pytest.mark.parametrize("model_id", PHASE5)
def test_synthetic_check_cpu(tmp_path: Path, model_id: str) -> None:
    check(runner.run_synthetic_check(model_id, tmp_path), model_id, "cpu")


@pytest.mark.gpu
@pytest.mark.parametrize("model_id", PHASE5)
def test_synthetic_check_cuda(tmp_path: Path, model_id: str) -> None:
    r = runner.run_synthetic_check(model_id, tmp_path, device="cuda")
    check(r, model_id, "cuda")
    assert r["resources"]["gpu_peak_allocated_bytes"]


def test_overfit_sanity_on_noise_labels() -> None:
    """Every Phase 5 model memorises a tiny training set with random labels (capacity / gradient flow)."""
    f = attach_proxies(
        replace(make_synthetic_fold(seed=3, dim=21, n_train=2, n_val=1, nodes=30, signal=0.0), fold="F3")
    )
    tr = f.split("train")
    copy = tuple(replace(s, split="val", step=s.step + 100, tx_ids=s.tx_ids + 100_000) for s in tr)
    f2 = replace(f, snapshots=tr + copy)
    for mid in PHASE5:
        t = NeuralTraining(lr=1e-2, max_epochs=150, patience=150, weight_decay=0.0, batch_snapshots=2)
        m = make_baseline(config_for(mid, in_dim=21, hidden_dim=64, dropout=0.0, training=t))
        info = m.fit(f2)
        assert info["best_val_ap"] == pytest.approx(1.0), mid
        assert info["history"][-1]["train_loss"] < 0.05 * info["history"][0]["train_loss"], mid


def test_robustness_inference_on_perturbed_graphs(tmp_path: Path) -> None:
    fold = runner.synthetic_fold_for("ra_dirsage")
    models = {}
    for mid in ("dirsage_g", "ra_dirsage", "sp_dirsage", "ri_dirsage_g"):
        m = make_baseline(runner.synthetic_config(mid, fold, "cpu"))
        assert isinstance(m, DirectionalModel)
        m.fit(fold)
        models[mid] = m
    clean = {k: m.predict(fold, "val") for k, m in models.items()}
    for ptype in ("P1", "P2"):
        pf = perturb_fold(fold, ptype, 0.5, 101)  # type: ignore[arg-type]
        for mid, m in models.items():
            p = m.predict(pf.fold, "val")
            assert p.key_set() == clean[mid].key_set() and np.array_equal(p.labels, clean[mid].labels)
            assert not np.allclose(p.scores, clean[mid].scores)
            d = m.gate_diagnostics(pf.fold, "val")
            assert d.validate()["passed"]
        sp = models["sp_dirsage"]
        before = dict(sp.permutation_hashes)
        sp.predict(pf.fold, "val")
        assert {t: sp.permutation_hashes[t] for t in before} == before  # same permutation on perturbed graphs
    meta = save_checkpoint(
        models["ra_dirsage"],
        tmp_path,
        "ra",
        feature_set="TX",
        fold=fold.fold,
        synthetic=True,
        preprocessing_hash="none",
    )
    back, _ = load_checkpoint(meta, expected={"model_id": "ra_dirsage"})
    pf = perturb_fold(fold, "P2", 0.25, 202)
    assert np.array_equal(
        back.predict(pf.fold, "val").scores, models["ra_dirsage"].predict(pf.fold, "val").scores
    )


# ---------------------------------------------------------------- XGBoost exact-AP early stopping (D-63)
def test_xgboost_exact_ap_early_stopping(tmp_path: Path) -> None:
    fold = make_synthetic_fold(seed=7)
    cfg = config_for("xgb", n_estimators=200, early_stopping_rounds=20, n_jobs=1, max_depth=3)
    assert cfg.eval_metric == "sklearn_ap"  # type: ignore[union-attr]
    m = make_baseline(cfg)
    assert isinstance(m, XGBBaseline)
    info = m.fit(fold)
    assert m.model is not None
    xv, yv = fold.labeled_xy("val")
    p = m.model.predict_proba(xv)[:, list(m.model.classes_).index(1)]
    assert average_precision_score(yv, p) == info["best_validation_score"]  # exact agreement, best iteration
    full = m.model.predict_proba(xv, iteration_range=(0, info["boosting_rounds_run"]))[:, 1]
    assert info["boosting_rounds_run"] == info["best_iteration"] + 21  # stopped 20 rounds after the best
    assert average_precision_score(yv, full) <= info["best_validation_score"]
    assert info["early_stopping_metric"] == "validation scikit-learn AP (exact)"
    meta = save_checkpoint(
        m, tmp_path, "x", feature_set="TX", fold="SYN", synthetic=True, preprocessing_hash="none"
    )
    back, _ = load_checkpoint(meta, expected={"model_id": "xgb"})
    assert isinstance(back, XGBBaseline) and back.model is not None
    assert back.model.best_iteration == info["best_iteration"]
    assert np.array_equal(back.predict(fold, "val").scores, m.predict(fold, "val").scores)
    old = make_baseline(cfg.model_copy(update={"eval_metric": "aucpr"}))  # type: ignore[union-attr]
    oi = old.fit(fold)
    assert oi["early_stopping_metric"] == "validation aucpr" and "best_validation_score" in oi


def test_exact_ap_callback_rules() -> None:
    cb = ExactAPEarlyStopping(rounds=2)
    y = np.array([0, 1, 0, 1])

    class Booster:
        def __init__(self) -> None:
            self.attrs: dict[str, str] = {}

        def set_attr(self, **kw: str) -> None:
            self.attrs.update(kw)

    b = Booster()
    scores = [np.array([0.1, 0.9, 0.2, 0.8]), np.array([0.1, 0.9, 0.2, 0.8]), np.array([0.9, 0.1, 0.2, 0.8])]
    stops = []
    for epoch, s in enumerate(scores):
        cb.metric(y, s)
        stops.append(cb.after_iteration(b, epoch, {}))
    assert cb.best_iteration == 0 and stops == [False, False, True]  # tie keeps the earlier round
    assert b.attrs["best_iteration"] == "0" and float(b.attrs["best_score"]) == 1.0
    from elliptic_gnn.training.engine import TrainingFailureError

    with pytest.raises(TrainingFailureError, match="out of step"):
        cb.after_iteration(b, 7, {})


# ---------------------------------------------------------------- CLI
def run(capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, str]:
    code = main(list(args))
    return code, capsys.readouterr().out


def test_cli_phase5(capsys: pytest.CaptureFixture[str]) -> None:
    code, out = run(capsys, "models", "list", "--json")
    assert code == EXIT_OK and json.loads(out)["sp_dirsage"].startswith("implemented (Phase 5")
    code, out = run(capsys, "models", "describe", "dir-sage-g", "--json")
    assert code == EXIT_OK and json.loads(out)["model_id"] == "dirsage_g"
    code, out = run(capsys, "models", "parameters", "--json")
    t = json.loads(out)
    assert code == EXIT_OK and t["ra_dirsage"]["total"] - t["dirsage_g"]["total"] == 24
    code, out = run(capsys, "models", "parameters", "--feature-set", "LOCAL", "--hidden", "128")
    assert code == EXIT_OK and "ri_dirsage_g" in out
    code, out = run(capsys, "models", "math-check")
    assert code == EXIT_OK and out.startswith("PASSED")
    code, out = run(capsys, "models", "validate", "--json")
    res = json.loads(out)
    assert code == EXIT_OK and len(res) == 25 and all(v["passed"] for v in res.values())
    code, out = run(capsys, "models", "synthetic-check", "--model", "ra-dirsage", "--json")
    assert code == EXIT_OK and json.loads(out)[0]["status"] == "PASSED"
    code, out = run(capsys, "statistics", "calibrate", "--trials", "3", "--resamples", "19", "--json")
    assert code == EXIT_OK and json.loads(out)["trials"] == 3


def test_cli_synthetic_check_phase5_all(capsys: pytest.CaptureFixture[str]) -> None:
    code, out = run(capsys, "models", "synthetic-check", "--phase", "5")
    assert code == EXIT_OK and out.count("PASSED") == 0 and out.count("ledger COMPLETED") == 5
    code, out = run(capsys, "models", "synthetic-check", "--phase", "4", "--model", "mlp")
    assert code == EXIT_OK and "mlp" in out
    for mid in ("train", "optimize", "evaluate"):
        assert main([mid]) != EXIT_OK


def test_cli_json_safe_non_finite() -> None:
    from elliptic_gnn.cli.main import json_safe

    payload = {"thresholds": {"low_fpr": float("inf"), "x": [float("-inf"), float("nan"), 0.5]}, "n": 1}
    out = json_safe(payload)
    assert out == {"thresholds": {"low_fpr": "+inf", "x": ["-inf", "nan", 0.5]}, "n": 1}
