"""Synthetic end-to-end checks, model-layer sentinels and Phase 4 CLI commands (no real data)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from elliptic_gnn.cli.main import EXIT_NOT_IMPLEMENTED, EXIT_OK, main
from elliptic_gnn.infrastructure.ledger import Ledger, RunStatus
from elliptic_gnn.models.data import make_synthetic_fold
from elliptic_gnn.training import runner
from elliptic_gnn.training.engine import TrainingFailureError
from elliptic_gnn.training.sentinels import model_layer_sentinels

MODELS = ["rf", "xgb", "mlp", "sage", "dirsage"]


def run(capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, str]:
    code = main(list(args))
    return code, capsys.readouterr().out


def check(result: dict[str, object], model_id: str, device: str) -> None:
    assert result["model_id"] == model_id and result["device"] == device and result["synthetic"] is True
    assert result["ledger_status"] == "COMPLETED"
    assert 0.0 <= float(result["val_pooled_ap"]) <= 1.0  # type: ignore[arg-type]
    assert float(result["reload_max_abs_score_diff"]) < 1e-6  # type: ignore[arg-type]
    inf = result["inference"]
    assert isinstance(inf, dict) and inf["warmup"] == 2 and inf["end_to_end_latency_s_median"] > 0


@pytest.mark.parametrize("model_id", MODELS)
def test_synthetic_check_cpu(tmp_path: Path, model_id: str) -> None:
    r = runner.run_synthetic_check(model_id, tmp_path, device="cpu")
    check(r, model_id, "cpu")
    if model_id in ("mlp", "sage", "dirsage"):
        assert "model_only_latency_s_median" in r["inference"]  # type: ignore[operator]
    again = runner.run_synthetic_check(
        model_id, tmp_path, device="cpu"
    )  # explicit rerun of a completed identity
    assert again["attempt_id"] != r["attempt_id"]


@pytest.mark.gpu
@pytest.mark.parametrize("model_id", ["mlp", "sage", "dirsage"])
def test_synthetic_check_cuda(tmp_path: Path, model_id: str) -> None:
    r = runner.run_synthetic_check(model_id, tmp_path, device="cuda")
    check(r, model_id, "cuda")
    assert r["resources"]["gpu_peak_allocated_bytes"]  # type: ignore[index]


@pytest.mark.gpu
def test_xgboost_cuda_runs_on_cuda_or_fails_closed(tmp_path: Path) -> None:
    """The pinned XGBoost wheel may not reach the GPU (CUDA 13.x build, driver 12.4); never silently CPU."""
    try:
        r = runner.run_synthetic_check("xgb", tmp_path, device="cuda")
    except TrainingFailureError as exc:
        message = str(exc)
        assert "no silent CPU fallback" in message
        with Ledger(tmp_path / "ledger_synthetic.sqlite") as led:
            assert [a.status for a in led.attempts()] == [RunStatus.FAILED]
    else:
        check(r, "xgb", "cuda")
        assert str(r["fit"]["device_actual"]).startswith("cuda")  # type: ignore[index]


def test_failed_run_is_persisted_in_the_synthetic_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*a: object, **k: object) -> None:
        raise OSError("disk full (simulated)")

    monkeypatch.setattr(runner, "save_checkpoint", boom)
    with pytest.raises(OSError, match="simulated"):
        runner.run_synthetic_check("rf", tmp_path)
    with Ledger(tmp_path / "ledger_synthetic.sqlite") as led:
        (rec,) = led.attempts()
        assert rec.status == RunStatus.FAILED and "simulated" in (rec.failure_reason or "")
        assert "partial artifacts" in (rec.failure_reason or "")


def test_benchmark_uses_warmup_and_both_latencies(tmp_path: Path) -> None:
    from elliptic_gnn.models.baselines import make_baseline

    fold = make_synthetic_fold(seed=7)
    m = make_baseline(runner.synthetic_config("dirsage", fold, "cpu"))
    m.fit(fold)
    b = runner.benchmark_inference(m, fold, warmup=1, repetitions=2)
    assert b["repetitions"] == 2 and b["model_only_latency_s_median"] <= b["end_to_end_latency_s_median"] * 10


def test_model_layer_sentinels_all_pass() -> None:
    res = model_layer_sentinels()
    assert len(res) == 13
    failed = {k: v for k, v in res.items() if not v["passed"]}
    assert not failed, failed


def test_cli_models_metrics_statistics(capsys: pytest.CaptureFixture[str]) -> None:
    code, out = run(capsys, "models", "list", "--json")
    assert code == EXIT_OK and json.loads(out)["ra_dirsage"].startswith("implemented (Phase 5")
    code, out = run(capsys, "models", "describe", "sage")
    assert code == EXIT_OK and "trainable_parameters" in out
    for args in (("metrics", "validate"), ("statistics", "validate")):
        code, out = run(capsys, *args)
        assert code == EXIT_OK and out.startswith("PASSED")
    code, out = run(capsys, "models", "synthetic-check", "--model", "rf", "--json")
    (res,) = json.loads(out)
    assert code == EXIT_OK and res["synthetic"] is True and res["ledger_status"] == "COMPLETED"
    code, out = run(capsys, "models", "synthetic-check", "--model", "xgb")
    assert code == EXIT_OK and "not a research result" in out
    for deferred in ("train", "optimize", "evaluate"):
        assert run(capsys, deferred)[0] == EXIT_NOT_IMPLEMENTED


def test_cli_models_validate(capsys: pytest.CaptureFixture[str]) -> None:
    code, out = run(capsys, "models", "validate")
    assert code == EXIT_OK and out.startswith("PASSED")
