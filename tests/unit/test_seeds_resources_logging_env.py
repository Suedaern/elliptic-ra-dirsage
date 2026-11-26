from __future__ import annotations

import json
import logging
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from elliptic_gnn.infrastructure.environment import (
    environment_fingerprint,
    git_state,
    hardware_metadata,
    package_versions,
)
from elliptic_gnn.infrastructure.logging import (
    REDACTED,
    bind_context,
    configure_logging,
    get_logger,
    log_event,
)
from elliptic_gnn.infrastructure.resources import ResourceMonitor
from elliptic_gnn.infrastructure.seeds import KNOWN_NONDETERMINISTIC_OPS, derive_seed, seed_everything


# ---------------------------------------------------------------- seeds
def draw() -> tuple[float, float, list[float]]:
    return random.random(), float(np.random.rand()), torch.rand(3).tolist()


def test_seed_everything_repeatable() -> None:
    seed_everything(123)
    first = draw()
    seed_everything(123)
    assert draw() == first
    seed_everything(124)
    assert draw() != first


def test_seed_report_contents() -> None:
    report = seed_everything(7, deterministic=True)
    try:
        assert report.deterministic_algorithms is True
        assert report.deterministic_warn_only is True
        assert report.cudnn_deterministic is True and report.cudnn_benchmark is False
        assert report.cublas_workspace_config is not None
        assert report.known_nondeterministic_ops == KNOWN_NONDETERMINISTIC_OPS
        assert report.torch_cpu_seed == 7
        d = report.to_dict()
        assert isinstance(d["known_nondeterministic_ops"], list) and d["seed"] == 7
    finally:
        relaxed = seed_everything(7, deterministic=False)
    assert relaxed.deterministic_algorithms is False


@pytest.mark.parametrize("bad", [-1, 2**32, 1.5, True, "3"])
def test_invalid_seed(bad: object) -> None:
    with pytest.raises(ValueError, match="seed must be"):
        seed_everything(bad)  # type: ignore[arg-type]


def test_derive_seed_stable_and_distinct() -> None:
    a = derive_seed(101, "P2", 0.25, 30)
    assert a == derive_seed(101, "P2", 0.25, 30)
    assert a != derive_seed(101, "P2", 0.25, 31)
    assert a != derive_seed(202, "P2", 0.25, 30)
    assert 0 <= a < 2**32
    # pinned value: the derivation must not change silently between versions
    assert derive_seed(0) == int.from_bytes(bytes.fromhex("d0bca111"), "big")


# ---------------------------------------------------------------- resources
def test_resource_monitor_cpu() -> None:
    with ResourceMonitor(device="cpu", sample_interval_s=0.01) as mon:
        buf = np.ones((2000, 2000))
        _ = float((buf @ buf[:, :10]).sum())
    r = mon.report
    assert r.wall_time_s > 0 and r.cpu_process_time_s >= 0
    assert r.peak_sampled_rss_bytes >= max(r.rss_start_bytes, r.rss_end_bytes) > 0
    assert r.rss_samples >= 2
    for field in (
        "gpu_device",
        "gpu_peak_allocated_bytes",
        "gpu_peak_reserved_bytes",
        "gpu_allocated_start_bytes",
    ):
        assert getattr(r, field) is None, field
    assert r.gpu_synchronized is False
    assert "wall_time_s" in r.to_dict()


def test_resource_monitor_errors() -> None:
    with pytest.raises(ValueError, match="positive"):
        ResourceMonitor(sample_interval_s=0)
    with pytest.raises(ValueError, match="unsupported device"):
        ResourceMonitor(device="tpu")
    mon = ResourceMonitor()
    with pytest.raises(RuntimeError, match="not finished"):
        _ = mon.report


def test_resource_monitor_cuda_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        ResourceMonitor(device="cuda:0")


@pytest.mark.gpu
def test_resource_monitor_gpu() -> None:
    with ResourceMonitor(device="cuda:0", sample_interval_s=0.01) as mon:
        x = torch.empty(16 * 2**20, dtype=torch.uint8, device="cuda:0")
        del x
    r = mon.report
    assert r.gpu_synchronized is True and r.gpu_device == "cuda:0"
    assert r.gpu_peak_allocated_bytes is not None and r.gpu_peak_allocated_bytes >= 16 * 2**20
    assert r.gpu_peak_reserved_bytes is not None and r.gpu_peak_reserved_bytes >= r.gpu_peak_allocated_bytes


# ---------------------------------------------------------------- logging
def test_json_logging_and_redaction(tmp_path: Path) -> None:
    log_path = tmp_path / "logs" / "run.jsonl"
    logger = configure_logging("DEBUG", json_log_path=log_path, console=True)
    child = get_logger("ledger")
    with bind_context(run_id="r-1", experiment_id="E1-L"):
        log_event(
            child,
            "run_started",
            "starting token=abc123 now",
            hmac_key="s3cr3t",
            fold="F3",
            nested={"password": "x", "ok": "fine"},
        )
    child.warning("api_key: 'zzz' leaked? %s", "secret=hunter2")
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        child.exception("failure")
    for h in logger.handlers:
        h.flush()
    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    first = records[0]
    assert first["event"] == "run_started" and first["run_id"] == "r-1" and first["experiment_id"] == "E1-L"
    assert first["component"] == "elliptic_gnn.ledger" and first["level"] == "INFO" and first["fold"] == "F3"
    assert first["hmac_key"] == REDACTED and first["nested"] == {"password": REDACTED, "ok": "fine"}
    assert "abc123" not in first["message"]
    text = log_path.read_text(encoding="utf-8")
    for secret in ("abc123", "s3cr3t", "hunter2", "zzz"):
        assert secret not in text
    assert records[1]["run_id"] is None
    assert "RuntimeError: boom" in records[2]["exception"]
    configure_logging("INFO", console=False)  # idempotent reconfiguration closes old handlers
    assert not any(isinstance(h, logging.FileHandler) for h in logging.getLogger("elliptic_gnn").handlers)


# ---------------------------------------------------------------- environment
def test_environment_fingerprint_shape(repo_root: Path) -> None:
    fp = environment_fingerprint(include_driver=False)
    assert len(fp["fingerprint"]) == 64
    assert fp["packages"]["torch"] is not None
    assert fp["hardware"]["nvidia_driver"] is None
    assert package_versions(("definitely-not-installed-pkg",)) == {"definitely-not-installed-pkg": None}
    state = git_state(repo_root)
    assert state["available"] is True and len(state["commit"]) == 40


def test_git_state_without_repo_or_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert git_state(tmp_path)["commit"] is None
    import elliptic_gnn.infrastructure.environment as envmod

    monkeypatch.setattr(envmod.shutil, "which", lambda name: None)
    assert git_state(tmp_path) == {"commit": None, "dirty": None, "available": False}
    assert envmod._nvidia_driver() is None


def test_hardware_metadata_without_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    info = hardware_metadata(include_driver=False)
    assert info["cuda_available"] is False and info["gpu_name"] is None
    assert info["gpu_total_memory_bytes"] is None and info["torch_arch_list"] == []


@pytest.mark.gpu
def test_hardware_metadata_with_cuda() -> None:
    info = hardware_metadata(include_driver=True)
    assert info["cuda_available"] is True and info["gpu_count"] >= 1
    assert info["gpu_compute_capability"] is not None
