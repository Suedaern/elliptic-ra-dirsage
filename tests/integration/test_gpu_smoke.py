"""GPU/PyG feasibility on synthetic tensors. Skipped without CUDA unless --require-gpu (then it fails)."""

from __future__ import annotations

import pytest
import torch

from elliptic_gnn.infrastructure.gpu_smoke import run_gpu_smoke

EXPECTED = {
    "cuda_available",
    "cuda_runtime_version",
    "device_count",
    "device_name",
    "arch_supported",
    "vram_query",
    "tensor_allocation",
    "forward_ops",
    "cpu_gpu_consistency",
    "backward_gradients",
    "cuda_synchronize",
    "gpu_memory_measurement",
    "pyg_message_passing_semantics",
    "pyg_on_cuda",
    "pyg_cpu_gpu_consistency",
    "pyg_backward_cuda",
}


@pytest.mark.gpu
def test_all_gpu_smoke_checks_pass() -> None:
    result = run_gpu_smoke()
    failed = [c for c in result["checks"] if not c["ok"]]
    assert not failed, failed
    assert {c["check"] for c in result["checks"]} == EXPECTED
    assert result["info"]["torch_cuda"] == "12.4"


def test_smoke_reports_failure_without_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    """No silent CPU fallback: an unavailable GPU yields ok=False."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    result = run_gpu_smoke()
    assert result["ok"] is False
    assert result["checks"] == [
        {"check": "cuda_available", "ok": False, "detail": "torch.cuda.is_available()=False"}
    ]


@pytest.mark.gpu
def test_smoke_records_unexpected_errors() -> None:
    result = run_gpu_smoke(device="cuda:99")
    assert result["ok"] is False
    assert result["checks"][-1]["check"] == "unexpected_error"
