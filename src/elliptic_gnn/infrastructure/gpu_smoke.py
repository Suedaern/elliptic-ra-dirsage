"""GPU and PyTorch Geometric feasibility checks on small synthetic tensors and graphs.

These checks touch no research data and implement no research model. They verify that the CUDA
build of PyTorch and PyG message passing work on this machine. A missing GPU is reported as a
failed check; there is no silent CPU fallback.
"""

from __future__ import annotations

import copy
import time
from typing import Any

__all__ = ["run_gpu_smoke"]


def run_gpu_smoke(
    device: str = "cuda:0", seed: int = 0, atol: float = 1e-4, rtol: float = 1e-4
) -> dict[str, Any]:
    """Run all checks and return ``{"ok": bool, "checks": [...], "info": {...}}``."""
    import torch

    checks: list[dict[str, Any]] = []
    info: dict[str, Any] = {"torch_version": torch.__version__, "torch_cuda": torch.version.cuda}

    def record(name: str, ok: bool, detail: str) -> bool:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
        return ok

    if not record(
        "cuda_available", torch.cuda.is_available(), f"torch.cuda.is_available()={torch.cuda.is_available()}"
    ):
        return {"ok": False, "checks": checks, "info": info}

    try:
        dev = torch.device(device)
        props = torch.cuda.get_device_properties(dev)
        arch = f"sm_{props.major}{props.minor}"
        free, total = torch.cuda.mem_get_info(dev)
        info.update(
            device_name=props.name,
            device_count=torch.cuda.device_count(),
            compute_capability=f"{props.major}.{props.minor}",
            arch_list=torch.cuda.get_arch_list(),
            vram_total_bytes=int(total),
            vram_free_bytes=int(free),
        )
        record(
            "cuda_runtime_version", torch.version.cuda is not None, f"torch.version.cuda={torch.version.cuda}"
        )
        record("device_count", torch.cuda.device_count() >= 1, f"{torch.cuda.device_count()} device(s)")
        record("device_name", bool(props.name), props.name)
        record(
            "arch_supported", arch in torch.cuda.get_arch_list(), f"{arch} in {torch.cuda.get_arch_list()}"
        )
        record("vram_query", total > 0, f"free {free / 2**20:.0f} MiB of {total / 2**20:.0f} MiB")

        gen = torch.Generator().manual_seed(seed)
        a_cpu = torch.randn(512, 256, generator=gen)
        w_cpu = torch.randn(256, 64, generator=gen)
        a = a_cpu.to(dev)
        record("tensor_allocation", a.is_cuda and a.shape == (512, 256), f"tensor on {a.device}")

        out_gpu = torch.relu(a @ w_cpu.to(dev)).sum(dim=1)
        out_cpu = torch.relu(a_cpu @ w_cpu).sum(dim=1)
        record("forward_ops", bool(torch.isfinite(out_gpu).all()), "matmul + relu + reduction finite")
        diff = (out_gpu.cpu() - out_cpu).abs().max().item()
        record(
            "cpu_gpu_consistency",
            torch.allclose(out_gpu.cpu(), out_cpu, atol=atol * 100, rtol=rtol),
            f"max |gpu-cpu| = {diff:.3e} (rtol {rtol}, atol {atol * 100})",
        )

        w = w_cpu.to(dev).requires_grad_(True)
        loss = (a @ w).pow(2).mean()
        loss.backward()
        grad = w.grad
        record(
            "backward_gradients",
            grad is not None and bool(torch.isfinite(grad).all()) and float(grad.abs().sum()) > 0,
            "finite, non-zero gradients",
        )

        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        _ = a @ a.T
        end.record()
        torch.cuda.synchronize(dev)
        record("cuda_synchronize", True, f"event timing after synchronize: {start.elapsed_time(end):.3f} ms")

        torch.cuda.reset_peak_memory_stats(dev)
        base = torch.cuda.memory_allocated(dev)
        block = torch.empty(8 * 2**20, dtype=torch.uint8, device=dev)
        torch.cuda.synchronize(dev)
        peak = torch.cuda.max_memory_allocated(dev)
        record(
            "gpu_memory_measurement",
            peak - base >= block.numel(),
            f"peak delta {(peak - base) / 2**20:.1f} MiB",
        )
        del block

        _pyg_checks(torch, dev, seed, atol, rtol, record)
    except Exception as exc:
        record("unexpected_error", False, f"{type(exc).__name__}: {exc}")

    return {"ok": all(c["ok"] for c in checks), "checks": checks, "info": info}


def _pyg_checks(torch: Any, dev: Any, seed: int, atol: float, rtol: float, record: Any) -> None:
    import torch_geometric
    from torch_geometric.nn import MessagePassing, SAGEConv

    class _DirectedMean(MessagePassing):  # type: ignore[misc]  # synthetic check, not a research model
        def __init__(self) -> None:
            super().__init__(aggr="mean", flow="source_to_target")

        def forward(self, x: Any, edge_index: Any) -> Any:
            return self.propagate(edge_index, x=x)

    gen = torch.Generator().manual_seed(seed)
    n, e = 300, 1200
    x = torch.randn(n, 16, generator=gen)
    edge_index = torch.randint(0, n, (2, e), generator=gen)

    # message passing semantics on a 3-node chain a->b->c: b receives from a only
    chain = torch.tensor([[0, 1], [1, 2]])
    feats = torch.tensor([[1.0], [10.0], [100.0]])
    agg = _DirectedMean()(feats, chain)
    record(
        "pyg_message_passing_semantics",
        torch.allclose(agg, torch.tensor([[0.0], [1.0], [10.0]])),
        f"torch_geometric {torch_geometric.__version__}: directed mean on a->b->c = {agg.flatten().tolist()}",
    )

    torch.manual_seed(seed)
    conv_cpu = SAGEConv(16, 8)
    conv_gpu = copy.deepcopy(conv_cpu).to(dev)
    out_cpu = conv_cpu(x, edge_index)
    t0 = time.perf_counter()
    out_gpu = conv_gpu(x.to(dev), edge_index.to(dev))
    torch.cuda.synchronize(dev)
    elapsed = (time.perf_counter() - t0) * 1000
    record(
        "pyg_on_cuda", out_gpu.is_cuda and out_gpu.shape == (n, 8), f"SAGEConv forward on {out_gpu.device}"
    )
    diff = (out_gpu.cpu() - out_cpu).abs().max().item()
    record(
        "pyg_cpu_gpu_consistency",
        torch.allclose(out_gpu.cpu(), out_cpu, atol=atol, rtol=rtol),
        f"max |gpu-cpu| = {diff:.3e}; forward {elapsed:.2f} ms",
    )
    out_gpu.sum().backward()
    grads_ok = all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in conv_gpu.parameters())
    record("pyg_backward_cuda", grads_ok, "finite gradients for all SAGEConv parameters on CUDA")
