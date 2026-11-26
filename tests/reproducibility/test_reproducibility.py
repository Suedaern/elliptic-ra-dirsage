"""Reproducibility of seeded synthetic computations and of configuration hashing."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from elliptic_gnn.config.hashing import config_hash
from elliptic_gnn.config.loader import load_protocol
from elliptic_gnn.infrastructure.seeds import seed_everything


def tiny_training(device: str, seed: int) -> torch.Tensor:
    seed_everything(seed)
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(256, 8, generator=gen).to(device)
    y = (x.sum(dim=1, keepdim=True) > 0).float()
    model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 1)).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    for _ in range(20):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x), y)
        loss.backward()
        opt.step()
    return torch.cat([p.detach().flatten().cpu() for p in model.parameters()])


def test_cpu_bitwise_repeatable_same_process() -> None:
    a = tiny_training("cpu", 42)
    b = tiny_training("cpu", 42)
    assert torch.equal(a, b)
    assert not torch.equal(a, tiny_training("cpu", 43))


@pytest.mark.gpu
def test_gpu_repeatable_within_tolerance() -> None:
    a = tiny_training("cuda:0", 42)
    b = tiny_training("cuda:0", 42)
    cpu = tiny_training("cpu", 42)
    assert torch.allclose(a, b, atol=1e-6), (a - b).abs().max()
    assert torch.allclose(a, cpu, atol=1e-4), (a - cpu).abs().max()


def test_config_hash_stable_across_processes(repo_root: Path) -> None:
    """Hash must not depend on PYTHONHASHSEED (set/dict iteration order) or the process."""
    proto_path = repo_root / "configs/protocols/research_protocol_draft.yaml"
    here = config_hash(load_protocol(proto_path))
    code = (
        "from pathlib import Path; from elliptic_gnn.config.loader import load_protocol;"
        "from elliptic_gnn.config.hashing import config_hash;"
        f"print(config_hash(load_protocol(Path(r'{proto_path}'))))"
    )
    for hash_seed in ("0", "12345"):
        env = os.environ | {"PYTHONHASHSEED": hash_seed}
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True
        )
        assert out.stdout.strip() == here
