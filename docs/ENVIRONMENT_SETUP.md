# Environment Setup (Windows PowerShell)

Status: **VERIFIED IN PHASE 1** on Windows 10 x64, Python 3.12.3, NVIDIA GTX 1650 with driver 552.44.

The setup creates a project-local virtual environment. It does **not** change the global Python, the existing
user-site CPU PyTorch, Anaconda, the NVIDIA driver, the CUDA Toolkit or the system `PATH`.

## Requirements

| Item | Required | Why |
|---|---|---|
| Python | 3.12.x (tested with 3.12.3 at `C:\Python312`) | `requires-python = ">=3.12,<3.13"` |
| NVIDIA driver | ≥ 551.61 for CUDA 12.4 wheels (this machine: 552.44) | PyTorch cu124 wheels bundle the CUDA 12.4 runtime; no CUDA Toolkit or `nvcc` is needed |
| Disk | about 6 GB for the venv | the torch CUDA wheel is about 2.5 GB |
| Git | any recent version | config fingerprint, `git check-ignore` checks |

## Installation (from the repository root)

```powershell
# 1. Create the venv with the Python 3.12 interpreter (explicit path; global Python is not modified)
& C:\Python312\python.exe -m venv .venv

# 2. Pin the installer version
& .venv\Scripts\python.exe -m pip install pip==25.3

# 3. Install the CUDA 12.4 build of PyTorch from the official PyTorch index only
& .venv\Scripts\python.exe -m pip install "torch==2.6.0+cu124" --index-url https://download.pytorch.org/whl/cu124

# 4. Install every other dependency at the locked versions (from PyPI)
& .venv\Scripts\python.exe -m pip install -r requirements\lock-win-py312-cu124.txt

# 5. Install the project itself in editable mode (dependencies are already present)
& .venv\Scripts\python.exe -m pip install --no-deps -e .
```

To develop without the lock file, step 4 can be replaced by `pip install -e ".[dev]"`. The exact pins in
`pyproject.toml` resolve to the same versions for the direct dependencies, but transitive versions may differ.

## Verification

```powershell
& .venv\Scripts\python.exe -m pip check
& .venv\Scripts\elliptic-gnn.exe doctor --smoke --require-gpu   # 24 checks, including 16 GPU/PyG smoke checks
& .venv\Scripts\elliptic-gnn.exe protocol validate
& .venv\Scripts\python.exe -m pytest --require-gpu --cov
& .venv\Scripts\ruff.exe check src tests scripts
& .venv\Scripts\ruff.exe format --check src tests scripts
& .venv\Scripts\mypy.exe
& .venv\Scripts\python.exe scripts\validate_docs.py
```

`--require-gpu` turns a missing GPU into a failure. Without it, GPU tests are *skipped* when CUDA is unavailable.
A skip never satisfies the GPU acceptance criterion.

## CPU-only mode (explicit, never silent)

If no compatible GPU is available, install the CPU wheel in step 3 instead:
`pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu`. Then set
`environment.device_preference: cpu` in `configs/project.yaml`. The configuration schema allows only
`cpu_fallback: explicit_only`, so the code never switches to the CPU on its own. CPU mode is a separate operating mode.
It is recorded in every run's environment fingerprint and does not satisfy the Phase 1 GPU criterion.

## Notes

- PyG 2.7.0 runs in pure-PyTorch mode. Compiled extensions (`torch-scatter`, `torch-sparse`, `pyg-lib`) are not
  installed, because no Phase 1 check requires them. They will be proposed only if a later phase proves them
  necessary, and only with user approval.
- PyG 2.7.0 emits a `DeprecationWarning` about `torch_geometric.distributed` on some imports. It is harmless and is
  not suppressed.
- The venv does not see the user site-packages, so the global `torch 2.6.0+cpu` cannot shadow the CUDA build.
