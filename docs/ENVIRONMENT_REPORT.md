# Environment Report (Phase 0.1)

Status: **COMPLETE (audit only; nothing installed)**. Audit date: 2026-11-25.

All values below come from commands run on the machine (PowerShell `Get-CimInstance`, `nvidia-smi`,
`git --version`, `py -0p`, `importlib.metadata`). Nothing was installed or changed.

## 1. System

| Item | Verified value | Source |
|---|---|---|
| Working directory | `C:\yz` (was empty before Phase 0) | `Get-Location`, `ls -la` |
| OS | Microsoft Windows 10 Home Single Language, 10.0.19045, 64-bit | `Win32_OperatingSystem` |
| CPU | Intel Core i5-10300H @ 2.50 GHz, 4 cores / 8 logical | `Win32_Processor` |
| RAM | 15.87 GB total; 6.57 GB free at audit time | `Win32_OperatingSystem` |
| GPU (discrete) | NVIDIA GeForce GTX 1650, 4096 MiB VRAM, compute capability 7.5 | `nvidia-smi` |
| GPU (integrated) | Intel UHD Graphics | `Win32_VideoController` |
| NVIDIA driver | 552.44 (WDDM); `nvidia-smi` reports max supported CUDA runtime 12.4 | `nvidia-smi` |
| CUDA toolkit (`nvcc`) | **Not installed** (not needed for pip wheels that bundle the CUDA runtime) | `nvcc` not found |
| Disk | C: 657 GB free; D: 221.9 GB free | `Get-PSDrive` |

## 2. Software

| Item | Verified value |
|---|---|
| Git | 2.47.1.windows.1; `C:\yz` was **not** a Git repository before Phase 0 |
| Python launchers | `py -0p`: 3.13 (`C:\Python313`, default), 3.12 (`C:\Python312`), 3.10 (Microsoft Store) |
| `python` on PATH | 3.13.3 |
| Python 3.12 | 3.12.3, pip 25.1.1 (user site: `%APPDATA%\Python\Python312\site-packages`) |
| Anaconda | `C:\Users\sueda\anaconda3` present (Python 3.13.9); `conda` **not on PATH**; no `envs/` found |
| uv | Not installed |
| Existing virtualenvs | None found under the user profile (depth 3) |

### Relevant packages in Python 3.12 (user site)

| Package | Version |
|---|---|
| torch | **2.6.0+cpu** (`torch.version.cuda = None`, `cuda.is_available() = False`) |
| numpy | 2.0.2 |
| pandas | 2.2.3 |
| pyyaml | 6.0.2 |
| networkx | 3.4.2 |
| torch_geometric, torch_scatter, torch_sparse, scikit-learn, xgboost, scipy, matplotlib, optuna, pytest, ruff, lightgbm | not installed |

Python 3.13 has none of the relevant packages.

## 3. Findings and implications

1. **The installed PyTorch is CPU-only.** A CUDA build is needed to use the GTX 1650. This must go in a
   **project-local virtual environment** (Phase 1), not in the global/user site, to avoid changing global
   settings.
2. **CUDA compatibility.** Driver 552.44 supports CUDA runtimes up to 12.4. PyTorch wheels built for
   CUDA 12.1 or 12.4 should run without installing a CUDA toolkit. Compute capability 7.5 (Turing) is
   supported by current PyTorch CUDA builds. *The exact torch / CUDA / PyG version triple is not yet
   verified; Phase 1 will verify it by installation in the project venv and a GPU smoke test.*
3. **Python version.** Python 3.12.3 is available and is the preferred interpreter for the project venv.
4. **VRAM.** 4 GB. A back-of-envelope estimate (not a benchmark): the full Elliptic feature matrix is
   about 203,769 × 166 float32 ≈ 135 MB, and the edge index ≈ 234,355 × 2 int64 ≈ 3.7 MB. Full-batch
   training of 2-layer models with hidden size ≤ 256 is expected to fit. This will be measured in Phase 6;
   neighbour sampling is not planned unless profiling shows it is needed.
5. **RAM.** 16 GB total with about 6.6 GB free at audit time. Tree models (RF/XGBoost) on about 30k labelled
   rows are not expected to be memory-bound. Measured in Phase 6.
6. **Timing caveat.** GPU timings on a laptop GTX 1650 (WDDM driver mode, shared with display) are noisy.
   The protocol in `docs/RESEARCH_PROTOCOL.md` §9 specifies warm-up and synchronisation.

## 4. Not verified / could not run

- `nvcc`: not installed (not needed).
- `conda`: not on PATH; the Anaconda installation was not used and should not be modified.
- Real GPU throughput and memory: not measured (no experiments allowed in Phase 0).
