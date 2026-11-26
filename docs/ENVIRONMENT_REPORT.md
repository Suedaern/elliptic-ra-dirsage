# Environment Report (Phase 0.1)

Status: **COMPLETE (audit only; nothing installed)**. Audit date: 2026-11-25. §5 (installation plan) added in Phase 0-R1.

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

## 5. Phase 1 installation plan (Phase 0-R1; PLAN ONLY, nothing installed)

### 5.1 Verified compatibility facts (official sources, read 2026-11-25)

| Fact | Source |
|---|---|
| PyTorch 2.6.0 has official Windows/Linux wheels for CUDA 12.4: `pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124` | pytorch.org "previous versions" (page updated 2026-10-28) |
| CUDA variants: 2.7.x offers cu118/cu126/cu128; 2.8.0 offers cu126/cu128/cu129 (no cu124) | same |
| CUDA 12.4 GA requires Windows driver ≥ 551.61 (12.4 Update 1: ≥ 551.78). **Driver 552.44 satisfies this.** | NVIDIA CUDA toolkit release notes, Table 4 |
| CUDA 12.6 requires Windows driver ≥ 560.76 for full support. CUDA 13.x requires the R580 branch or newer. **Driver 552.44 does not meet either** (12.6 might run under minor-version compatibility; not verified for Windows). | same, Tables 2–4 |
| PyG 2.7 supports PyTorch 2.6 and 2.7 (wheel table for 2.6: cpu, cu118, cu124, cu126) and is "fully compatible with PyTorch 2.8". PyG 2.8 dropped PyTorch 2.8. | PyG GitHub release notes |
| "From PyG 2.3 onwards, you can install and use PyG without any external library required except for PyTorch." pyg-lib, torch-scatter and torch-sparse are "fully optional" (sampling, heterogeneous ops, SplineConv, accelerated sparse reductions, SparseTensor) | PyG installation docs |
| Current PyTorch (2.15) no longer ships CUDA 12.x wheels. Turing (sm_75) is retained on CUDA 13.x builds, which need a newer driver. | PyTorch developer mailing list (2.15 support-matrix notice) |

### 5.2 Recommended combination (D-23, PROPOSED)

| Component | Choice | Reason |
|---|---|---|
| Python | 3.12.3 (`C:\Python312\python.exe`) | Installed; supported by torch 2.6 |
| Environment | `C:\yz\.venv` via `python -m venv` | Project-local; git-ignored; no global changes |
| PyTorch | **2.6.0 + cu124** | The newest line with official cu124 wheels; matches driver 552.44 without a driver update. Not chosen for newness. |
| PyG | **torch_geometric 2.7.x**, **no** pyg-lib, torch-scatter or torch-sparse | Officially supports torch 2.6. Full-batch snapshot training needs no sampling extensions, which removes a compiled-wheel risk. |
| Others | numpy, pandas, scipy, scikit-learn, xgboost, matplotlib, pyyaml, pytest, ruff, psutil; optuna optional | Versions pinned in a lock file in Phase 1 |
| Validation (Phase 1) | `torch.cuda.is_available()`; `torch.cuda.get_arch_list()` includes `sm_75`; a small matmul and a `SAGEConv` forward pass on the GPU; record versions | Phase 1 acceptance criteria |

**Not changed:** the global Python installations, the user-site CPU torch 2.6.0, Anaconda, the NVIDIA driver.

### 5.3 Alternatives
- **Driver update** (to ≥ 580) plus a current PyTorch with CUDA 13.x. This changes the global system, so it needs explicit user approval. It is not needed for this project.
- **torch 2.7.x + cu126** under CUDA minor-version compatibility on driver 552.44. Not verified for Windows; second choice only if cu124 fails.

### 5.4 CPU fallback
If the GPU smoke test fails, install the same versions with the CPU wheels (`--index-url .../whl/cpu`). All models
run on CPU (the data are small). The device is recorded per run; CPU and GPU timings are reported separately; the
fallback is logged in ERRATA.

## 5.5 Phase 1 result (installed 2026-11-26)

The D-23 combination was installed as planned. Details are in ENVIRONMENT_SETUP and DEPENDENCY_MANAGEMENT.

| Item | Result |
|---|---|
| venv | `C:\yz\.venv`, Python 3.12.3 (base `C:\Python312`), user site disabled |
| torch | 2.6.0+cu124 from download.pytorch.org/whl/cu124; `torch.version.cuda` = 12.4 |
| GPU | NVIDIA GeForce GTX 1650, compute capability 7.5, 4096 MiB; `sm_75` in the arch list; driver 552.44 (unchanged) |
| PyG | torch-geometric 2.7.0, no compiled extensions (not needed for the smoke checks) |
| Smoke checks | 16/16 passed (`elliptic-gnn doctor --smoke`; `tests/integration/test_gpu_smoke.py`) |
| Global environment | `C:\Python312` user-site torch is still 2.6.0+cpu; no PyG or project package in the global interpreter; no PATH change; no driver, CUDA Toolkit or nvcc installation |

## 6. Not verified / could not run (Phase 0)

- `nvcc`: not installed (not needed).
- `conda`: not on PATH; the Anaconda installation was not used and should not be modified.
- Real GPU throughput and memory: not measured (no experiments allowed in Phase 0).
