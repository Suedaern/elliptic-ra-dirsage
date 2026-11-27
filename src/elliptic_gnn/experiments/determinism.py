"""Synthetic CUDA determinism assessment (CUDA_DETERMINISM_ASSESSMENT.md; FAZ 6C §7).

Every neural architecture family is trained twice on a synthetic F3-sized fold (28 training and 6 validation
snapshots, 4,000 nodes each, TX width) for a fixed number of epochs (early stopping disabled), in two modes,
each mode in its own process so that the cuBLAS workspace variable is set before CUDA initialises:

* ``default``: the existing policy (``seed_everything(seed)``; deterministic algorithms and cuDNN benchmark
  off);
* ``deterministic``: ``CUBLAS_WORKSPACE_CONFIG=:4096:8``, ``torch.use_deterministic_algorithms(True)``
  (``warn_only=False``: an operation without a deterministic kernel raises), cuDNN deterministic, benchmark
  off.

Recorded per (mode, model, hidden): exceptions (unsupported operations), warnings, parameter hashes of the two
repeats, maximum prediction difference, median wall time, peak allocated / reserved GPU memory. No real data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
import traceback
import warnings
from pathlib import Path
from typing import Any

__all__ = ["DECISION_LIMITS", "MODELS", "assess", "decide", "run_mode"]

MODELS = (
    "mlp",
    "sage",
    "dirsage",
    "dirsage_g",
    "ra_dirsage",
    "ri_dirsage_g",
    "sp_dirsage",
    "dirsage_uniform",
)
#: FAZ 6C decision rule: above either limit the deterministic mode needs explicit user review.
DECISION_LIMITS = {"median_runtime_overhead": 0.25, "peak_reserved_bytes": 3 * 1024**3}
SIZE = {"n_train": 28, "n_val": 6, "nodes": 4000, "dim": 21}


def _param_hash(net: Any) -> str:
    h = hashlib.sha256()
    for k, v in sorted(net.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _fold(seed: int = 11) -> Any:
    from dataclasses import replace

    from elliptic_gnn.models.data import make_synthetic_fold
    from elliptic_gnn.models.proxy_inputs import attach_proxies

    base = make_synthetic_fold(
        seed=seed,
        n_train=SIZE["n_train"],
        n_val=SIZE["n_val"],
        nodes=SIZE["nodes"],
        dim=SIZE["dim"],
    )
    return attach_proxies(replace(base, fold="F3"))


def _config(model: str, hidden: int, epochs: int) -> Any:
    from elliptic_gnn.models.config import DIRECTIONAL_IDS, NeuralTraining, config_for

    training = NeuralTraining(device="cuda", lr=1e-3, weight_decay=5e-4, max_epochs=epochs, patience=10**6)
    extra = {"feature_set": "TX"} if model in DIRECTIONAL_IDS else {}
    return config_for(
        model, seed=42, in_dim=SIZE["dim"], hidden_dim=hidden, dropout=0.2, training=training, **extra
    )


def run_mode(
    mode: str, *, epochs: int = 30, hiddens: tuple[int, ...] = (64, 128), models: tuple[str, ...] = MODELS
) -> dict[str, Any]:
    """Run inside a fresh process (the environment variable must precede CUDA initialisation)."""
    import numpy as np
    import torch

    from elliptic_gnn.models.baselines import make_baseline

    if mode == "deterministic":
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    fold = _fold()
    out: dict[str, Any] = {
        "mode": mode,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "torch": torch.__version__,
        "size": SIZE,
        "epochs": epochs,
        "results": {},
    }
    for model in models:
        for hidden in hiddens:
            key = f"{model}/h{hidden}"
            rec: dict[str, Any] = {"runs": []}
            for _rep in range(2):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    try:
                        cfg = _config(model, hidden, epochs)
                        m: Any = make_baseline(cfg)
                        if mode == "deterministic":  # seed_everything (in the model) resets the flag
                            torch.use_deterministic_algorithms(True, warn_only=False)
                            torch.backends.cudnn.deterministic = True
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        t0 = time.perf_counter()
                        if mode == "deterministic":
                            _fit_deterministic(m, fold)
                        else:
                            m.fit(fold)
                        torch.cuda.synchronize()
                        wall = time.perf_counter() - t0
                        pred = m.predict(fold, "val")
                        rec["runs"].append(
                            {
                                "wall_s": wall,
                                "param_sha256": _param_hash(m.net),
                                "scores": pred.scores,
                                "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                                "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
                                "deterministic_flag_during_fit": torch.are_deterministic_algorithms_enabled(),
                            }
                        )
                    except Exception as exc:  # unsupported operation in deterministic mode
                        rec["error"] = f"{type(exc).__name__}: {str(exc)[:400]}"
                        rec["traceback_tail"] = traceback.format_exc()[-600:]
                    rec.setdefault("warnings", []).extend(sorted({str(w.message)[:200] for w in caught}))
                if "error" in rec:
                    break
            runs = rec.pop("runs")
            if len(runs) == 2:
                rec |= {
                    "supported": True,
                    "params_identical": runs[0]["param_sha256"] == runs[1]["param_sha256"],
                    "max_abs_prediction_diff": float(np.max(np.abs(runs[0]["scores"] - runs[1]["scores"]))),
                    "median_wall_s": statistics.median(r["wall_s"] for r in runs),
                    "peak_allocated_bytes": max(r["peak_allocated_bytes"] for r in runs),
                    "peak_reserved_bytes": max(r["peak_reserved_bytes"] for r in runs),
                    "deterministic_flag_during_fit": all(r["deterministic_flag_during_fit"] for r in runs),
                }
            else:
                rec["supported"] = False
            out["results"][key] = rec
    return out


def _fit_deterministic(model: Any, fold: Any) -> None:
    """``NeuralBaseline.fit`` re-seeds with ``seed_everything(seed)``, which switches deterministic algorithms
    off; re-enable them right after the re-seed by wrapping the seeding function for this call only."""
    import torch

    import elliptic_gnn.models.baselines as bl

    original = getattr(bl, "seed_everything")  # noqa: B009 - module attribute patched for this call only

    def seeded(seed: int, **kw: Any) -> Any:
        rep = original(seed, **kw)
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.backends.cudnn.deterministic = True
        return rep

    setattr(bl, "seed_everything", seeded)  # noqa: B010
    try:
        model.fit(fold)
    finally:
        setattr(bl, "seed_everything", original)  # noqa: B010


def decide(default: dict[str, Any], det: dict[str, Any]) -> dict[str, Any]:
    """FAZ 6C decision rule: enable only if every model is supported, reproducible, within limits."""
    rows = {}
    overheads = []
    for key, d in det["results"].items():
        b = default["results"].get(key, {})
        row = {"supported": d.get("supported", False), "error": d.get("error")}
        if d.get("supported") and b.get("supported"):
            ov = d["median_wall_s"] / b["median_wall_s"] - 1.0
            overheads.append(ov)
            row |= {
                "overhead": ov,
                "deterministic_params_identical": d["params_identical"],
                "deterministic_max_pred_diff": d["max_abs_prediction_diff"],
                "default_params_identical": b["params_identical"],
                "default_max_pred_diff": b["max_abs_prediction_diff"],
                "deterministic_peak_reserved_bytes": d["peak_reserved_bytes"],
                "default_peak_reserved_bytes": b["peak_reserved_bytes"],
            }
        rows[key] = row
    all_supported = all(r["supported"] for r in rows.values())
    reproducible = all_supported and all(
        r["deterministic_params_identical"] and r["deterministic_max_pred_diff"] == 0.0 for r in rows.values()
    )
    median_ov = statistics.median(overheads) if overheads else None
    peak = max((r.get("deterministic_peak_reserved_bytes", 0) for r in rows.values()), default=0)
    within = (
        median_ov is not None
        and median_ov <= DECISION_LIMITS["median_runtime_overhead"]
        and peak <= DECISION_LIMITS["peak_reserved_bytes"]
    )
    if all_supported and reproducible and within:
        decision = "ENABLE_DETERMINISTIC_MODE"
    elif all_supported and reproducible:
        decision = "USER_REVIEW_REQUIRED"
    else:
        decision = "KEEP_EXISTING_POLICY"
    return {
        "per_model": rows,
        "all_supported": all_supported,
        "all_reproducible": reproducible,
        "median_runtime_overhead": median_ov,
        "max_peak_reserved_bytes_deterministic": peak,
        "limits": DECISION_LIMITS,
        "decision": decision,
    }


def assess(out_dir: Path, *, epochs: int = 30) -> dict[str, Any]:
    """Run both modes in separate processes and apply the decision rule."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reports = {}
    for mode in ("default", "deterministic"):
        env = dict(os.environ)
        env.pop("CUBLAS_WORKSPACE_CONFIG", None)
        if mode == "deterministic":
            env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        path = out_dir / f"determinism_{mode}.json"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "elliptic_gnn.experiments.determinism",
                "--mode",
                mode,
                "--epochs",
                str(epochs),
                "--out",
                str(path),
            ],
            env=env,
            check=True,
        )
        reports[mode] = json.loads(path.read_text(encoding="utf-8"))
    result = {
        "default": _strip(reports["default"]),
        "deterministic": _strip(reports["deterministic"]),
        "decision": decide(reports["default"], reports["deterministic"]),
    }
    (out_dir / "determinism_assessment.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def _strip(rep: dict[str, Any]) -> dict[str, Any]:
    return rep


def _main(argv: list[str] | None = None) -> int:  # pragma: no cover - subprocess entry point
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["default", "deterministic"], required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    rep = run_mode(a.mode, epochs=a.epochs)
    for r in rep["results"].values():
        r.pop("scores", None)
    Path(a.out).write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(_main())
