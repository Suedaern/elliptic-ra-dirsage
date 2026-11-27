"""Checkpoint round-trip numerical validation (amendment v1.0.2; NUMERICAL_VALIDATION_ASSESSMENT.md).

After training, every campaign job saves its checkpoint, reloads it and predicts the validation split again.
Two kinds of evidence are kept apart:

* **integrity** (systemic when violated): checkpoint hash, identical configuration and architecture, identical
  parameters and buffers (bitwise), evaluation mode, device and dtype, identical inputs, prediction alignment,
  finite scores and the probability range;
* **numerical agreement** of the two prediction vectors: maximum absolute difference against a tolerance that
  depends on the execution path.

Tolerances (D-87 kept; D-100 adds one narrowly scoped path):

* CUDA message-passing neural models (GraphSAGE family, directional models): ``1e-5``. Their scatter-based
  aggregation is not bitwise deterministic on CUDA (D-91), so a reloaded, bitwise-identical model can differ
  from the first inference by about 1e-7..2e-6 (J125: 1.70e-6).
* Every other path (RF, XGBoost, the MLP, any CPU execution): ``1e-6`` as before.

A difference above the tolerance with **every** integrity check passing is an isolated numerical failure
(:class:`NumericalToleranceError`, job-level). Any integrity violation stays an :class:`IntegrityError`
(systemic), whatever the numerical difference. Diagnostics (difference quantiles, AP change, ranking changes,
threshold crossings and confusion-matrix changes) are recorded for every job. This module never chooses
between prediction vectors: the first (canonical) prediction is always the one that is saved and scored.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from elliptic_gnn.errors import EllipticGNNError, IntegrityError

__all__ = [
    "CUDA_GNN_ATOL",
    "CUDA_GNN_MODELS",
    "MAX_NUMERICAL_FAILURES",
    "STRICT_ATOL",
    "NumericalToleranceError",
    "decide",
    "integrity_checks",
    "prediction_diagnostics",
    "roundtrip_validation",
    "tolerance_for",
]

#: D-87 tolerance, unchanged for every path except CUDA message-passing models
#: (equals pilot_runner.ROUNDTRIP_ATOL).
STRICT_ATOL = 1e-6
#: D-100: CUDA message-passing neural models only.
CUDA_GNN_ATOL = 1e-5
CUDA_GNN_MODELS = frozenset(
    {"sage", "dirsage", "dirsage_g", "ra_dirsage", "ri_dirsage_g", "sp_dirsage", "dirsage_uniform"}
)
#: A campaign stops for review at this many numerical failures (repeated unexplained failures are not
#: continued).
MAX_NUMERICAL_FAILURES = 2
QUANTILES = (0.5, 0.9, 0.99, 0.999, 1.0)


class NumericalToleranceError(EllipticGNNError):
    """Prediction difference above the tolerance while every integrity check passed (job-level failure)."""

    def __init__(self, message: str, diagnostics: dict[str, Any]) -> None:
        super().__init__(message)
        self.diagnostics = diagnostics


def tolerance_for(model_id: str, device: str) -> tuple[float, str]:
    """(tolerance, policy name) for one execution path."""
    if device == "cuda" and model_id in CUDA_GNN_MODELS:
        return CUDA_GNN_ATOL, "cuda-message-passing-1e-5"
    return STRICT_ATOL, "strict-1e-6"


def _ap(y: np.ndarray, s: np.ndarray) -> float | None:
    from elliptic_gnn.evaluation.metrics import average_precision

    keep = y >= 0
    if keep.sum() == 0 or len(np.unique(y[keep])) < 2:
        return None
    return float(average_precision(y[keep], s[keep]))


def _ranks(s: np.ndarray) -> np.ndarray:
    order = np.argsort(-s, kind="stable")
    r = np.empty_like(order)
    r[order] = np.arange(order.size)
    return r


def _confusion(y: np.ndarray, s: np.ndarray, t: float) -> dict[str, int]:
    keep = y >= 0
    yy, pp = y[keep], s[keep] >= t
    return {
        "tn": int(((yy == 0) & ~pp).sum()),
        "fp": int(((yy == 0) & pp).sum()),
        "fn": int(((yy == 1) & ~pp).sum()),
        "tp": int(((yy == 1) & pp).sum()),
    }


def prediction_diagnostics(
    ref_scores: np.ndarray, other_scores: np.ndarray, labels: np.ndarray, thresholds: dict[str, float]
) -> dict[str, Any]:
    """Effect of replacing ``ref`` by ``other`` (aligned arrays): differences, AP, ranking, thresholds."""
    ref = np.asarray(ref_scores, dtype=np.float64)
    oth = np.asarray(other_scores, dtype=np.float64)
    y = np.asarray(labels)
    d = np.abs(oth - ref)
    ap_ref, ap_oth = _ap(y, ref), _ap(y, oth)
    r1, r2 = _ranks(ref), _ranks(oth)
    keep = y >= 0
    k = int((y[keep] == 1).sum())
    lab_idx = np.flatnonzero(keep)
    top1 = set(lab_idx[np.argsort(-ref[keep], kind="stable")[:k]].tolist()) if k else set()
    top2 = set(lab_idx[np.argsort(-oth[keep], kind="stable")[:k]].tolist()) if k else set()
    thr: dict[str, Any] = {}
    for name, t in thresholds.items():
        c1, c2 = _confusion(y, ref, t), _confusion(y, oth, t)
        thr[name] = {
            "threshold": float(t),
            "crossings_all_rows": int(((ref >= t) != (oth >= t)).sum()),
            "crossings_labelled": int(((ref[keep] >= t) != (oth[keep] >= t)).sum()),
            "confusion_reference": c1,
            "confusion_other": c2,
            "confusion_difference": {key: c2[key] - c1[key] for key in c1},
        }
    return {
        "n_rows": int(ref.size),
        "exactly_equal": bool(np.array_equal(ref, oth)),
        "max_abs_diff": float(d.max()) if d.size else 0.0,
        "mean_abs_diff": float(d.mean()) if d.size else 0.0,
        "abs_diff_quantiles": {str(q): float(np.quantile(d, q)) for q in QUANTILES} if d.size else {},
        "rows_differing": int((d > 0).sum()),
        "pooled_ap_reference": ap_ref,
        "pooled_ap_other": ap_oth,
        "pooled_ap_difference": None if ap_ref is None or ap_oth is None else ap_oth - ap_ref,
        "ranking": {
            "rows_with_rank_change": int((r1 != r2).sum()),
            "max_rank_shift": int(np.abs(r1 - r2).max()) if r1.size else 0,
            "spearman": float(np.corrcoef(r1, r2)[0, 1]) if r1.size > 1 else 1.0,
            "top_k_labelled_overlap": (len(top1 & top2) / k) if k else None,
            "top_k": k,
        },
        "thresholds": thr,
    }


def _state_info(net: Any) -> dict[str, Any]:
    from elliptic_gnn.experiments.pilot_runner import state_sha256

    state = net.state_dict()
    return {
        "sha256": state_sha256(state),
        "keys_shapes": [(k, tuple(v.shape)) for k, v in sorted(state.items())],
        "dtypes": sorted({str(v.dtype) for v in state.values()}),
        "devices": sorted({v.device.type for v in state.values()}),
        "training_mode": bool(net.training),
        "n_tensors": len(state),
    }


def inputs_sha256(snaps: Any) -> str:
    """Hash of the exact model inputs of a split (steps, IDs, features, edges, labels, proxies)."""
    h = hashlib.sha256()
    for s in snaps:
        h.update(f"{s.step}|{s.split}|".encode())
        for a in (s.tx_ids, s.x, s.edge_index, s.labels):
            h.update(np.ascontiguousarray(a).tobytes())
        if s.proxies is not None:
            h.update(np.ascontiguousarray(s.proxies).tobytes())
    return h.hexdigest()


def integrity_checks(
    *,
    model: Any,
    reloaded: Any,
    expected_config_hash: str,
    checkpoint_file: Path,
    checkpoint_sha256: str,
    device: str,
    first: Any,
    second: Any,
    first_inputs_sha256: str,
    second_inputs_sha256: str,
) -> tuple[dict[str, bool], dict[str, Any]]:
    """Integrity conditions of a round trip; every value must be True (a False value is systemic)."""
    neural = hasattr(model, "net")
    checks: dict[str, bool] = {
        "checkpoint_hash_valid": hashlib.sha256(Path(checkpoint_file).read_bytes()).hexdigest()
        == checkpoint_sha256,
        "configuration_identical": model.config.config_hash()
        == reloaded.config.config_hash()
        == expected_config_hash,
        "inputs_identical": first_inputs_sha256 == second_inputs_sha256
        and (first.fold, first.feature_set) == (second.fold, second.feature_set),
        "alignment_equal": bool(
            np.array_equal(first.node_ids, second.node_ids)
            and np.array_equal(first.steps, second.steps)
            and np.array_equal(first.labels, second.labels)
        ),
        "finite": bool(np.isfinite(first.scores).all() and np.isfinite(second.scores).all()),
        "score_type_identical": first.score_type == second.score_type,
    }
    if first.score_type == "probability":
        checks["probability_range"] = bool(
            ((first.scores >= 0) & (first.scores <= 1)).all()
            and ((second.scores >= 0) & (second.scores <= 1)).all()
        )
    detail: dict[str, Any] = {}
    if neural:
        a, b = _state_info(model.net), _state_info(reloaded.net)
        checks |= {
            "architecture_identical": a["keys_shapes"] == b["keys_shapes"]
            and type(model.net) is type(reloaded.net),
            "parameters_and_buffers_identical": a["sha256"] == b["sha256"],
            "evaluation_mode": not a["training_mode"] and not b["training_mode"],
            "device_correct": a["devices"] == b["devices"] == [device],
            "dtype_identical": a["dtypes"] == b["dtypes"],
        }
        detail = {
            "state_sha256": [a["sha256"], b["sha256"]],
            "dtypes": a["dtypes"],
            "devices": [a["devices"], b["devices"]],
            "n_state_tensors": a["n_tensors"],
        }
    return checks, detail


def decide(checks: dict[str, bool], max_abs_diff: float, tolerance: float) -> str:
    """PASS, NUMERICAL_TOLERANCE (job-level) or SYSTEMIC (any integrity check failed)."""
    if not all(checks.values()):
        return "SYSTEMIC"
    if max_abs_diff <= tolerance:
        return "PASS"
    return "NUMERICAL_TOLERANCE"


def roundtrip_validation(
    *,
    job_id: str,
    model: Any,
    reloaded: Any,
    expected_config_hash: str,
    checkpoint_file: Path,
    checkpoint_sha256: str,
    device: str,
    first: Any,
    second: Any,
    first_inputs_sha256: str,
    second_inputs_sha256: str,
    thresholds: dict[str, float],
) -> dict[str, Any]:
    """Validate a round trip; raises IntegrityError (systemic) or NumericalToleranceError (job-level)."""
    tol, policy = tolerance_for(model.model_id, device)
    checks, detail = integrity_checks(
        model=model,
        reloaded=reloaded,
        expected_config_hash=expected_config_hash,
        checkpoint_file=checkpoint_file,
        checkpoint_sha256=checkpoint_sha256,
        device=device,
        first=first,
        second=second,
        first_inputs_sha256=first_inputs_sha256,
        second_inputs_sha256=second_inputs_sha256,
    )
    diag = (
        prediction_diagnostics(first.scores, second.scores, first.labels, thresholds)
        if checks["alignment_equal"] and checks["finite"]
        else None
    )
    max_diff = diag["max_abs_diff"] if diag else float("inf")
    decision = decide(checks, max_diff, tol)
    out: dict[str, Any] = {
        "max_abs_score_diff": max_diff,
        "tolerance": tol,
        "policy": policy,
        "parameters_bitwise_equal": checks.get("parameters_and_buffers_identical"),
        "alignment_equal": checks["alignment_equal"],
        "integrity_checks": checks,
        "integrity_detail": detail,
        "diagnostics": diag,
        "decision": decision,
        "canonical_prediction": "first inference (saved before the reload; never replaced)",
    }
    if decision == "SYSTEMIC":
        failed = [k for k, v in checks.items() if not v]
        raise IntegrityError(f"{job_id}: checkpoint round-trip integrity failure {failed}")
    if decision == "NUMERICAL_TOLERANCE":
        raise NumericalToleranceError(
            f"{job_id}: round-trip prediction difference {max_diff:.3e} exceeds {tol:.0e} "
            f"({policy}); every integrity check passed",
            out,
        )
    return out


# ---------------------------------------------------------------- synthetic assessment (no real data)
ASSESS_MODELS = ("mlp", "sage", "dirsage", "dirsage_g", "ra_dirsage")


def _outcome(fn: Any) -> str:
    try:
        fn()
    except NumericalToleranceError:
        return "NUMERICAL_TOLERANCE"
    except IntegrityError:
        return "SYSTEMIC"
    return "PASS"


def _with_arrays(pred: Any, scores: np.ndarray, *, node_ids: np.ndarray | None = None) -> Any:
    """Copy of a prediction set with replaced arrays, bypassing construction checks (corruption fixture)."""
    import copy

    out = copy.copy(pred)
    object.__setattr__(out, "scores", np.asarray(scores, dtype=np.float64))
    if node_ids is not None:
        object.__setattr__(out, "node_ids", node_ids)
    return out


def _max_abs(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def _assess_one(
    model_id: str,
    hidden: int,
    folds: tuple[Any, Any],
    workdir: Path,
    *,
    epochs: int,
    repeats: int,
) -> dict[str, Any]:
    """One (model, hidden) case: natural variability plus every injected decision path."""
    import json

    import torch

    from elliptic_gnn.models.baselines import make_baseline
    from elliptic_gnn.models.config import DIRECTIONAL_IDS, NeuralTraining, config_for
    from elliptic_gnn.training.checkpoints import load_checkpoint, save_checkpoint
    from elliptic_gnn.training.engine import predict_logits

    fold, other = folds
    inp, inp_other = inputs_sha256(fold.split("val")), inputs_sha256(other.split("val"))
    key = f"{model_id}/h{hidden}"
    tag = key.replace("/", "_")
    training = NeuralTraining(device="cuda", lr=1e-3, weight_decay=5e-4, max_epochs=epochs, patience=10**6)
    extra = {"feature_set": "TX"} if model_id in DIRECTIONAL_IDS else {}
    cfg = config_for(
        model_id, seed=42, in_dim=fold.in_dim, hidden_dim=hidden, dropout=0.2, training=training, **extra
    )
    model: Any = make_baseline(cfg)
    model.fit(fold)
    first = model.predict(fold, "val")
    repeat = [model.predict(fold, "val") for _ in range(repeats)]
    meta = save_checkpoint(
        model,
        Path(workdir) / tag,
        "model",
        feature_set="TX",
        fold="F3",
        synthetic=True,
        preprocessing_hash=fold.preprocessing_hash,
    )
    expected = {"model_id": model_id, "config_hash": cfg.config_hash()}

    def load() -> Any:
        m: Any = load_checkpoint(meta, expected=expected)[0]
        m.net.to("cuda").eval()
        return m

    reloaded = load()
    after = [reloaded.predict(fold, "val") for _ in range(repeats)]
    ck_meta = json.loads(meta.read_text(encoding="utf-8"))
    ck_sha, ck_file = ck_meta["artifact_sha256"], meta.parent / ck_meta["artifact_file"]
    cpu = torch.device("cpu")
    ca = np.concatenate(predict_logits(model.net.to(cpu), fold.split("val"), model.graph, cpu))
    cb = np.concatenate(predict_logits(reloaded.net.to(cpu), fold.split("val"), model.graph, cpu))
    cc = np.concatenate(predict_logits(model.net.to(cpu), fold.split("val"), model.graph, cpu))
    model.net.to("cuda")
    reloaded.net.to("cuda")
    tol, policy = tolerance_for(model_id, "cuda")
    s = first.scores
    thr = {"default": 0.5, "f1_opt": float(np.quantile(s, 0.95)), "low_fpr": float(np.quantile(s, 0.99))}

    def run(
        second: Any,
        *,
        a: Any = None,
        b: Any = None,
        ck: Path | None = None,
        cfg_hash: str | None = None,
        inp2: str = inp,
    ) -> dict[str, Any]:
        return roundtrip_validation(
            job_id=key,
            model=a or model,
            reloaded=b or reloaded,
            expected_config_hash=cfg_hash or cfg.config_hash(),
            checkpoint_file=ck or ck_file,
            checkpoint_sha256=ck_sha,
            device="cuda",
            first=first,
            second=second,
            first_inputs_sha256=inp,
            second_inputs_sha256=inp2,
            thresholds=thr,
        )

    base = run(after[0])
    corrupt = load()
    with torch.no_grad():
        next(corrupt.net.parameters()).view(-1)[0] += 1e-7
    buf_a, buf_b = load(), load()
    buf_a.net.register_buffer("probe_buffer", torch.zeros(3, device="cuda"))
    buf_b.net.register_buffer("probe_buffer", torch.full((3,), 1e-7, device="cuda"))
    bad_ck = Path(workdir) / f"{tag}_corrupt.pt"
    raw = bytearray(ck_file.read_bytes())
    raw[-1] ^= 0x01
    bad_ck.write_bytes(bytes(raw))
    nan = s.copy()
    nan[0] = np.nan
    shifted = np.roll(after[0].node_ids, 1)
    cases_spec: dict[str, tuple[str, Any]] = {
        "exact_equality": ("PASS", lambda: run(_with_arrays(first, s.copy()))),
        "difference_below_1e-6": ("PASS", lambda: run(_with_arrays(first, np.clip(s + 5e-7, 0, 1)))),
        "difference_between_1e-6_and_1e-5": (
            "PASS" if tol >= CUDA_GNN_ATOL else "NUMERICAL_TOLERANCE",
            lambda: run(_with_arrays(first, np.clip(s + 5e-6, 0, 1))),
        ),
        "difference_above_1e-5": (
            "NUMERICAL_TOLERANCE",
            lambda: run(_with_arrays(first, np.clip(s + 5e-5, 0, 1))),
        ),
        "corrupted_parameters": ("SYSTEMIC", lambda: run(after[0], b=corrupt)),
        "corrupted_buffers": ("SYSTEMIC", lambda: run(after[0], a=buf_a, b=buf_b)),
        "non_finite_predictions": ("SYSTEMIC", lambda: run(_with_arrays(first, nan))),
        "incorrect_node_alignment": (
            "SYSTEMIC",
            lambda: run(_with_arrays(after[0], after[0].scores, node_ids=shifted)),
        ),
        "wrong_configuration": ("SYSTEMIC", lambda: run(after[0], cfg_hash="0" * 64)),
        "wrong_graph_input": ("SYSTEMIC", lambda: run(reloaded.predict(other, "val"), inp2=inp_other)),
        "corrupted_checkpoint_file": ("SYSTEMIC", lambda: run(after[0], ck=bad_ck)),
    }
    cases = {}
    for name, (want, fn) in cases_spec.items():
        got = _outcome(fn)
        cases[name] = {"expected": want, "observed": got, "as_expected": got == want}
    diag = base["diagnostics"]
    return {
        "model_id": model_id,
        "hidden_dim": hidden,
        "policy": policy,
        "tolerance": tol,
        "repeated_inference_without_reload_max_abs": max(_max_abs(p.scores, s) for p in repeat),
        "reload_inference_max_abs": max(_max_abs(p.scores, s) for p in after),
        "reload_vs_reload_max_abs": max(_max_abs(p.scores, after[0].scores) for p in after),
        "parameters_and_buffers_identical_after_reload": base["integrity_checks"][
            "parameters_and_buffers_identical"
        ],
        "cpu_roundtrip_max_abs_logit": _max_abs(cb, ca),
        "cpu_repeat_max_abs_logit": _max_abs(cc, ca),
        "cpu_vs_cuda_max_abs_probability": _max_abs(1.0 / (1.0 + np.exp(-ca)), s),
        "baseline_decision": base["decision"],
        "baseline_diagnostics": {
            k: diag[k]
            for k in (
                "max_abs_diff",
                "mean_abs_diff",
                "abs_diff_quantiles",
                "rows_differing",
                "pooled_ap_difference",
                "ranking",
            )
        },
        "cases": cases,
    }


def synthetic_assessment(
    workdir: Path,
    *,
    models: tuple[str, ...] = ASSESS_MODELS,
    hiddens: tuple[int, ...] = (64, 128),
    epochs: int = 20,
    repeats: int = 10,
    size: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Characterise CUDA round-trip variability on synthetic graphs and check that every decision path of the
    policy classifies injected cases correctly. Synthetic data only; checkpoints go to ``workdir``."""
    from dataclasses import replace

    import torch

    from elliptic_gnn.experiments.determinism import SIZE
    from elliptic_gnn.models.data import make_synthetic_fold
    from elliptic_gnn.models.proxy_inputs import attach_proxies

    sz = dict(size or SIZE)

    def fold_for(seed: int) -> Any:
        base = make_synthetic_fold(
            seed=seed, n_train=sz["n_train"], n_val=sz["n_val"], nodes=sz["nodes"], dim=sz["dim"]
        )
        return attach_proxies(replace(base, fold="F3"))

    folds = (fold_for(11), fold_for(12))
    results = {
        f"{m}/h{h}": _assess_one(m, h, folds, workdir, epochs=epochs, repeats=repeats)
        for m in models
        for h in hiddens
    }

    def nat(r: dict[str, Any]) -> float:
        return float(max(r["repeated_inference_without_reload_max_abs"], r["reload_inference_max_abs"]))

    natural = max(nat(r) for r in results.values())
    strict = [r for r in results.values() if r["tolerance"] < CUDA_GNN_ATOL]
    all_cases = all(c["as_expected"] for r in results.values() for c in r["cases"].values())
    params_ok = all(r["parameters_and_buffers_identical_after_reload"] for r in results.values())
    return {
        "label": "SYNTHETIC GRAPHS ONLY - numerical validation assessment (amendment v1.0.2)",
        "size": sz,
        "epochs": epochs,
        "repeats": repeats,
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0),
        "results": results,
        "natural_variability_max_abs": natural,
        "strict_paths_natural_max_abs": max((nat(r) for r in strict), default=0.0),
        "all_injected_cases_classified_as_expected": all_cases,
        "evidence_supports_policy": natural <= CUDA_GNN_ATOL
        and all_cases
        and params_ok
        and all(nat(r) <= STRICT_ATOL for r in strict),
    }
