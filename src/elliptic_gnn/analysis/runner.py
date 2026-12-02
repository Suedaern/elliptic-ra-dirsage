"""FAZ 10 analysis runner: authorised, inside the execution boundary, write-once outputs (amendment v1.0.6).

``compute_results`` is a pure function of the validated stored inputs and the plan (no randomness other than
the frozen bootstrap seed), so ``verify_outputs(..., recompute=True)`` can repeat it and compare canonical
hashes.
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from elliptic_gnn.analysis import descriptive as desc
from elliptic_gnn.analysis.contrasts import Arm, Contrast, primary_family, resolve_pf1, secondary_contrasts
from elliptic_gnn.analysis.inputs import AnalysisInputs, load_inputs
from elliptic_gnn.analysis.method_d import (
    MethodDSettings,
    ReplicateBank,
    common_draws,
    dap_contrast,
    descriptive_extras,
    draw_summary,
    holm_bookkeeping,
    kendall_tau_bootstrap,
    randomization,
    rda_contrast,
    replay_rejections,
    vectors_for,
)
from elliptic_gnn.analysis.plan import (
    OUTPUT_DIR,
    OUTPUT_MANIFEST,
    PLAN_PATH,
    analysis_boundary,
    check_authorization,
    validate_plan,
)
from elliptic_gnn.config.hashing import config_hash
from elliptic_gnn.errors import IntegrityError

__all__ = ["compute_results", "contrasts_from_plan", "run_analysis", "sanitize", "verify_outputs"]


def sanitize(obj: Any) -> Any:
    """JSON-safe copy: NaN/inf -> None (never 0), numpy scalars -> Python, tuples -> lists, keys -> str."""
    import math

    import numpy as np

    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


PAIRS_FOR_TEMPORAL = (
    ("dirsage", "xgb"),
    ("dirsage", "sage"),
    ("dirsage_g", "dirsage"),
    ("ra_dirsage", "dirsage_g"),
    ("ra_dirsage", "ri_dirsage_g"),
    ("ra_dirsage", "sp_dirsage"),
    ("rf", "dirsage_g"),
)


def _contrast(d: dict[str, Any]) -> Contrast:
    return Contrast(
        cid=d["cid"],
        family=d["family"],
        rq=d["rq"],
        question=d["question"],
        a=Arm(**d["a"]),
        b=Arm(**d["b"]),
        statistic=d["statistic"],
        perturbation=d["perturbation"],
        metric=d["metric"],
        eligibility=d["eligibility"],
        interpretation=d["interpretation"],
    )


def contrasts_from_plan(root: Path, plan: dict[str, Any]) -> tuple[list[Contrast], list[Contrast]]:
    """Plan contrasts, re-resolved from the frozen rule and compared (an edited plan contrast is refused)."""
    from elliptic_gnn.analysis.contrasts import MAIN_SUMMARY

    summary = json.loads((Path(root) / MAIN_SUMMARY).read_text(encoding="utf-8"))
    pf1 = resolve_pf1(summary)
    by_fs = {fs: resolve_pf1(summary, fs) for fs in ("LOCAL", "FULL")}
    fam = [_contrast(d) for d in plan["primary_family"]]
    sec = [_contrast(d) for d in plan["secondary_contrasts"]]
    if [c.to_dict() for c in fam] != [c.to_dict() for c in primary_family(pf1)]:
        raise IntegrityError("plan PF1-PF8 differ from the frozen definitions (unapproved contrast)")
    if [c.to_dict() for c in sec] != [c.to_dict() for c in secondary_contrasts(pf1, by_fs)]:
        raise IntegrityError("plan secondary contrasts differ from the pre-specified list")
    return fam, sec


def compute_results(
    root: Path,
    plan: dict[str, Any],
    inputs: AnalysisInputs,
    settings: MethodDSettings,
    *,
    randomization_chunk: int = 512,
    log: Any = None,
) -> dict[str, Any]:
    def note(msg: str) -> None:
        if log is not None:
            log(f"{datetime.now(tz=UTC).strftime('%H:%M:%S')} {msg}")

    fam, sec = contrasts_from_plan(root, plan)
    t0 = time.perf_counter()
    draws: dict[int, Any] = {}
    banks: dict[int, ReplicateBank] = {}
    for bl in settings.block_lengths:
        rep = common_draws(inputs, settings, bl)
        reasons = replay_rejections(inputs.pos_per_step, inputs.neg_per_step, settings, bl, rep)
        draws[bl] = draw_summary(rep, reasons, bl)
        banks[bl] = ReplicateBank(inputs, rep)
        note(f"draws bl={bl}: valid {rep.valid}/{rep.requested}, invalid {rep.invalid}")
    primary: dict[str, Any] = {}
    for c in fam:
        res: dict[str, Any] = {"definition": c.to_dict()}
        for bl in settings.block_lengths:
            banks[bl].warm(vectors_for(inputs, [c]))
            fn = dap_contrast if c.statistic == "dAP" else rda_contrast
            res[f"L{bl}"] = fn(inputs, c, banks[bl], settings)
        res["randomization"] = randomization(inputs, c, chunk=randomization_chunk)
        res["descriptive"] = descriptive_extras(inputs, c)
        primary[c.cid] = res
        note(
            f"{c.cid}: estimate {res['L1']['estimate']:.6f}; randomization p "
            f"{res['randomization']['p_value']}"
        )
    holm = holm_bookkeeping({cid: r["randomization"]["p_value"] for cid, r in primary.items()})
    for cid, r in primary.items():
        r["holm_adjusted_p"] = holm["adjusted"][cid]
    secondary: dict[str, Any] = {}
    for c in sec:
        banks[1].warm(vectors_for(inputs, [c]))
        fn = dap_contrast if c.statistic == "dAP" else rda_contrast
        secondary[c.cid] = {
            "definition": c.to_dict(),
            "L1": fn(inputs, c, banks[1], settings),
            "descriptive": descriptive_extras(inputs, c),
            "label": "secondary / exploratory; unadjusted nominal interval; not in the Holm family",
        }
    note(f"secondary contrasts: {len(secondary)}")
    tau = kendall_tau_bootstrap(
        inputs,
        banks[1],
        ("rf", "xgb", "mlp", "sage", "dirsage", "dirsage_g", "ra_dirsage"),
        settings.confidence,
    )
    descriptive = {
        "dataset": desc.dataset_characteristics(root, inputs),
        "configurations": desc.model_configurations(root),
        "clean": desc.clean_results(inputs),
        "validation_vs_test": desc.validation_vs_test(root, inputs),
        "robustness": desc.robustness(root, inputs),
        "e2_topology": desc.e2_topology(root, inputs),
        "temporal": desc.temporal(inputs, PAIRS_FOR_TEMPORAL),
        "thresholds": desc.thresholds(inputs),
        "gates": desc.gate_diagnostics(root, inputs),
        "costs": desc.computational_costs(root, inputs),
        "kendall_tau": tau,
    }
    note("descriptive analysis done")
    out: dict[str, Any] = sanitize(
        {
            "label": "FAZ 10 final analysis (LOCKED TEST steps 35-49; stored artifacts only; exploratory "
            "inference)",
            "plan_sha256": plan["plan_sha256"],
            "analysis_input_manifest_sha256": inputs.manifest_sha256,
            "references": inputs.references,
            "settings": settings.to_dict(),
            "draws": {str(k): v for k, v in draws.items()},
            "input_validation": {
                "records": len(inputs.entries),
                "labelled_rows": int(inputs.labels.size),
                "unknown_rows_excluded": inputs.n_unknown_rows,
                "steps": list(inputs.steps),
                "recomputation": inputs.recomputation,
            },
            "primary": primary,
            "holm": holm,
            "secondary": secondary,
            "descriptive": descriptive,
            "compute_seconds": time.perf_counter() - t0,
        }
    )
    return out


def _write_json(path: Path, body: Any) -> str:
    from elliptic_gnn.infrastructure.atomic import atomic_write_json

    if path.exists():
        raise IntegrityError(f"{path.as_posix()} exists; analysis outputs are never overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, body, overwrite=False)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical(results: dict[str, Any]) -> str:
    return config_hash({k: v for k, v in results.items() if k != "compute_seconds"})


def run_analysis(
    root: Path,
    authorization_id: str,
    *,
    settings: MethodDSettings | None = None,
    randomization_chunk: int = 512,
    figures: bool = True,
    log: Any = None,
) -> dict[str, Any]:
    """Validate, authorise, compute inside the boundary and write every output once."""
    from elliptic_gnn.analysis import consistency, report

    root = Path(root)
    plan_path = root / PLAN_PATH
    if not plan_path.is_file():
        raise IntegrityError("no FAZ 10 analysis plan")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    v = validate_plan(root, plan)
    if not v["passed"]:
        raise IntegrityError(f"analysis plan does not validate: {v['problems']}")
    auth = check_authorization(root, authorization_id, plan)
    s = plan["method_d_settings"]
    settings = settings or MethodDSettings(
        **{**s, "sensitivity_block_lengths": tuple(s["sensitivity_block_lengths"])}
    )
    if (
        settings.to_dict()
        != MethodDSettings(
            **{**s, "sensitivity_block_lengths": tuple(s["sensitivity_block_lengths"])}
        ).to_dict()
    ):
        raise IntegrityError("run settings differ from the plan")
    out = root / OUTPUT_DIR
    if out.exists() and any(out.iterdir()):
        raise IntegrityError(f"{OUTPUT_DIR.as_posix()} is not empty; analysis outputs are never overwritten")
    started = datetime.now(tz=UTC)
    with analysis_boundary() as blocked:
        inputs = load_inputs(
            root,
            expected_manifest_sha256=plan["analysis_input_manifest"]["manifest_sha256"],
            expected_entries=int(plan["analysis_input_manifest"]["entries"]),
        )
        results = compute_results(
            root, plan, inputs, settings, randomization_chunk=randomization_chunk, log=log
        )
        audit = consistency.audit(root, results)
        files: dict[str, str] = {}
        files["results.json"] = _write_json(out / "results.json", results)
        files["consistency_audit.json"] = _write_json(out / "consistency_audit.json", audit)
        tables = report.build_tables(results)
        files.update(report.write_tables(out / "tables", tables))
        if figures:
            files.update(report.write_figures(out / "figures", results))
    finished = datetime.now(tz=UTC)
    manifest = {
        "schema_id": "final-analysis-output-manifest/v1",
        "label": "FAZ 10 analysis outputs (aggregate only; no node-level value, transaction ID, prediction)",
        "authorization_id": auth.authorization_id,
        "authorization_sha256": auth.authorization_sha256,
        "plan_sha256": plan["plan_sha256"],
        "protocol_freeze_sha256": auth.protocol_freeze_sha256,
        "analysis_input_manifest_sha256": inputs.manifest_sha256,
        "results_canonical_sha256": _canonical(results),
        "files": {f"{OUTPUT_DIR.as_posix()}/{k}": v for k, v in sorted(files.items())},
        "boundary_blocked_entry_points": blocked,
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "additional_training": 0,
        "additional_model_inference": 0,
        "additional_graph_generation": 0,
        "test_loader_opened": False,
    }
    manifest["manifest_sha256"] = config_hash(manifest)
    mp = root / OUTPUT_MANIFEST
    if mp.exists():
        raise IntegrityError(f"{OUTPUT_MANIFEST.as_posix()} exists; never overwritten")
    _write_json(mp, manifest)
    return {"manifest": manifest, "results": results, "audit": audit}


def verify_outputs(root: Path, *, recompute: bool = False, log: Any = None) -> dict[str, Any]:
    """Output hashes, table-to-results and figure-to-table consistency; optionally a full deterministic
    repeat.
    """
    from elliptic_gnn.analysis import report

    root = Path(root)
    man = json.loads((root / OUTPUT_MANIFEST).read_text(encoding="utf-8"))
    checks: dict[str, Any] = {}
    checks["manifest_self_hash"] = (
        config_hash({k: v for k, v in man.items() if k != "manifest_sha256"}) == man["manifest_sha256"]
    )
    bad = [
        p
        for p, h in man["files"].items()
        if not (root / p).is_file() or hashlib.sha256((root / p).read_bytes()).hexdigest() != h
    ]
    checks["file_hashes"] = {"passed": not bad, "mismatched": bad, "files": len(man["files"])}
    results = json.loads((root / OUTPUT_DIR / "results.json").read_text(encoding="utf-8"))
    checks["results_canonical"] = _canonical(results) == man["results_canonical_sha256"]
    rebuilt = report.build_tables(results)
    stored = {
        p.stem: json.loads(p.read_text(encoding="utf-8"))
        for p in (root / OUTPUT_DIR / "tables").glob("*.json")
    }
    diff = [
        k
        for k, t in rebuilt.items()
        if json.loads(json.dumps(t["data"], allow_nan=False)) != stored.get(k, {}).get("data")
    ]
    checks["tables_match_results"] = {"passed": not diff, "differing": diff, "tables": len(rebuilt)}
    checks["figures_match_tables"] = report.check_figure_sources(
        root / OUTPUT_DIR / "figures", results, rebuilt
    )
    plan = json.loads((root / PLAN_PATH).read_text(encoding="utf-8"))
    checks["plan_hash"] = plan["plan_sha256"] == man["plan_sha256"] == results["plan_sha256"]
    if recompute:
        with analysis_boundary():
            inputs = load_inputs(
                root,
                expected_manifest_sha256=plan["analysis_input_manifest"]["manifest_sha256"],
                expected_entries=int(plan["analysis_input_manifest"]["entries"]),
            )
            s = plan["method_d_settings"]
            again = compute_results(
                root,
                plan,
                inputs,
                MethodDSettings(**{**s, "sensitivity_block_lengths": tuple(s["sensitivity_block_lengths"])}),
                log=log,
            )
        checks["deterministic_repeat"] = _canonical(again) == man["results_canonical_sha256"]
    ok = all(v if isinstance(v, bool) else v.get("passed", False) for v in checks.values())
    return {"passed": ok, "checks": checks}
