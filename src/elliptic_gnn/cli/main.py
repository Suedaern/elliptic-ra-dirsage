"""``elliptic-gnn`` command-line interface (Phase 1 skeleton).

Exit codes
----------
0  success
1  a check, validation or integrity verification failed
2  usage error (invalid arguments)
3  command belongs to a later phase and is not implemented (nothing was done)
4  unexpected internal error
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from elliptic_gnn import __version__
from elliptic_gnn.config.hashing import canonicalize, config_hash
from elliptic_gnn.config.loader import load_matrix, load_protocol, load_research_config, load_yaml
from elliptic_gnn.config.protocol import cross_validate
from elliptic_gnn.config.schema import ResearchConfig
from elliptic_gnn.errors import ConfigError, EllipticGNNError, IntegrityError

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2
EXIT_NOT_IMPLEMENTED = 3
EXIT_INTERNAL = 4

DEFAULT_CONFIG = Path("configs/project.yaml")

#: commands that exist in the plan but are deliberately not runnable in Phase 1
DEFERRED = {
    "train": "model training (Phases 6-8; needs the frozen protocol)",
    "optimize": "hyperparameter optimisation (Phase 7; needs the frozen protocol)",
    "evaluate": "evaluation (Phases 7-9; test evaluation needs Phase 9 authorisation)",
}


def find_repo_root(start: Path | None = None) -> Path:
    here = (start or Path.cwd()).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / DEFAULT_CONFIG).is_file():
            return candidate
    raise ConfigError(f"repository root not found from {here} (needs pyproject.toml and {DEFAULT_CONFIG})")


def _root(args: argparse.Namespace) -> Path:
    return Path(args.root).resolve() if args.root else find_repo_root()


def _project_config(args: argparse.Namespace) -> tuple[Path, ResearchConfig]:
    root = _root(args)
    return root, load_research_config(root / DEFAULT_CONFIG)


def _emit(args: argparse.Namespace, payload: Any, text: str) -> None:
    if getattr(args, "json", False):
        print(json.dumps(canonicalize(payload), indent=2, sort_keys=True))
    else:
        print(text)


# ---------------------------------------------------------------- commands
def cmd_version(args: argparse.Namespace) -> int:
    print(f"elliptic-gnn {__version__}")
    return EXIT_OK


def cmd_doctor(args: argparse.Namespace) -> int:
    checks: list[dict[str, str]] = []

    def add(name: str, status: str, detail: str) -> None:
        checks.append({"check": name, "status": status, "detail": detail})

    py = platform.python_version()
    add("python", "OK" if py.startswith("3.12.") else "FAIL", py)
    in_venv = sys.prefix != sys.base_prefix
    add("virtualenv", "OK" if in_venv else "FAIL", sys.prefix)
    root: Path | None = None
    try:
        root, cfg = _project_config(args)
        add("project_config", "OK", str(root / DEFAULT_CONFIG))
    except EllipticGNNError as exc:
        cfg = None
        add("project_config", "FAIL", str(exc).splitlines()[0])
    from elliptic_gnn.infrastructure.environment import package_versions

    versions = package_versions()
    missing = sorted(k for k, v in versions.items() if v is None)
    add(
        "packages",
        "FAIL" if missing else "OK",
        f"missing: {missing}" if missing else "all tracked packages present",
    )
    if cfg is not None:
        for pkg, want in (
            ("torch", cfg.environment.torch_version),
            ("torch-geometric", cfg.environment.torch_geometric_version),
        ):
            got = versions.get(pkg)
            add(f"version:{pkg}", "OK" if got == want else "FAIL", f"installed {got}, configured {want}")
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            arch = f"sm_{props.major}{props.minor}"
            supported = arch in torch.cuda.get_arch_list()
            add(
                "cuda",
                "OK" if supported else "FAIL",
                f"{props.name}, {arch}, torch CUDA {torch.version.cuda}, arch supported: {supported}",
            )
        else:
            add(
                "cuda",
                "FAIL" if args.require_gpu else "WARN",
                f"CUDA not available (torch {torch.__version__})",
            )
    except Exception as exc:
        add("cuda", "FAIL", f"torch import or CUDA query failed: {exc}")
    git = shutil.which("git")
    if git and root is not None:
        ignored = (
            subprocess.run([git, "check-ignore", "-q", ".venv/x"], cwd=root, check=False).returncode == 0
        )
        add(
            "git_ignore_venv",
            "OK" if ignored else "FAIL",
            ".venv is git-ignored" if ignored else ".venv NOT ignored",
        )
    else:
        add("git", "WARN", "git or repository not available")
    if args.smoke:
        from elliptic_gnn.infrastructure.gpu_smoke import run_gpu_smoke

        for c in run_gpu_smoke()["checks"]:
            add(f"smoke:{c['check']}", "OK" if c["ok"] else "FAIL", c["detail"])
    failed = any(c["status"] == "FAIL" for c in checks)
    text = "\n".join(f"[{c['status']:<4}] {c['check']}: {c['detail']}" for c in checks)
    _emit(args, {"ok": not failed, "checks": checks}, text + ("\nRESULT: FAIL" if failed else "\nRESULT: OK"))
    return EXIT_FAILED if failed else EXIT_OK


def cmd_config_validate(args: argparse.Namespace) -> int:
    path = Path(args.path) if args.path else _root(args) / DEFAULT_CONFIG
    cfg = load_research_config(path)
    _emit(
        args,
        {"ok": True, "path": str(path), "config_hash": config_hash(cfg)},
        f"OK: {path} is a valid project configuration (config_hash {config_hash(cfg)})",
    )
    return EXIT_OK


def cmd_config_hash(args: argparse.Namespace) -> int:
    path = Path(args.path)
    obj: Any
    if args.kind == "project":
        obj = load_research_config(path)
    elif args.kind == "protocol":
        obj = load_protocol(path)
    elif args.kind == "matrix":
        obj = load_matrix(path)
    else:
        obj = load_yaml(path)
    digest = config_hash(obj)
    _emit(args, {"path": str(path), "kind": args.kind, "sha256": digest}, digest)
    return EXIT_OK


def cmd_protocol_validate(args: argparse.Namespace) -> int:
    root, cfg = _project_config(args)
    proto_path = Path(args.protocol) if args.protocol else root / cfg.protocol_file
    matrix_path = Path(args.matrix) if args.matrix else root / cfg.experiment_matrix_file
    proto = load_protocol(proto_path)
    matrix = load_matrix(matrix_path)
    errors = cross_validate(proto, matrix)
    suite = matrix.experiment_suite()
    payload = {
        "ok": not errors,
        "protocol_version": proto.version,
        "matrix_version": matrix.version,
        "status": proto.status,
        "frozen": proto.frozen,
        "training_runs": matrix.totals.training_runs,
        "experiment_specs": len(suite.experiments),
        "errors": errors,
    }
    text = (
        f"protocol {proto.version} ({proto.status}, frozen={proto.frozen}); matrix {matrix.version}; "
        f"{matrix.totals.training_runs} training runs; {len(suite.experiments)} experiment specs"
    )
    if errors:
        text += "\nFAILED:\n" + "\n".join(f"  - {e}" for e in errors)
    else:
        text += "\nOK"
    _emit(args, payload, text)
    return EXIT_FAILED if errors else EXIT_OK


def cmd_ledger_status(args: argparse.Namespace) -> int:
    root, cfg = _project_config(args)
    db = Path(args.db) if args.db else root / cfg.artifacts.ledger_db
    if not db.is_file():
        _emit(
            args,
            {"initialised": False, "db": str(db), "counts": {}},
            f"ledger not initialised: {db} does not exist (no runs recorded)",
        )
        return EXIT_OK
    from elliptic_gnn.infrastructure.ledger import Ledger

    with Ledger(db) as ledger:
        counts = ledger.status_counts()
    text = f"ledger {db}\n" + "\n".join(f"  {k:<10} {v}" for k, v in counts.items())
    _emit(args, {"initialised": True, "db": str(db), "counts": counts}, text)
    return EXIT_OK


def cmd_artifacts_verify(args: argparse.Namespace) -> int:
    from elliptic_gnn.infrastructure.artifacts import ArtifactStore

    run_dir = Path(args.run_dir)
    if not run_dir.is_dir():
        print(f"FAILED: run directory not found: {run_dir}", file=sys.stderr)
        return EXIT_FAILED
    report = ArtifactStore(run_dir.parent).verify(run_dir)
    payload = {
        "ok": report.ok,
        "checked": report.checked,
        "missing": report.missing,
        "hash_mismatch": report.hash_mismatch,
        "size_mismatch": report.size_mismatch,
        "unlisted": report.unlisted,
        "error": report.error,
    }
    lines = [f"{'OK' if report.ok else 'FAILED'}: {report.checked} file(s) checked in {run_dir}"]
    for name in ("missing", "hash_mismatch", "size_mismatch", "unlisted"):
        for item in getattr(report, name):
            lines.append(f"  {name}: {item}")
    if report.error:
        lines.append(f"  error: {report.error}")
    _emit(args, payload, "\n".join(lines))
    return EXIT_OK if report.ok else EXIT_FAILED


def cmd_test_lock_status(args: argparse.Namespace) -> int:
    from elliptic_gnn.infrastructure.test_access import TestAccessGuard

    root, cfg = _project_config(args)
    policy = cfg.test_access
    from elliptic_gnn.infrastructure.paths import audit_log_path

    guard = TestAccessGuard(
        root,
        audit_log_path(root, policy.audit_log),
        root / policy.campaign_registry,
        campaigns_allowed=policy.campaigns_allowed,
    )
    st = guard.status()
    text = (
        f"state: {st['state']}\nrequired phase: {st['required_phase']}\n"
        f"campaigns executed: {st['campaigns_executed']} / {st['campaigns_allowed']}\n"
        f"audit entries: {st['audit_entries']}"
    )
    _emit(args, st, text)
    return EXIT_OK


def _pipeline(args: argparse.Namespace) -> Any:
    from elliptic_gnn.data.pipeline import Phase2Pipeline

    return Phase2Pipeline(_root(args))


def cmd_data_status(args: argparse.Namespace) -> int:
    st = _pipeline(args).status()
    text = "\n".join(f"{k}: {v}" for k, v in st.items())
    _emit(args, st, text)
    return EXIT_OK


def cmd_data_download(args: argparse.Namespace) -> int:
    out = _pipeline(args).download()
    _emit(args, out, f"downloaded and extracted; archive sha256 {out['archive_sha256']}")
    return EXIT_OK


def cmd_data_validate(args: argparse.Namespace) -> int:
    rep = _pipeline(args).validate()
    lines = [
        f"{rep.status}: {len(rep.checks)} checks, {len(rep.failed())} failed (integrity-only access, audited)"
    ]
    lines += [f"  FAIL {c.name}: observed {c.observed}, expected {c.expected}" for c in rep.failed()]
    _emit(args, rep.model_dump(mode="json"), "\n".join(lines))
    return EXIT_OK if rep.status == "PASSED" else EXIT_FAILED


def cmd_data_manifest(args: argparse.Namespace) -> int:
    pipe = _pipeline(args)
    if args.verify:
        problems = pipe.verify_dataset_manifest()
        _emit(
            args,
            {"ok": not problems, "problems": problems},
            "OK: dataset manifest and files intact" if not problems else "FAILED:\n" + "\n".join(problems),
        )
        return EXIT_OK if not problems else EXIT_FAILED
    m = pipe.build_manifest(rebuild=args.rebuild)
    _emit(
        args, {"manifest_sha256": m.manifest_sha256}, f"dataset manifest written (sha256 {m.manifest_sha256})"
    )
    return EXIT_OK


def cmd_data_feature_mapping(args: argparse.Namespace) -> int:
    fm = _pipeline(args).feature_mapping()
    text = f"TX mapping: {fm.tx_mapping_status}\n" + "\n".join(
        f"  {s.name}: {s.feature_count} features, {s.verification_status}, semantics {s.semantic_status}"
        for s in fm.feature_sets
    )
    _emit(args, fm.model_dump(mode="json"), text)
    return EXIT_OK if fm.tx_mapping_status != "FAILED" else EXIT_FAILED


def cmd_data_split_validate(args: argparse.Namespace) -> int:
    pm = _pipeline(args).split_validate()
    text = "partitions OK\n" + "\n".join(
        f"  {p.fold:5} {p.role:5} steps {p.steps.start}-{p.steps.end}: {p.n_transactions} transactions"
        for p in pm.partitions
    )
    _emit(args, pm.model_dump(mode="json"), text)
    return EXIT_OK


def cmd_data_eda(args: argparse.Namespace) -> int:
    out = _pipeline(args).eda()
    t = out["totals"]
    _emit(
        args, out, f"development EDA (steps 1-34): {t['transactions']} transactions, {t['labelled']} labelled"
    )
    return EXIT_OK


def _graph(args: argparse.Namespace) -> Any:
    from elliptic_gnn.graphs.pipeline import GraphPipeline

    if getattr(args, "include_test", False):
        GraphPipeline(_root(args)).refuse_test_graph()
    return GraphPipeline(_root(args))


def cmd_graph_status(args: argparse.Namespace) -> int:
    st = _graph(args).status()
    _emit(args, st, "\n".join(f"{k}: {v}" for k, v in st.items()))
    return EXIT_OK


def cmd_graph_build(args: argparse.Namespace) -> int:
    out = _graph(args).build()
    c, r = out["construction"]["totals"], out["resources"]
    text = (
        f"built development graphs: {c['snapshots']} snapshots, {c['nodes']} nodes, {c['edges']} edges; "
        f"artifacts written {r['artifacts_written']}, reused {r['artifacts_reused_from_cache']}; "
        f"wall {r['wall_time_s']:.1f}s"
    )
    _emit(args, out, text)
    return EXIT_OK


def cmd_graph_validate(args: argparse.Namespace) -> int:
    res = _graph(args).validate()
    failed = [k for k, v in res["checks"].items() if not v]
    _emit(
        args, res, f"{res['status']}: {len(res['checks'])} checks" + (f"; failed: {failed}" if failed else "")
    )
    return EXIT_OK if res["status"] == "PASSED" else EXIT_FAILED


def cmd_graph_manifest(args: argparse.Namespace) -> int:
    pipe = _graph(args)
    problems = pipe.store.verify_all()
    _emit(
        args,
        {"ok": not problems, "artifacts": len(pipe.store.index), "problems": problems},
        f"{'OK' if not problems else 'FAILED'}: {len(pipe.store.index)} graph artifacts verified"
        + ("" if not problems else "\n" + "\n".join(problems)),
    )
    return EXIT_OK if not problems else EXIT_FAILED


def cmd_graph_proxies(args: argparse.Namespace) -> int:
    pipe = _graph(args)
    ps = pipe._read("proxy_scaler_manifest.json")["proxy_scalers"]
    text = "\n".join(
        f"{p['fold']}/{p['feature_set']}: proxy scaler {p['proxy_scaler_hash'][:12]}, "
        f"zero-norm pairs {p['zero_norm_pairs']}"
        for p in ps
    )
    _emit(args, ps, text)
    return EXIT_OK


def cmd_graph_perturb(args: argparse.Namespace) -> int:
    pipe = _graph(args)
    pm = pipe._read("perturbation_manifest.json")
    text = "\n".join(
        f"{c['condition']}: {c['status']} (pooled {c['pooled_realised_ratio']:.3f})" for c in pm["conditions"]
    )
    _emit(args, pm["conditions"], text)
    return EXIT_OK


def cmd_graph_leakage_check(args: argparse.Namespace) -> int:
    res = _graph(args).leakage_check()
    text = (
        res["status"]
        + "\n"
        + "\n".join(
            f"  {k}: {'PASS' if v['passed'] else 'FAIL'} - {v['detail']}" for k, v in res["sentinels"].items()
        )
    )
    _emit(args, res, text)
    return EXIT_OK if res["status"] == "PASSED" else EXIT_FAILED


from elliptic_gnn.models.config import MODEL_ALIASES  # noqa: E402 - light import (pydantic only)

MODEL_STATUS = {
    "rf": "implemented (Phase 4)",
    "xgb": "implemented (Phase 4)",
    "mlp": "implemented (Phase 4)",
    "sage": "implemented (Phase 4)",
    "dirsage": "implemented (Phase 4)",
    "dirsage_g": "implemented (Phase 5)",
    "ra_dirsage": "implemented (Phase 5; proposed model)",
    "ri_dirsage_g": "implemented (Phase 5; reliability-input control)",
    "sp_dirsage": "implemented (Phase 5; shuffled-proxy control)",
    "dirsage_uniform": "implemented (Phase 5; masked-uniform fusion control, E-UNI, D-69)",
}


def cmd_models_list(args: argparse.Namespace) -> int:
    _emit(args, MODEL_STATUS, "\n".join(f"{k:14} {v}" for k, v in MODEL_STATUS.items()))
    return EXIT_OK


def cmd_models_describe(args: argparse.Namespace) -> int:
    from elliptic_gnn.models.describe import describe_model

    info = describe_model(args.model_id)
    _emit(args, info, json.dumps(info, indent=2, sort_keys=True))
    return EXIT_OK


def cmd_models_validate(args: argparse.Namespace) -> int:
    from elliptic_gnn.training.architecture_sentinels import architecture_sentinels
    from elliptic_gnn.training.sentinels import model_layer_sentinels

    res = {**model_layer_sentinels(), **architecture_sentinels()}
    ok = all(r["passed"] for r in res.values())
    _emit(
        args,
        res,
        ("PASSED" if ok else "FAILED")
        + "\n"
        + "\n".join(f"  {k}: {'PASS' if v['passed'] else 'FAIL'} - {v['detail']}" for k, v in res.items()),
    )
    return EXIT_OK if ok else EXIT_FAILED


def json_safe(obj: Any) -> Any:
    """Non-finite floats as strings ("+inf", "-inf", "nan") for display.

    A NO_FEASIBLE_NONTRIVIAL low-FPR threshold is +inf by design (THRESHOLD_SELECTION); canonical JSON
    refuses non-finite numbers.
    """
    if isinstance(obj, float) and not math.isfinite(obj):
        return "nan" if math.isnan(obj) else ("+inf" if obj > 0 else "-inf")
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [json_safe(v) for v in obj]
    return obj


def cmd_models_synthetic_check(args: argparse.Namespace) -> int:
    import tempfile

    from elliptic_gnn.models.config import canonical_model_id
    from elliptic_gnn.training.engine import TrainingFailureError
    from elliptic_gnn.training.runner import run_synthetic_check

    default = ["rf", "xgb", "mlp", "sage", "dirsage", "dirsage_g", "ra_dirsage", "ri_dirsage_g", "sp_dirsage"]
    if args.phase == 4:
        default = default[:5]
    elif args.phase == 5:
        default = [*default[5:], "dirsage_uniform"]
    models = [canonical_model_id(args.model)] if args.model else default
    if args.device == "cuda" and "rf" in models and args.model is None:
        models.remove("rf")  # RF has no GPU path
    results: list[dict[str, Any]] = []
    lines: list[str] = []
    with tempfile.TemporaryDirectory() as d:
        for m in models:
            try:
                r = run_synthetic_check(m, Path(d), device=args.device)
            except (
                TrainingFailureError
            ) as exc:  # recorded as FAILED in the synthetic ledger; reported, never hidden
                results.append({"model_id": m, "device": args.device, "status": "FAILED", "reason": str(exc)})
                lines.append(f"{m:8} {args.device:4} FAILED: {exc}")
                continue
            r.pop("threshold_metrics", None)
            r["status"] = "PASSED"
            results.append(json_safe(r))
            lines.append(
                f"{m:8} {args.device:4} synthetic val AP {r['val_pooled_ap']:.3f} (not a research result); "
                f"reload diff {r['reload_max_abs_score_diff']:.1e}; ledger {r['ledger_status']}"
            )
    _emit(args, results, "\n".join(lines))
    return EXIT_OK if all(r["status"] == "PASSED" for r in results) else EXIT_FAILED


def cmd_models_math_check(args: argparse.Namespace) -> int:
    from elliptic_gnn.models.gnn.selfcheck import architecture_math_checks

    res = architecture_math_checks()
    ok = all(r["passed"] for r in res.values())
    _emit(
        args,
        res,
        ("PASSED" if ok else "FAILED")
        + "\n"
        + "\n".join(f"  {k}: {'PASS' if v['passed'] else 'FAIL'} - {v['detail']}" for k, v in res.items()),
    )
    return EXIT_OK if ok else EXIT_FAILED


def cmd_models_parameters(args: argparse.Namespace) -> int:
    from elliptic_gnn.models.describe import parameter_table

    table = parameter_table(args.feature_set, args.hidden)
    text = "\n".join(
        (
            f"{m:16} total {r['total']:>7,}  message-passing {r['message_passing_layers']:>7,} "
            f" gates {r['gates']:>4}"
        )
        for m, r in table.items()
    )
    _emit(args, table, text)
    return EXIT_OK


def cmd_statistics_calibrate(args: argparse.Namespace) -> int:
    from elliptic_gnn.statistics.calibration import simulate_calibration

    r = simulate_calibration(
        trials=args.trials, n_resamples=args.resamples, effect=args.effect, seed=args.seed
    ).as_dict()
    _emit(
        args,
        r,
        f"synthetic calibration (not a research result): effect {r['effect']}, {r['trials']} trials, "
        f"B = {r['n_resamples']}: reject SAP {r['reject_sap']:.3f}, centred {r['reject_centered']:.3f} "
        f"(MC SE {r['monte_carlo_se']:.3f})",
    )
    return EXIT_OK


def cmd_metrics_validate(args: argparse.Namespace) -> int:
    from elliptic_gnn.evaluation.selfcheck import metric_checks

    res = metric_checks()
    ok = all(r["passed"] for r in res.values())
    _emit(
        args,
        res,
        ("PASSED" if ok else "FAILED")
        + "\n"
        + "\n".join(f"  {k}: {'PASS' if v['passed'] else 'FAIL'}" for k, v in res.items()),
    )
    return EXIT_OK if ok else EXIT_FAILED


def cmd_statistics_validate(args: argparse.Namespace) -> int:
    from elliptic_gnn.evaluation.selfcheck import statistics_checks

    res = statistics_checks()
    ok = all(r["passed"] for r in res.values())
    _emit(
        args,
        res,
        ("PASSED" if ok else "FAILED")
        + "\n"
        + "\n".join(f"  {k}: {'PASS' if v['passed'] else 'FAIL'}" for k, v in res.items()),
    )
    return EXIT_OK if ok else EXIT_FAILED


# ---------------------------------------------------------------- research (Phase 6A: plan, dry run)
PILOT_AUTHORIZATION_FILE = Path("configs") / "authorizations" / "pilot_authorization.json"


def cmd_research_plan_validate(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.pilot import load_pilot_plan
    from elliptic_gnn.experiments.plan import load_plan

    root = _root(args)
    plan = load_plan(root)
    pilot = load_pilot_plan(root)
    problems = pilot.check_against(plan)
    summary = {**plan.summary(), "pilot_plan_sha256": pilot.plan_sha256, "problems": problems}
    text = (
        f"plan {summary['plan_sha256'][:12]}: {summary['training_jobs']} training, "
        f"{summary['reuse_jobs']} reuse, "
        f"{summary['inference_jobs_development']} development inference jobs; pilot plan "
        f"{pilot.plan_sha256[:12]} {'consistent' if not problems else 'INCONSISTENT'}"
    )
    _emit(args, summary, text)
    return EXIT_OK if not problems else EXIT_FAILED


def cmd_research_expand(args: argparse.Namespace) -> int:
    from dataclasses import asdict

    from elliptic_gnn.experiments.plan import load_plan

    plan = load_plan(_root(args))
    payload = {"summary": plan.summary(), "jobs": [asdict(j) for j in plan.jobs]}
    if args.out:
        Path(args.out).write_text(json.dumps(payload, indent=1), encoding="utf-8")
    _emit(args, payload["summary"], json.dumps(payload["summary"], indent=2))
    return EXIT_OK


def cmd_research_pilot_plan(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.pilot import load_pilot_plan

    pilot = load_pilot_plan(_root(args))
    nd = pilot.neural_defaults
    lines = [
        f"pilot plan {pilot.plan_sha256} ({pilot.status}); "
        f"{pilot.data_scope.fold}/{pilot.data_scope.feature_set}"
    ]
    for r in pilot.runs:
        cfg = r.config or {k: nd[k] for k in ("hidden_dim", "lr", "dropout", "weight_decay")}
        cap = (
            "trees 500"
            if r.model == "rf"
            else ("rounds <= 2000" if r.model == "xgb" else f"epochs <= {nd['max_epochs']}")
        )
        lines.append(f"  {r.run:2} {r.model:13} {r.tag:12} {r.device:4} seed {pilot.seed} {cap}  {cfg}")
    _emit(args, pilot.model_dump(mode="json") | {"plan_sha256": pilot.plan_sha256}, "\n".join(lines))
    return EXIT_OK


def _pilot_guard(root: Path) -> Any:
    """Guard over the sealed pilot authorisation with budget and completions counted from the ledger."""
    from elliptic_gnn.experiments.pilot_runner import current_context, load_authorization, pilot_jobs
    from elliptic_gnn.training.pilot_authorization import PilotGuard

    auth = load_authorization(root)
    if auth is None:
        return None
    return PilotGuard(auth, current_context(root, pilot_jobs(root)))


def cmd_research_pilot_authorize(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.pilot_runner import create_authorization, load_authorization

    root = _root(args)
    path = create_authorization(root, args.statement, valid_hours=args.valid_hours)
    auth = load_authorization(root)
    assert auth is not None
    _emit(
        args,
        auth.model_dump(mode="json"),
        f"pilot authorisation written: {path.relative_to(root).as_posix()} "
        f"(sha256 {auth.authorization_sha256[:12]}, plan {auth.pilot_plan_sha256[:12]}, "
        f"{len(auth.allowed_job_ids or [])} jobs, expires {auth.expires_at})",
    )
    return EXIT_OK


def cmd_research_pilot_run(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.pilot_runner import run_job

    code, summary = run_job(_root(args), args.job)
    _emit(args, summary, json.dumps(summary, default=str))
    return code


def cmd_research_pilot_execute(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.pilot_runner import execute_pilot

    res = execute_pilot(_root(args), timeout_s=args.timeout)
    _emit(args, res, "\n".join(json.dumps(r, default=str) for r in res))
    return EXIT_FAILED if any(r.get("status") == "FAILED_SYSTEMIC" for r in res) else EXIT_OK


def cmd_research_pilot_status(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.pilot_runner import summarise_pilot

    rep = summarise_pilot(_root(args))
    lines = [
        f"consumed training runs {rep['consumed_training_runs']}, inference evaluations "
        f"{rep['consumed_inference_evals']}; ledger {rep['status_counts']}"
    ]
    for j in rep["jobs"]:
        st = ", ".join(a["status"] for a in j["attempts"]) or "not attempted"
        lines.append(f"  {j['job']:7} {st:13} {j['job_id']}")
    _emit(args, rep, "\n".join(lines))
    return EXIT_OK


def cmd_research_pilot_close(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.pilot_runner import close_authorization

    auth = close_authorization(_root(args), args.reason, revoke=not args.no_revoke)
    _emit(
        args,
        auth.model_dump(mode="json"),
        f"pilot authorisation closed at {auth.closed_at} (revoked {auth.revoked})",
    )
    return EXIT_OK


def cmd_research_freeze_compare(args: argparse.Namespace) -> int:
    from elliptic_gnn.config.freeze import FREEZE_MANIFEST, build_freeze_manifest, compare_freeze_records

    root = _root(args)
    old = json.loads((root / args.old).read_text(encoding="utf-8"))
    new_path = root / FREEZE_MANIFEST
    new = (
        json.loads(new_path.read_text(encoding="utf-8"))
        if new_path.is_file()
        else build_freeze_manifest(root)
    )
    rep = compare_freeze_records(old, new)
    _emit(
        args,
        rep,
        f"scientifically equivalent: {rep['scientifically_equivalent']}; {rep['implementation_only']}",
    )
    return EXIT_OK if rep["scientifically_equivalent"] else EXIT_FAILED


def cmd_research_campaign_plan_validate(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.hpo_campaign import plan_readiness

    rep = plan_readiness(_root(args), args.campaign)
    text = (
        f"{'PASSED' if rep['passed'] else 'FAILED'}: {rep['jobs']} jobs {rep['by_model']}; guard-ok "
        f"{rep['guard_authorizable_in_memory']}; unique destinations {rep['unique_destinations']}; problems "
        f"{rep['problems'][:5]}"
    )
    _emit(args, rep, text)
    return EXIT_OK if rep["passed"] else EXIT_FAILED


def _campaign_job_ids(root: Path, campaign: str, max_candidates: int | None) -> list[str] | None:
    if max_candidates is None:
        return None
    from elliptic_gnn.experiments.hpo_campaign import hpo_specs

    return [
        s.job.job_id
        for s in hpo_specs(root, campaign)
        if int(s.job.config_ref.split(":")[2]) < max_candidates
    ]


def cmd_research_campaign_authorize(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.campaign_runner import (
        create_campaign_authorization,
        load_campaign_authorization,
    )

    root = _root(args)
    path = create_campaign_authorization(
        root,
        args.campaign,
        args.phase,
        approval_statement=args.statement,
        approval_reference=args.reference,
        job_ids=_campaign_job_ids(root, args.campaign, args.max_candidates),
        valid_hours=args.valid_hours,
    )
    auth = load_campaign_authorization(root, args.campaign)
    assert auth is not None
    shown = path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)
    _emit(
        args,
        auth.model_dump(mode="json"),
        f"campaign authorisation written: {shown} (sha256 {auth.authorization_sha256[:12]}, "
        f"{len(auth.allowed_job_ids)} jobs, expires {auth.expires_at})",
    )
    return EXIT_OK


def cmd_research_campaign_dry_run(args: argparse.Namespace) -> int:
    from collections import Counter

    from elliptic_gnn.experiments.campaign_runner import (
        LEDGER_FILE,
        _authorized_specs,
        campaign_context,
        campaign_hashes,
    )
    from elliptic_gnn.infrastructure.ledger import Ledger
    from elliptic_gnn.training.campaign_authorization import CampaignAuthorizationError, CampaignGuard

    root = _root(args)
    auth, specs = _authorized_specs(root, args.campaign)
    h = campaign_hashes(root)
    with Ledger(root / LEDGER_FILE) as ledger:
        guard = CampaignGuard(auth, campaign_context(root, ledger, specs, h))
    decisions: Counter[str] = Counter()
    for s in specs:
        try:
            guard.authorize_job(s.job, s.config_hash)
            decisions["WOULD_EXECUTE"] += 1
        except CampaignAuthorizationError as exc:
            decisions[exc.code] += 1
    payload = {"jobs": len(specs), "decisions": dict(decisions), "training_performed": False}
    _emit(args, payload, f"campaign dry run: {len(specs)} jobs; {dict(decisions)}; nothing executed")
    return EXIT_OK


def cmd_research_campaign_execute(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.campaign_runner import execute_campaign

    res = execute_campaign(_root(args), args.campaign, timeout_s=args.timeout)
    _emit(args, res, "\n".join(json.dumps(r, default=str) for r in res))
    return EXIT_FAILED if any(r.get("status") == "FAILED_SYSTEMIC" for r in res) else EXIT_OK


def cmd_research_campaign_run(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.campaign_runner import run_campaign_job

    code, summary = run_campaign_job(_root(args), args.campaign, args.job)
    _emit(args, summary, json.dumps(summary, default=str))
    return code


def cmd_research_campaign_status(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.campaign_runner import campaign_status

    rep = campaign_status(_root(args), args.campaign)
    _emit(args, rep, f"{args.campaign}: {rep['counts']}; revoked {rep['revoked']}")
    return EXIT_OK


def cmd_research_campaign_audit(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.hpo_campaign import audit_campaign

    rep = audit_campaign(_root(args), args.campaign)
    lines = ["PASSED" if rep["passed"] else "FAILED"]
    lines += [f"  {k}: {'PASS' if v['passed'] else 'FAIL'} - {v['detail']}" for k, v in rep["checks"].items()]
    _emit(args, rep, "\n".join(lines))
    return EXIT_OK if rep["passed"] else EXIT_FAILED


def cmd_research_hpo_select(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.hpo_campaign import write_selection_manifest

    root = _root(args)
    path, body = write_selection_manifest(root, args.campaign)
    lines = [f"selection manifest written: {path.name} (sha256 {body['manifest_sha256'][:12]})"]
    for m, e in body["models"].items():
        lines.append(
            f"  {m:11} {e['status']:16} raw {e['raw_highest_candidate']} -> {e['selected_candidate']}"
        )
    _emit(args, body, "\n".join(lines))
    return EXIT_OK if all(e["status"] == "SELECTED" for e in body["models"].values()) else EXIT_FAILED


def cmd_research_reuse_audit(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.hpo_campaign import reuse_audit

    rep = reuse_audit(_root(args), args.campaign)
    lines = [f"eligible reuses {rep['eligible']}/{rep['planned']}"]
    lines += [f"  {m:11} {v['status']} {v['reasons']}" for m, v in rep["models"].items()]
    _emit(args, rep, "\n".join(lines))
    return EXIT_OK


def cmd_research_campaign_close(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.campaign_runner import close_campaign_authorization

    auth = close_campaign_authorization(_root(args), args.campaign, args.reason)
    _emit(
        args,
        auth.model_dump(mode="json"),
        f"campaign authorisation closed at {auth.closed_at} (revoked {auth.revoked})",
    )
    return EXIT_OK


def cmd_research_numerical_assess(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.numerical_validation import synthetic_assessment

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rep = synthetic_assessment(out / "checkpoints", epochs=args.epochs, repeats=args.repeats)
    (out / "numerical_validation_synthetic.json").write_text(
        json.dumps(canonicalize(rep), indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    lines = [
        f"evidence supports the v1.0.2 policy: {rep['evidence_supports_policy']}",
        f"natural variability max |diff| {rep['natural_variability_max_abs']:.3e}; "
        f"strict paths {rep['strict_paths_natural_max_abs']:.3e}; "
        f"injected cases as expected: {rep['all_injected_cases_classified_as_expected']}",
    ]
    for k, r in rep["results"].items():
        lines.append(
            f"  {k:16} {r['policy']:26} repeat {r['repeated_inference_without_reload_max_abs']:.2e} "
            f"reload {r['reload_inference_max_abs']:.2e} cpu-roundtrip {r['cpu_roundtrip_max_abs_logit']:.2e}"
        )
    _emit(args, rep, "\n".join(lines))
    return EXIT_OK if rep["evidence_supports_policy"] else EXIT_FAILED


def cmd_research_compatibility_build(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.cross_version import write_compatibility_record

    path = write_compatibility_record(_root(args))
    body = json.loads(path.read_text(encoding="utf-8"))
    _emit(args, body, f"compatibility record written: {path.name} (sha256 {body['record_sha256'][:12]})")
    return EXIT_OK


def cmd_research_compatibility_verify(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.cross_version import verify_compatibility

    rep = verify_compatibility(_root(args))
    _emit(args, rep, f"{'PASSED' if rep['passed'] else 'FAILED'}: {rep}")
    return EXIT_OK if rep["passed"] else EXIT_FAILED


def cmd_research_continuation_authorize(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.hpo_continuation import (
        create_continuation_authorization,
        load_continuation,
    )

    root = _root(args)
    path = create_continuation_authorization(
        root,
        args.parent,
        args.continuation,
        approval_statement=args.statement,
        approval_reference=args.reference,
        recovery_job_id=args.recovery_job,
        allow_replacement=not args.no_replacement,
        valid_hours=args.valid_hours,
    )
    auth = load_continuation(root, args.continuation)
    assert auth is not None
    _emit(
        args,
        auth.model_dump(mode="json"),
        f"continuation authorisation written: {path.relative_to(root).as_posix()} "
        f"(sha256 {auth.authorization_sha256[:12]}, {len(auth.allowed_job_ids)} never-attempted jobs, "
        f"recovery {auth.recovery.job_id if auth.recovery else None}, "
        f"max training runs {auth.max_training_runs})",
    )
    return EXIT_OK


def cmd_research_continuation_dry_run(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.hpo_continuation import continuation_dry_run

    rep = continuation_dry_run(_root(args), args.continuation)
    _emit(
        args,
        rep,
        f"continuation dry run: {rep['decisions']}; other jobs refused "
        f"{rep['other_jobs_refused']}/{rep['other_jobs']}; nothing executed",
    )
    return EXIT_OK


def cmd_research_campaign_recover(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.hpo_continuation import assess_recovery

    code, body = assess_recovery(_root(args), args.continuation)
    summary = {
        k: body.get(k) for k in ("status", "code", "reason", "job_id", "original_attempt_id", "record_sha256")
    }
    if "validation" in body:
        v = body["validation"]
        summary["max_abs_diff_any_comparison"] = v.get("max_abs_diff_any_comparison")
        summary["tolerance"] = v.get("tolerance")
        summary["reason"] = v.get("reason")
    _emit(args, body, json.dumps(summary, default=str))
    return code


def cmd_research_continuation_execute(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.hpo_continuation import execute_continuation

    res = execute_continuation(_root(args), args.continuation, timeout_s=args.timeout)
    _emit(args, res, "\n".join(json.dumps(r, default=str) for r in res))
    bad = ("FAILED_SYSTEMIC", "FAILED_TIMEOUT", "REVIEW_REQUIRED")
    return EXIT_FAILED if any(r.get("status") in bad for r in res) else EXIT_OK


def cmd_research_continuation_run(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.hpo_continuation import run_continuation_job

    code, summary = run_continuation_job(
        _root(args), args.continuation, args.job, replacement=args.replacement
    )
    _emit(args, summary, json.dumps(summary, default=str))
    return code


def cmd_research_continuation_status(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.hpo_continuation import continuation_status

    rep = continuation_status(_root(args), args.continuation)
    _emit(
        args,
        rep,
        f"{args.continuation}: completed {rep['completed']}/{rep['allowed_jobs']}; training runs "
        f"{rep['consumed_training_runs']}/{rep['max_training_runs']}; recovery {rep['recovery_status']}; "
        f"replacement attempts {rep['replacement_attempts']}; revoked {rep['revoked']}",
    )
    return EXIT_OK


def cmd_research_continuation_close(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.hpo_continuation import close_continuation

    auth = close_continuation(_root(args), args.continuation)
    _emit(
        args,
        auth.model_dump(mode="json"),
        f"continuation closed at {auth.closed_at} (revoked {auth.revoked})",
    )
    return EXIT_OK


def cmd_research_historical_inventory(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.cross_version import historical_inventory

    root = _root(args)
    inv = historical_inventory(root)
    if args.compare:
        old = json.loads(Path(args.compare).read_text(encoding="utf-8"))
        changed = sorted(
            k for k in set(old["files"]) | set(inv["files"]) if old["files"].get(k) != inv["files"].get(k)
        )
        removed = sorted(set(old["files"]) - set(inv["files"]))
        ledger_ok = all(inv["ledger"]["attempts"].get(a) == s for a, s in old["ledger"]["attempts"].items())
        rep: dict[str, Any] = {
            "unchanged": not [c for c in changed if c in old["files"]] and ledger_ok,
            "modified_or_removed": [c for c in changed if c in old["files"]],
            "removed": removed,
            "added": sorted(set(inv["files"]) - set(old["files"])),
            "historical_ledger_attempts_unchanged": ledger_ok,
        }
        _emit(
            args,
            rep,
            f"historical artifacts unchanged: {rep['unchanged']}; modified {rep['modified_or_removed'][:5]}; "
            f"added {len(rep['added'])}; ledger attempts unchanged {ledger_ok}",
        )
        return EXIT_OK if rep["unchanged"] else EXIT_FAILED
    if args.out:
        Path(args.out).write_text(json.dumps(inv, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    _emit(args, inv, f"{len(inv['files'])} files; {len(inv['ledger']['attempts'])} ledger attempts")
    return EXIT_OK


def cmd_research_main_plan_validate(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.main_campaign import main_plan_readiness

    rep = main_plan_readiness(_root(args), args.campaign, args.phase)
    _emit(
        args,
        rep,
        f"{'PASSED' if rep['passed'] else 'FAILED'}: {rep['training_specs']}/{rep['plan_training_jobs']} "
        f"training specs, {rep['reuse_eligible']}/{rep['reuse_specs']} reuses eligible, "
        f"{rep['logical_slots']} logical slots; "
        f"by feature set {rep['by_feature_set']}; problems {rep['problems'][:5]}; no model executed",
    )
    return EXIT_OK if rep["passed"] else EXIT_FAILED


def cmd_research_main_authorize(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.main_campaign import create_main_authorization, load_main_authorization

    root = _root(args)
    jobs = [j for j in args.jobs.split(",") if j] if args.jobs else None
    slots = [s for s in args.reuse_slots.split(",") if s] if args.reuse_slots is not None else None
    path = create_main_authorization(
        root,
        args.campaign,
        args.phase,
        approval_statement=args.statement,
        approval_reference=args.reference,
        job_ids=jobs,
        reuse_slot_ids=slots,
        valid_hours=args.valid_hours,
    )
    auth = load_main_authorization(root, args.campaign)
    assert auth is not None
    _emit(
        args,
        auth.model_dump(mode="json"),
        f"main-campaign authorisation written: {path.relative_to(root).as_posix()} (sha256 "
        f"{auth.authorization_sha256[:12]}, {len(auth.allowed_job_ids)} training jobs, "
        f"{len(auth.reuse_slots)} "
        f"reuse slots, expires {auth.expires_at})",
    )
    return EXIT_OK


def cmd_research_main_dry_run(args: argparse.Namespace) -> int:
    from collections import Counter

    from elliptic_gnn.experiments.main_campaign import destination, guard_for
    from elliptic_gnn.training.campaign_authorization import CampaignAuthorizationError

    guard, auth, specs, _, _ = guard_for(_root(args), args.campaign)
    by_id = {s.job.job_id: s for s in specs}
    decisions: Counter[str] = Counter()
    for jid in auth.allowed_job_ids:
        s = by_id[jid]
        try:
            guard.authorize_train(s.job, s.config_hash, destination(s))
            decisions["WOULD_EXECUTE"] += 1
        except CampaignAuthorizationError as exc:
            decisions[exc.code] += 1
    reuse: Counter[str] = Counter()
    for slot in auth.reuse_slots:
        try:
            guard.authorize_reuse(slot.slot_id)
            reuse["WOULD_REGISTER"] += 1
        except CampaignAuthorizationError as exc:
            reuse[exc.code] += 1
    payload = {"training": dict(decisions), "reuse": dict(reuse), "executes": "nothing"}
    _emit(args, payload, f"main dry run: training {dict(decisions)}; reuse {dict(reuse)}; nothing executed")
    return EXIT_OK


def cmd_research_main_register_reuse(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.main_campaign import register_reuse

    code, out = register_reuse(_root(args), args.campaign, args.slot)
    _emit(args, out, json.dumps(out, default=str))
    return code


def cmd_research_main_execute(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.main_campaign import execute_main

    res = execute_main(_root(args), args.campaign, timeout_s=args.timeout)
    _emit(args, res, "\n".join(json.dumps(r, default=str) for r in res))
    bad = ("FAILED_SYSTEMIC", "FAILED_TIMEOUT", "REVIEW_REQUIRED", "REUSE_INELIGIBLE", "DENIED")
    return EXIT_FAILED if any(r.get("status") in bad for r in res) else EXIT_OK


def cmd_research_main_run(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.main_campaign import run_main_job

    code, summary = run_main_job(_root(args), args.campaign, args.job)
    _emit(args, summary, json.dumps(summary, default=str))
    return code


def cmd_research_main_status(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.main_campaign import main_status

    rep = main_status(_root(args), args.campaign)
    _emit(
        args,
        rep,
        f"{args.campaign}: {rep['counts']}; reuse {rep['reuse_registered']}/{rep['reuse_authorized']}; "
        f"revoked {rep['revoked']}",
    )
    return EXIT_OK


def cmd_research_main_audit(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.main_campaign import audit_main

    rep = audit_main(_root(args), args.campaign)
    lines = ["PASSED" if rep["passed"] else "FAILED"]
    lines += [f"  {k}: {'PASS' if v['passed'] else 'FAIL'} - {v['detail']}" for k, v in rep["checks"].items()]
    lines.append(f"  slots: {rep['slot_status_counts']}")
    _emit(args, rep, "\n".join(lines))
    return EXIT_OK if rep["passed"] else EXIT_FAILED


def cmd_research_main_aggregate(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.main_campaign import write_main_manifests

    root = _root(args)
    paths = write_main_manifests(root, args.campaign)
    body = json.loads(paths["main_development_summary"].read_text(encoding="utf-8"))
    s = body["summary"]
    _emit(
        args,
        body,
        f"main manifests written: {[p.name for p in paths.values()]}; slots {s['slot_status_counts']}; "
        f"eligible {s['eligible_slots']}/{s['slots']}",
    )
    return EXIT_OK if s["eligible_slots"] == s["slots"] else EXIT_FAILED


def cmd_research_main_close(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.main_campaign import close_main_authorization

    auth = close_main_authorization(_root(args), args.campaign)
    _emit(
        args,
        auth.model_dump(mode="json"),
        f"main-campaign authorisation closed at {auth.closed_at} (revoked {auth.revoked})",
    )
    return EXIT_OK


# ---------------------------------------------------------------- FAZ 8 (amendment v1.0.4)
def cmd_research_e2_verify(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.e2_topo import verify_e2_graphs

    rep = verify_e2_graphs(_root(args))
    _emit(
        args,
        rep,
        f"{'PASSED' if rep['passed'] else 'FAILED'}: E2-TOPO graphs; pooled achieved ratio "
        f"{rep.get('pooled_achieved_ratio')}; problems {rep['problems'][:5]}",
    )
    return EXIT_OK if rep["passed"] else EXIT_FAILED


def cmd_research_phase8_plan_validate(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.phase8_campaign import phase8_plan_readiness

    rep = phase8_plan_readiness(_root(args), args.campaign)
    _emit(
        args,
        rep,
        f"{'PASSED' if rep['passed'] else 'FAILED'}: graph builds {rep['graph_builds']}, training specs "
        f"{rep['training_specs']}, robustness specs {rep['robustness_specs']}, "
        f"cost specs {rep['cost_specs']}; "
        f"final checkpoint slots after FAZ 8 {rep['final_checkpoint_slots_after_phase8']}; problems "
        f"{rep['problems'][:5]}; no model executed",
    )
    return EXIT_OK if rep["passed"] else EXIT_FAILED


def cmd_research_phase8_authorize(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.phase8_campaign import (
        create_phase8_authorization,
        load_phase8_authorization,
        phase8_specs,
    )

    root = _root(args)
    if args.ops:
        ops = [o for o in args.ops.split(",") if o]
    else:
        ops = [s.op_id for s in phase8_specs(root, args.campaign) if s.operation == args.operation]
    path = create_phase8_authorization(
        root,
        args.campaign,
        approval_statement=args.statement,
        approval_reference=args.reference,
        op_ids=ops,
        valid_hours=args.valid_hours,
    )
    auth = load_phase8_authorization(root, args.campaign)
    assert auth is not None
    _emit(
        args,
        auth.model_dump(mode="json"),
        f"operations authorisation written: {path.relative_to(root).as_posix()} (sha256 "
        f"{auth.authorization_sha256[:12]}; graph builds {auth.max_graph_builds}, training "
        f"{auth.max_training_runs}, inference {auth.max_inference_evals}; expires {auth.expires_at})",
    )
    return EXIT_OK


def cmd_research_phase8_dry_run(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.phase8_campaign import phase8_dry_run

    rep = phase8_dry_run(_root(args), args.campaign)
    _emit(args, rep, f"FAZ 8 dry run: {rep}; nothing executed")
    return EXIT_OK


def cmd_research_phase8_execute(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.phase8_campaign import execute_phase8

    res = execute_phase8(_root(args), args.campaign, timeout_s=args.timeout)
    _emit(args, res, "\n".join(json.dumps(r, default=str) for r in res))
    bad = ("FAILED_SYSTEMIC", "FAILED_TIMEOUT", "REVIEW_REQUIRED", "DENIED")
    return EXIT_FAILED if any(r.get("status") in bad for r in res) else EXIT_OK


def cmd_research_phase8_run(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.phase8_campaign import run_phase8_op

    code, summary = run_phase8_op(_root(args), args.campaign, args.op)
    _emit(args, summary, json.dumps(summary, default=str))
    return code


def cmd_research_phase8_status(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.phase8_campaign import phase8_status

    rep = phase8_status(_root(args), args.campaign)
    _emit(args, rep, f"{args.campaign}: {rep['counts']}; revoked {rep['revoked']}")
    return EXIT_OK


def cmd_research_phase8_audit(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.phase8_campaign import audit_phase8

    rep = audit_phase8(_root(args), args.campaign)
    lines = ["PASSED" if rep["passed"] else "FAILED"]
    lines += [f"  {k}: {'PASS' if v['passed'] else 'FAIL'} - {v['detail']}" for k, v in rep["checks"].items()]
    lines.append(f"  operations: {rep['status_counts']}")
    _emit(args, rep, "\n".join(lines))
    return EXIT_OK if rep["passed"] else EXIT_FAILED


def cmd_research_phase8_aggregate(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.phase8_campaign import write_phase8_manifests

    root = _root(args)
    paths = write_phase8_manifests(root, args.campaign)
    body = json.loads(paths["phase8_summary"].read_text(encoding="utf-8"))
    counts = body["summary"]["status_counts"]
    ok = all(set(v) <= {"COMPLETED"} for v in counts.values())
    _emit(args, body, f"FAZ 8 manifests written: {[p.name for p in paths.values()]}; operations {counts}")
    return EXIT_OK if ok else EXIT_FAILED


def cmd_research_phase8_close(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.phase8_campaign import close_phase8_authorization

    auth = close_phase8_authorization(_root(args), args.campaign)
    _emit(
        args,
        auth.model_dump(mode="json"),
        f"operations authorisation closed at {auth.closed_at} (revoked {auth.revoked})",
    )
    return EXIT_OK


# ---------------------------------------------------------------- FAZ 9 final test (amendment v1.0.5)
def _test_auth_path(args: argparse.Namespace, root: Path) -> Path:
    if getattr(args, "test_authorization", None):
        return Path(args.test_authorization)
    _, cfg = _project_config(args)
    return root / cfg.test_access.authorization_file


def cmd_research_final_plan_validate(args: argparse.Namespace) -> int:
    from elliptic_gnn.finaltest.plan import final_plan_readiness

    rep = final_plan_readiness(_root(args))
    _emit(
        args,
        rep,
        f"{'PASSED' if rep['passed'] else 'FAILED'}: {rep['clean_specs']} clean + {rep['robustness_specs']} "
        f"robustness = {rep['inference_specs']} inference specs, {rep['graph_operations']} graph operations; "
        f"eligible slots {rep['eligible_checkpoint_slots']}/{rep['design_slots']}, thresholds "
        f"{rep['valid_threshold_dependencies']}/{rep['design_slots']}; problems {rep['problems'][:3]}; "
        "no test data, "
        "no model executed",
    )
    return EXIT_OK if rep["passed"] else EXIT_FAILED


def cmd_research_final_plan_write(args: argparse.Namespace) -> int:
    from elliptic_gnn.finaltest.plan import write_final_plan

    root = _root(args)
    paths = write_final_plan(root, require_complete=not args.allow_incomplete)
    _emit(
        args,
        {k: str(v) for k, v in paths.items()},
        f"final test plan written: {[p.name for p in paths.values()]}",
    )
    return EXIT_OK


def cmd_research_final_sign(args: argparse.Namespace) -> int:
    """Sign a test-access authorisation for the final test plan (the key stays outside the repository)."""
    import hashlib
    from datetime import UTC, datetime, timedelta

    from elliptic_gnn.finaltest.plan import FINAL_DIR, PLAN_MANIFEST, load_final_manifest
    from elliptic_gnn.infrastructure.test_access import (
        AUTHORIZATION_STATEMENT,
        REQUIRED_PHASE,
        load_key,
        sign_authorization,
    )

    root = _root(args)
    out = _test_auth_path(args, root)
    if out.exists():
        _emit(args, {"error": "exists"}, f"{out} exists; a signed authorisation is never overwritten")
        return EXIT_FAILED
    plan = load_final_manifest(root, PLAN_MANIFEST)
    if plan is None:
        _emit(args, {"error": "no plan"}, "final test plan missing")
        return EXIT_FAILED
    now = datetime.now(tz=UTC).replace(microsecond=0)
    signed = sign_authorization(
        {
            "campaign_id": args.campaign,
            "approved_phase": REQUIRED_PHASE,
            "experiment_manifest_sha256": hashlib.sha256(
                (root / FINAL_DIR / PLAN_MANIFEST).read_bytes()
            ).hexdigest(),
            "frozen_config_hashes": plan["frozen_config_hashes"],
            "authorized_by": args.authorized_by,
            "authorized_at": now.isoformat(),
            "expires_at": (now + timedelta(hours=args.valid_hours)).isoformat(),
            "statement": AUTHORIZATION_STATEMENT,
        },
        load_key(Path(args.key), root),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as fh:
        fh.write(json.dumps(signed, indent=2, sort_keys=True) + "\n")
    _emit(args, {"path": str(out)}, f"signed test-access authorisation written: {out}")
    return EXIT_OK


def cmd_research_final_authorize(args: argparse.Namespace) -> int:
    from elliptic_gnn.finaltest.campaign import create_final_authorization, load_final_authorization
    from elliptic_gnn.finaltest.plan import final_specs

    root = _root(args)
    if args.ops:
        ops = [o for o in args.ops.split(",") if o]
    else:
        ops = [sp.op_id for sp in final_specs(root, args.campaign)]
    path = create_final_authorization(
        root,
        args.authorization,
        args.campaign,
        op_ids=ops,
        test_auth=_test_auth_path(args, root),
        approval_statement=args.statement,
        approval_reference=args.reference,
        valid_hours=args.valid_hours,
        continuation_of=args.continuation_of,
    )
    auth = load_final_authorization(root, args.authorization)
    assert auth is not None
    _emit(
        args,
        auth.model_dump(mode="json"),
        f"final-test authorisation written: {path.relative_to(root).as_posix()} "
        f"(graph {auth.max_graph_builds}, inference {auth.max_inference_evals}, expires {auth.expires_at})",
    )
    return EXIT_OK


def cmd_research_final_dry_run(args: argparse.Namespace) -> int:
    from elliptic_gnn.finaltest.campaign import final_dry_run

    root = _root(args)
    rep = final_dry_run(root, args.authorization, _test_auth_path(args, root))
    _emit(args, rep, f"final test dry run: {rep}; nothing executed")
    return EXIT_OK


def cmd_research_final_execute(args: argparse.Namespace) -> int:
    from elliptic_gnn.finaltest.campaign import execute_final

    root = _root(args)
    res = execute_final(
        root,
        args.authorization,
        _test_auth_path(args, root),
        Path(args.key),
        timeout_s=args.timeout,
        stop_after=args.stop_after,
    )
    _emit(args, res, "\n".join(json.dumps(r, default=str) for r in res))
    return (
        EXIT_FAILED
        if any(r.get("status") in ("FAILED_SYSTEMIC", "FAILED_TIMEOUT", "DENIED") for r in res)
        else EXIT_OK
    )


def cmd_research_final_run(args: argparse.Namespace) -> int:
    from elliptic_gnn.finaltest.campaign import run_final_op

    root = _root(args)
    code, summary = run_final_op(
        root, args.authorization, args.op, _test_auth_path(args, root), Path(args.key)
    )
    _emit(args, summary, json.dumps(summary, default=str))
    return code


def cmd_research_final_status(args: argparse.Namespace) -> int:
    from elliptic_gnn.finaltest.campaign import final_status

    rep = final_status(_root(args), args.authorization)
    _emit(
        args,
        rep,
        f"{args.authorization}: {rep['counts']}; lock {rep['lock']['state']}; revoked {rep['revoked']}",
    )
    return EXIT_OK


def cmd_research_final_audit(args: argparse.Namespace) -> int:
    from elliptic_gnn.finaltest.campaign import audit_final

    rep = audit_final(_root(args), args.authorization)
    lines = ["PASSED" if rep["passed"] else "FAILED"]
    lines += [f"  {k}: {'PASS' if v['passed'] else 'FAIL'}" for k, v in rep["checks"].items()]
    _emit(args, rep, "\n".join(lines))
    return EXIT_OK if rep["passed"] else EXIT_FAILED


def cmd_research_final_aggregate(args: argparse.Namespace) -> int:
    from elliptic_gnn.finaltest.campaign import write_final_manifests

    paths = write_final_manifests(_root(args), args.authorization)
    _emit(
        args,
        {k: str(v) for k, v in paths.items()},
        f"final test manifests written: {[p.name for p in paths.values()]}",
    )
    return EXIT_OK


def cmd_research_final_close(args: argparse.Namespace) -> int:
    from elliptic_gnn.finaltest.campaign import close_final

    auth = close_final(_root(args), args.authorization)
    _emit(
        args,
        auth.model_dump(mode="json"),
        f"final-test authorisation closed at {auth.closed_at} (revoked {auth.revoked})",
    )
    return EXIT_OK


def _analysis_plan(args: argparse.Namespace) -> dict[str, Any]:
    from elliptic_gnn.analysis.plan import PLAN_PATH

    path = _root(args) / PLAN_PATH
    if not path.is_file():
        raise IntegrityError("no FAZ 10 analysis plan (run research analysis-plan-write)")
    out: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return out


def cmd_research_analysis_plan_write(args: argparse.Namespace) -> int:
    from elliptic_gnn.analysis.plan import build_plan, write_plan

    plan = build_plan(_root(args))
    path = write_plan(_root(args), plan)
    _emit(args, plan, f"analysis plan written: {path.name} (plan_sha256 {plan['plan_sha256'][:12]})")
    return EXIT_OK


def cmd_research_analysis_plan_validate(args: argparse.Namespace) -> int:
    from elliptic_gnn.analysis.plan import validate_plan

    rep = validate_plan(_root(args), _analysis_plan(args))
    _emit(args, rep, f"{'PASSED' if rep['passed'] else 'FAILED'}: {rep['problems']}")
    return EXIT_OK if rep["passed"] else EXIT_FAILED


def cmd_research_analysis_authorize(args: argparse.Namespace) -> int:
    from datetime import timedelta

    from elliptic_gnn.analysis.plan import create_authorization

    path = create_authorization(
        _root(args),
        _analysis_plan(args),
        args.authorization,
        approval_statement=args.statement,
        approval_reference=args.reference,
        validity=timedelta(hours=args.valid_hours),
    )
    _emit(args, {"path": str(path)}, f"analysis authorisation written: {path.name} (no execution rights)")
    return EXIT_OK


def cmd_research_analysis_dry_run(args: argparse.Namespace) -> int:
    from elliptic_gnn.analysis.plan import dry_run

    rep = dry_run(_root(args), _analysis_plan(args), args.authorization)
    decisions = sorted({o["decision"] for o in rep["operations"]})
    _emit(args, rep, f"{len(rep['operations'])} analysis operations: {decisions} {rep['reason']}")
    return EXIT_OK if decisions == ["WOULD_EXECUTE"] else EXIT_FAILED


def cmd_research_analysis_run(args: argparse.Namespace) -> int:
    from elliptic_gnn.analysis.runner import run_analysis

    out = run_analysis(_root(args), args.authorization, log=lambda m: print(m, flush=True))
    m = out["manifest"]
    _emit(args, m, f"analysis outputs written: {len(m['files'])} files; manifest {m['manifest_sha256'][:12]}")
    return EXIT_OK


def cmd_research_analysis_verify(args: argparse.Namespace) -> int:
    from elliptic_gnn.analysis.runner import verify_outputs

    rep = verify_outputs(_root(args), recompute=args.recompute, log=lambda m: print(m, flush=True))
    _emit(args, rep, f"{'PASSED' if rep['passed'] else 'FAILED'}: {rep['checks']}")
    return EXIT_OK if rep["passed"] else EXIT_FAILED


def cmd_research_analysis_close(args: argparse.Namespace) -> int:
    from elliptic_gnn.analysis.plan import close_authorization

    auth = close_authorization(_root(args), args.authorization)
    _emit(args, auth.model_dump(mode="json"), f"analysis authorisation closed at {auth.closed_at}")
    return EXIT_OK


def cmd_research_final_lock_close(args: argparse.Namespace) -> int:
    from elliptic_gnn.finaltest.campaign import close_lock

    st = close_lock(_root(args), args.campaign, args.reason)
    _emit(args, st, f"final test lock: {st['state']}; campaigns {st['campaign_states']}")
    return EXIT_OK


def cmd_research_compatibility_chain(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.cross_version import compatibility_chain

    rep = compatibility_chain(_root(args))
    links = " <- ".join(f"{x['to']}<-{x['from']}({'ok' if x['verified'] else 'FAIL'})" for x in rep["links"])
    _emit(
        args,
        rep,
        f"{'PASSED' if rep['passed'] else 'FAILED'}: {links or 'no links'}; problems {rep['problems'][:3]}",
    )
    return EXIT_OK if rep["passed"] else EXIT_FAILED


def cmd_research_hpo_candidates(args: argparse.Namespace) -> int:
    """Final HPO candidate lists (FAZ 6C); --write creates the frozen YAML once (never overwritten)."""
    import yaml

    from elliptic_gnn.experiments.hpo_candidates import final_candidate_lists

    root = _root(args)
    c = final_candidate_lists()
    path = root / "configs" / "experiments" / "hpo_candidates_final.yaml"
    if args.write:
        if path.exists():
            raise IntegrityError(f"{path.name} exists; frozen candidate lists are never overwritten")
        header = "# FAZ 6C final HPO candidate lists (D-89); generated by experiments.hpo_candidates.\n"
        path.write_text(header + yaml.safe_dump(c, sort_keys=False), encoding="utf-8")
    ok = True
    if path.exists():
        stored = yaml.safe_load(path.read_text(encoding="utf-8"))
        ok = stored.get("candidates_sha256") == c["candidates_sha256"]
    counts = {k: len(v["candidates"]) for k, v in c["lists"].items()}
    _emit(
        args,
        c,
        f"candidates {c['candidates_sha256'][:12]} {counts}; frozen file {'matches' if ok else 'DIFFERS'}"
        if path.exists()
        else f"candidates {counts} (no frozen file)",
    )
    return EXIT_OK if ok else EXIT_FAILED


def cmd_research_freeze_validate(args: argparse.Namespace) -> int:
    from elliptic_gnn.training.freeze_sentinels import run_freeze_sentinels

    res = run_freeze_sentinels(_root(args))
    ok = all(v["passed"] for v in res.values())
    lines = ["PASSED" if ok else "FAILED"] + [
        f"  {k}: {'PASS' if v['passed'] else 'FAIL'} - {v['detail']}" for k, v in res.items()
    ]
    _emit(args, res, "\n".join(lines))
    return EXIT_OK if ok else EXIT_FAILED


def cmd_research_freeze_build(args: argparse.Namespace) -> int:
    from elliptic_gnn.config.freeze import write_freeze_manifest

    root = _root(args)
    path = write_freeze_manifest(root)
    m = json.loads(path.read_text(encoding="utf-8"))
    shown = path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)
    _emit(
        args,
        m,
        f"protocol freeze manifest written: {shown} "
        f"(sha256 {m['manifest_sha256'][:12]}, version {m['protocol_version']})",
    )
    return EXIT_OK


def cmd_research_freeze_verify(args: argparse.Namespace) -> int:
    from elliptic_gnn.config.freeze import verify_freeze_manifest

    rep = verify_freeze_manifest(_root(args), check_environment=not args.ignore_environment)
    _emit(args, rep, ("PASSED" if rep["passed"] else "FAILED") + f": {rep}")
    return EXIT_OK if rep["passed"] else EXIT_FAILED


def cmd_research_provenance(args: argparse.Namespace) -> int:
    from elliptic_gnn.infrastructure.provenance import collect_provenance

    prov = collect_provenance(_root(args)).to_dict()
    _emit(args, prov, json.dumps(prov, indent=1))
    return EXIT_OK


def cmd_research_determinism_assess(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.determinism import assess

    rep = assess(Path(args.out), epochs=args.epochs)
    d = rep["decision"]
    _emit(args, d, f"decision {d['decision']}; median overhead {d['median_runtime_overhead']}")
    return EXIT_OK


def cmd_research_pilot_audit(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.pilot_audit import audit_pilot

    rep = audit_pilot(_root(args))
    lines = ["PASSED" if rep["passed"] else "FAILED"]
    lines += [f"  {k}: {'PASS' if v['passed'] else 'FAIL'} - {v['detail']}" for k, v in rep["checks"].items()]
    _emit(args, rep, "\n".join(lines))
    return EXIT_OK if rep["passed"] else EXIT_FAILED


def cmd_research_dry_run(args: argparse.Namespace) -> int:
    from elliptic_gnn.experiments.executor import dry_run
    from elliptic_gnn.experiments.plan import load_plan

    root = _root(args)
    rep = dry_run(load_plan(root), stage=args.stage, guard=_pilot_guard(root))
    rep.pop("rows")
    _emit(args, rep, f"dry run: {rep['jobs']} jobs, would execute {rep['would_execute']}; {rep['decisions']}")
    return EXIT_OK


def cmd_research_adapter_validate(args: argparse.Namespace) -> int:
    from elliptic_gnn.models.adapter_validation import validate_development_adapter

    root = _root(args)
    rep = validate_development_adapter(root, measure_device=not args.no_device)
    if args.out:  # FAZ 6C: the committed Phase 6A report is never rewritten implicitly
        out = Path(args.out)
        if out.exists():
            raise IntegrityError(f"{out} exists; reports are never overwritten")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    lines = [
        ("PASSED" if rep["passed"] else "FAILED") + f" ({rep['artifact_reads']} artifact reads, no model)"
    ]
    lines += [f"  {k}: {v}" for k, v in rep["checks"].items()]
    pc = rep["proxy_consistency"]
    lines.append(f"  proxy float64 path vs stored: max |diff| = {pc['max_abs_float64_path_vs_stored']}")
    _emit(args, rep, "\n".join(lines))
    return EXIT_OK if rep["passed"] else EXIT_FAILED


def cmd_research_authorization_status(args: argparse.Namespace) -> int:
    from elliptic_gnn.training.authorization import AUTHORIZED_REQUESTS

    root = _root(args)
    present = (root / PILOT_AUTHORIZATION_FILE).is_file()
    pilot_state = None
    if present:
        from elliptic_gnn.experiments.pilot_runner import load_authorization

        auth = load_authorization(root)
        assert auth is not None
        pilot_state = {
            "sealed": auth.body_hash() == auth.authorization_sha256,
            "revoked": auth.revoked,
            "closed_at": str(auth.closed_at) if auth.closed_at else None,
            "expires_at": str(auth.expires_at),
            "plan": auth.pilot_plan_sha256,
        }
    payload = {
        "authorized_requests": sorted(AUTHORIZED_REQUESTS),
        "denied": [
            "real_fit",
            "real_inference",
            "pilot (without an approved pilot authorisation)",
            "hpo",
            "main_experiment",
            "final_test",
        ],
        "pilot_authorization_file": str(PILOT_AUTHORIZATION_FILE),
        "pilot_authorization_present": present,
        "pilot_authorization_state": pilot_state,
    }
    text = (
        f"authorised: {payload['authorized_requests']}; pilot authorisation present: {present}"
        + (f" {pilot_state}" if pilot_state else "")
        + "; real-data training/inference outside the pilot, HPO, main experiments and the final test "
        "are denied"
    )
    _emit(args, payload, text)
    return EXIT_OK


def cmd_research_resources(args: argparse.Namespace) -> int:
    import os

    import psutil
    import torch

    root = _root(args)
    rep: dict[str, Any] = {
        "cpu": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "ram_bytes": int(psutil.virtual_memory().total),
        "cuda": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_total_bytes": int(torch.cuda.get_device_properties(0).total_memory)
        if torch.cuda.is_available()
        else None,
        "planned_devices": {"rf": "cpu", "xgb": "cpu", "neural": "cuda"},
        "note": "no training-time estimate: real timings are measured in the Phase 6B pilot",
    }
    av = root / "artifacts" / "manifests" / "phase6a" / "adapter_validation.json"
    if av.is_file():
        folds = json.loads(av.read_text(encoding="utf-8"))["folds"]
        rep["development_fold_array_bytes"] = {
            k: v.get("array_bytes") for k, v in folds.items() if "array_bytes" in v
        }
        rep["f3_tx_cuda_transfer"] = folds.get("F3/TX", {}).get("device_transfer")
    _emit(args, rep, json.dumps(rep, indent=2, default=str))
    return EXIT_OK


def cmd_research_readiness_validate(args: argparse.Namespace) -> int:
    from elliptic_gnn.training.readiness_sentinels import readiness_sentinels

    res = readiness_sentinels(_root(args))
    ok = all(r["passed"] for r in res.values())
    _emit(
        args,
        res,
        ("PASSED" if ok else "FAILED")
        + "\n"
        + "\n".join(f"  {k}: {'PASS' if v['passed'] else 'FAIL'} - {v['detail']}" for k, v in res.items()),
    )
    return EXIT_OK if ok else EXIT_FAILED


def cmd_statistics_calibration_report(args: argparse.Namespace) -> int:
    root = _root(args)
    d = root / "artifacts" / "metrics" / "phase6a" / "calibration"
    rows = {}
    for f in sorted(d.glob("*.json")) if d.is_dir() else []:
        rows[f.stem] = json.loads(f.read_text(encoding="utf-8"))
    lines = []
    for name, r in rows.items():
        for part in ("null", "alternative"):
            if part in r:
                t = r[part]["tests"]
                lines.append(
                    f"{name:6} {part:11} n={r[part]['repetitions']:4} "
                    + " ".join(
                        f"{k.split('_')[0]}{k.split('_')[1][-1] if 'block' in k else ''}:"
                        f"{v['reject_rate']:.3f}"
                        for k, v in t.items()
                        if "centered" not in k
                    )
                )
    _emit(args, rows, "\n".join(lines) or "no calibration results")
    return EXIT_OK if rows else EXIT_FAILED


def _deferred(name: str) -> Callable[[argparse.Namespace], int]:
    def run(args: argparse.Namespace) -> int:
        print(f"NOT IMPLEMENTED: '{name}' belongs to {DEFERRED[name]}. Nothing was done.", file=sys.stderr)
        return EXIT_NOT_IMPLEMENTED

    return run


# ---------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="elliptic-gnn", description=__doc__.splitlines()[0])
    parser.add_argument("--root", help="repository root (default: search upwards from the current directory)")
    sub = parser.add_subparsers(dest="command", required=True)

    def json_flag(p: argparse.ArgumentParser) -> None:
        p.add_argument("--json", action="store_true", help="machine-readable output")

    p = sub.add_parser("version", help="print the package version")
    p.set_defaults(func=cmd_version)

    p = sub.add_parser("doctor", help="check the environment")
    p.add_argument("--require-gpu", action="store_true", help="treat an unavailable GPU as failure")
    p.add_argument("--smoke", action="store_true", help="also run synthetic GPU/PyG smoke checks")
    json_flag(p)
    p.set_defaults(func=cmd_doctor)

    cfg = sub.add_parser("config", help="project configuration").add_subparsers(
        dest="config_cmd", required=True
    )
    p = cfg.add_parser("validate", help="validate the project configuration")
    p.add_argument("path", nargs="?", help="default: configs/project.yaml")
    json_flag(p)
    p.set_defaults(func=cmd_config_validate)
    p = cfg.add_parser("hash", help="canonical SHA-256 of a configuration file")
    p.add_argument("path")
    p.add_argument("--kind", choices=["raw", "project", "protocol", "matrix"], default="raw")
    json_flag(p)
    p.set_defaults(func=cmd_config_hash)

    proto = sub.add_parser("protocol", help="research protocol").add_subparsers(
        dest="protocol_cmd", required=True
    )
    p = proto.add_parser("validate", help="validate protocol and experiment matrix")
    p.add_argument("--protocol")
    p.add_argument("--matrix")
    json_flag(p)
    p.set_defaults(func=cmd_protocol_validate)

    led = sub.add_parser("ledger", help="experiment ledger").add_subparsers(dest="ledger_cmd", required=True)
    p = led.add_parser("status", help="attempt counts per status")
    p.add_argument("--db")
    json_flag(p)
    p.set_defaults(func=cmd_ledger_status)

    art = sub.add_parser("artifacts", help="artifact integrity").add_subparsers(
        dest="artifacts_cmd", required=True
    )
    p = art.add_parser("verify", help="verify a run directory against its manifest")
    p.add_argument("run_dir")
    json_flag(p)
    p.set_defaults(func=cmd_artifacts_verify)

    tl = sub.add_parser("test-lock", help="locked-test guard").add_subparsers(
        dest="test_lock_cmd", required=True
    )
    p = tl.add_parser("status", help="show the test-lock state")
    json_flag(p)
    p.set_defaults(func=cmd_test_lock_status)

    data = sub.add_parser("data", help="dataset acquisition and validation (Phase 2)").add_subparsers(
        dest="data_cmd", required=True
    )
    for name, func, helptext in (
        ("status", cmd_data_status, "licence gate, raw files and manifest state"),
        ("download", cmd_data_download, "download from the official Kaggle endpoint (licence gate first)"),
        ("validate", cmd_data_validate, "integrity validation (integrity-only access, audited)"),
        ("feature-mapping", cmd_data_feature_mapping, "TX/LOCAL/FULL mapping manifest"),
        ("split-validate", cmd_data_split_validate, "temporal partition manifest"),
        ("eda", cmd_data_eda, "development-only EDA (steps 1-34)"),
    ):
        p = data.add_parser(name, help=helptext)
        json_flag(p)
        p.set_defaults(func=func)
    p = data.add_parser("manifest", help="build or verify the dataset manifest")
    p.add_argument("--verify", action="store_true", help="verify the manifest and file hashes")
    p.add_argument("--rebuild", action="store_true", help="regenerate an existing manifest")
    json_flag(p)
    p.set_defaults(func=cmd_data_manifest)

    graph = sub.add_parser(
        "graph", help="development graph preparation (Phase 3; steps 1-34 only)"
    ).add_subparsers(dest="graph_cmd", required=True)
    for name, func, helptext in (
        ("status", cmd_graph_status, "graph artifact and manifest state"),
        (
            "build",
            cmd_graph_build,
            "build development snapshots, scalers, proxies, perturbations, SP permutations",
        ),
        ("validate", cmd_graph_validate, "validate the development graph artifacts"),
        ("manifest", cmd_graph_manifest, "verify every graph artifact hash"),
        ("proxies", cmd_graph_proxies, "summarise the proxy scalers"),
        ("perturb", cmd_graph_perturb, "summarise perturbation conditions (ACHIEVED/PARTIAL/FAILED)"),
        ("leakage-check", cmd_graph_leakage_check, "run leakage sentinels S1-S12"),
    ):
        p = graph.add_parser(name, help=helptext)
        p.add_argument(
            "--include-test",
            action="store_true",
            help="refused: final-test graph preparation is not authorised before Phase 9",
        )
        json_flag(p)
        p.set_defaults(func=func)

    models = sub.add_parser("models", help="models (Phases 4-5; synthetic checks only)").add_subparsers(
        dest="models_cmd", required=True
    )
    model_ids = [*MODEL_STATUS, *MODEL_ALIASES]
    p = models.add_parser("list", help="model IDs and implementation status")
    json_flag(p)
    p.set_defaults(func=cmd_models_list)
    p = models.add_parser("describe", help="architecture and parameter accounting")
    p.add_argument("model_id", choices=model_ids)
    json_flag(p)
    p.set_defaults(func=cmd_models_describe)
    p = models.add_parser("validate", help="sentinels M1-M13 and architecture sentinels A1-A12 (synthetic)")
    json_flag(p)
    p.set_defaults(func=cmd_models_validate)
    p = models.add_parser("math-check", help="synthetic mathematical checks of the directional layers")
    json_flag(p)
    p.set_defaults(func=cmd_models_math_check)
    p = models.add_parser("parameters", help="actual trainable parameters of every neural model")
    p.add_argument("--feature-set", choices=["TX", "LOCAL", "FULL"], default="TX")
    p.add_argument("--hidden", type=int, default=64)
    json_flag(p)
    p.set_defaults(func=cmd_models_parameters)
    p = models.add_parser("synthetic-check", help="synthetic end-to-end check (no real data)")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--model", choices=model_ids)
    p.add_argument("--phase", type=int, choices=[4, 5], help="only the Phase 4 or the Phase 5 models")
    json_flag(p)
    p.set_defaults(func=cmd_models_synthetic_check)
    for group, func in (("metrics", cmd_metrics_validate), ("statistics", cmd_statistics_validate)):
        gp = sub.add_parser(group, help=f"{group} utilities").add_subparsers(
            dest=f"{group}_cmd", required=True
        )
        p = gp.add_parser("validate", help=f"known-value checks of the {group} utilities")
        json_flag(p)
        p.set_defaults(func=func)
        if group == "statistics":
            p = gp.add_parser("calibrate", help="synthetic size/power study of the bootstrap tests")
            p.add_argument("--trials", type=int, default=200)
            p.add_argument("--resamples", type=int, default=499)
            p.add_argument("--effect", type=float, default=0.0)
            p.add_argument("--seed", type=int, default=0)
            json_flag(p)
            p.set_defaults(func=cmd_statistics_calibrate)
            p = gp.add_parser(
                "calibration-report", help="summary of the Phase 6A synthetic calibration campaign"
            )
            json_flag(p)
            p.set_defaults(func=cmd_statistics_calibration_report)

    research = sub.add_parser(
        "research", help="research plan, dry run and readiness (Phase 6A; no execution)"
    )
    rs = research.add_subparsers(dest="research_cmd", required=True)
    p = rs.add_parser("plan-validate", help="expand the matrix and check it against the pilot plan")
    json_flag(p)
    p.set_defaults(func=cmd_research_plan_validate)
    p = rs.add_parser("expand", help="machine-readable execution plan (all jobs)")
    p.add_argument("--out", help="write the full job list as JSON")
    json_flag(p)
    p.set_defaults(func=cmd_research_expand)
    p = rs.add_parser("pilot-plan", help="inspect the pilot plan")
    json_flag(p)
    p.set_defaults(func=cmd_research_pilot_plan)
    p = rs.add_parser("dry-run", help="authorisation decision per job; trains and predicts nothing")
    p.add_argument("--stage", choices=["pilot", "hpo", "dev"])
    json_flag(p)
    p.set_defaults(func=cmd_research_dry_run)
    p = rs.add_parser(
        "adapter-validate", help="development adapter integrity validation (no model execution)"
    )
    p.add_argument("--no-device", action="store_true", help="skip the CUDA transfer measurement")
    p.add_argument("--out", help="write the report to this new file (never overwrites; default: no file)")
    json_flag(p)
    p.set_defaults(func=cmd_research_adapter_validate)
    p = rs.add_parser(
        "authorization-status", help="current authorisation policy and pilot authorisation state"
    )
    json_flag(p)
    p.set_defaults(func=cmd_research_authorization_status)
    p = rs.add_parser("resources", help="hardware and development-artifact memory footprint")
    json_flag(p)
    p.set_defaults(func=cmd_research_resources)
    p = rs.add_parser("readiness-validate", help="readiness sentinels R1-R14 (synthetic fixtures)")
    json_flag(p)
    p.set_defaults(func=cmd_research_readiness_validate)
    p = rs.add_parser("pilot-authorize", help="write the sealed Phase 6B pilot authorisation (once)")
    p.add_argument("--statement", required=True, help="the user's explicit approval statement")
    p.add_argument("--valid-hours", type=float, default=72.0)
    json_flag(p)
    p.set_defaults(func=cmd_research_pilot_authorize)
    p = rs.add_parser("pilot-execute", help="run the approved pilot jobs sequentially (one process each)")
    p.add_argument("--timeout", type=float, default=7200.0, help="wall-clock limit per job in seconds")
    json_flag(p)
    p.set_defaults(func=cmd_research_pilot_execute)
    p = rs.add_parser("pilot-run", help="execute one authorised pilot job (used by pilot-execute)")
    p.add_argument("--job", required=True, help="run-01 .. run-10, eval-1, eval-2")
    json_flag(p)
    p.set_defaults(func=cmd_research_pilot_run)
    p = rs.add_parser("pilot-status", help="pilot jobs, attempts and consumed budget from the ledger")
    json_flag(p)
    p.set_defaults(func=cmd_research_pilot_status)
    p = rs.add_parser("pilot-close", help="close and revoke the pilot authorisation")
    p.add_argument("--reason", required=True)
    p.add_argument("--no-revoke", action="store_true")
    json_flag(p)
    p.set_defaults(func=cmd_research_pilot_close)
    p = rs.add_parser("pilot-audit", help="authorisation, ledger, checkpoint and prediction integrity audit")
    json_flag(p)
    p.set_defaults(func=cmd_research_pilot_audit)

    def campaign_arg(p: argparse.ArgumentParser) -> None:
        p.add_argument("--campaign", required=True, help="campaign ID, e.g. FAZ7A-HPO")

    p = rs.add_parser(
        "freeze-compare", help="scientific equivalence of a previous freeze record and the current one"
    )
    p.add_argument("--old", default="artifacts/manifests/protocol_freeze/protocol_freeze_v1.0.0_r2.json")
    json_flag(p)
    p.set_defaults(func=cmd_research_freeze_compare)
    p = rs.add_parser("campaign-plan-validate", help="executable readiness of every HPO job (no execution)")
    p.add_argument("--campaign", default="FAZ7A-HPO")
    json_flag(p)
    p.set_defaults(func=cmd_research_campaign_plan_validate)
    p = rs.add_parser("campaign-authorize", help="write a sealed campaign-authorization/v2 file (once)")
    campaign_arg(p)
    p.add_argument("--phase", default="FAZ_7A", choices=["FAZ_7A"])
    p.add_argument("--statement", required=True)
    p.add_argument("--reference", required=True, help="approval reference (user decision)")
    p.add_argument("--max-candidates", type=int, help="authorise only candidates with index below N")
    p.add_argument("--valid-hours", type=float, default=72.0)
    json_flag(p)
    p.set_defaults(func=cmd_research_campaign_authorize)
    for name, fn, hlp in (
        (
            "campaign-dry-run",
            cmd_research_campaign_dry_run,
            "guard decision per authorised job; executes nothing",
        ),
        (
            "campaign-status",
            cmd_research_campaign_status,
            "attempted / completed / failed / never-attempted jobs",
        ),
        (
            "campaign-audit",
            cmd_research_campaign_audit,
            "authorisation, ledger, artifacts, freeze, test lock",
        ),
        (
            "hpo-select",
            cmd_research_hpo_select,
            "frozen selection rule -> immutable selection manifest (once)",
        ),
        (
            "reuse-audit",
            cmd_research_reuse_audit,
            "seven planned F3 checkpoint reuses: ELIGIBLE / INELIGIBLE",
        ),
    ):
        p = rs.add_parser(name, help=hlp)
        campaign_arg(p)
        json_flag(p)
        p.set_defaults(func=fn)
    p = rs.add_parser("campaign-execute", help="run the authorised jobs sequentially (one process each)")
    campaign_arg(p)
    p.add_argument("--timeout", type=float, default=7200.0)
    json_flag(p)
    p.set_defaults(func=cmd_research_campaign_execute)
    p = rs.add_parser("campaign-run", help="execute one authorised campaign job (used by campaign-execute)")
    campaign_arg(p)
    p.add_argument("--job", required=True)
    json_flag(p)
    p.set_defaults(func=cmd_research_campaign_run)
    p = rs.add_parser("campaign-close", help="close and revoke a campaign authorisation")
    campaign_arg(p)
    p.add_argument("--reason", required=True)
    json_flag(p)
    p.set_defaults(func=cmd_research_campaign_close)
    p = rs.add_parser(
        "numerical-assess", help="synthetic checkpoint round-trip numerical assessment (v1.0.2)"
    )
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--repeats", type=int, default=10)
    json_flag(p)
    p.set_defaults(func=cmd_research_numerical_assess)
    p = rs.add_parser("compatibility-build", help="write the v1.0.1/v1.0.2 compatibility record (once)")
    json_flag(p)
    p.set_defaults(func=cmd_research_compatibility_build)
    p = rs.add_parser(
        "compatibility-verify", help="recompute and verify the cross-version compatibility record"
    )
    json_flag(p)
    p.set_defaults(func=cmd_research_compatibility_verify)

    def continuation_arg(p: argparse.ArgumentParser) -> None:
        p.add_argument("--continuation", required=True, help="continuation ID, e.g. FAZ7A-HPO-R2")

    p = rs.add_parser("continuation-authorize", help="write a sealed campaign-continuation/v1 file (once)")
    continuation_arg(p)
    p.add_argument("--parent", required=True, help="revoked parent campaign, e.g. FAZ7A-HPO")
    p.add_argument("--recovery-job", help="job ID of the single FAILED attempt to assess for recovery")
    p.add_argument("--no-replacement", action="store_true", help="authorise no conditional replacement")
    p.add_argument("--statement", required=True)
    p.add_argument("--reference", required=True)
    p.add_argument("--valid-hours", type=float, default=72.0)
    json_flag(p)
    p.set_defaults(func=cmd_research_continuation_authorize)
    for name, fn, hlp in (
        (
            "continuation-dry-run",
            cmd_research_continuation_dry_run,
            "guard decisions of a continuation; executes nothing",
        ),
        (
            "campaign-recover",
            cmd_research_campaign_recover,
            "the single authorised artifact-recovery assessment",
        ),
        (
            "continuation-status",
            cmd_research_continuation_status,
            "continuation jobs, attempts and recovery state",
        ),
        (
            "continuation-close",
            cmd_research_continuation_close,
            "close and revoke a continuation authorisation",
        ),
    ):
        p = rs.add_parser(name, help=hlp)
        continuation_arg(p)
        json_flag(p)
        p.set_defaults(func=fn)
    p = rs.add_parser("continuation-execute", help="replacement (if permitted) then never-attempted jobs")
    continuation_arg(p)
    p.add_argument("--timeout", type=float, default=7200.0)
    json_flag(p)
    p.set_defaults(func=cmd_research_continuation_execute)
    p = rs.add_parser("continuation-run", help="execute one continuation job (used by continuation-execute)")
    continuation_arg(p)
    p.add_argument("--job", required=True)
    p.add_argument("--replacement", action="store_true")
    json_flag(p)
    p.set_defaults(func=cmd_research_continuation_run)
    p = rs.add_parser(
        "historical-inventory", help="hash inventory of historical artifacts and ledger attempts"
    )
    p.add_argument("--out")
    p.add_argument("--compare")
    json_flag(p)
    p.set_defaults(func=cmd_research_historical_inventory)

    def main_campaign_arg(p: argparse.ArgumentParser) -> None:
        p.add_argument("--campaign", required=True, help="main campaign ID, e.g. FAZ7B-MAIN")

    p = rs.add_parser(
        "main-plan-validate", help="executable resolution of the whole main plan (no execution)"
    )
    p.add_argument("--campaign", default="FAZ7B-MAIN")
    p.add_argument("--phase", default="FAZ_7B", choices=["FAZ_7B"])
    json_flag(p)
    p.set_defaults(func=cmd_research_main_plan_validate)
    p = rs.add_parser("main-authorize", help="write a sealed main-campaign-authorization/v1 file (once)")
    main_campaign_arg(p)
    p.add_argument("--phase", default="FAZ_7B", choices=["FAZ_7B"])
    p.add_argument("--statement", required=True)
    p.add_argument("--reference", required=True)
    p.add_argument("--jobs", help="comma-separated job IDs (default: every training job)")
    p.add_argument(
        "--reuse-slots", help="comma-separated reuse slot IDs (default: every reuse slot; empty: none)"
    )
    p.add_argument("--valid-hours", type=float, default=72.0)
    json_flag(p)
    p.set_defaults(func=cmd_research_main_authorize)
    for name, fn, hlp in (
        (
            "main-dry-run",
            cmd_research_main_dry_run,
            "guard decisions for the main campaign; executes nothing",
        ),
        ("main-status", cmd_research_main_status, "main campaign jobs, attempts and reuse registrations"),
        (
            "main-audit",
            cmd_research_main_audit,
            "authorisation, ledger, artifacts, thresholds, reuse, chain, test lock",
        ),
        (
            "main-aggregate",
            cmd_research_main_aggregate,
            "immutable main checkpoint, threshold and summary manifests",
        ),
        ("main-close", cmd_research_main_close, "close and revoke a main-campaign authorisation"),
    ):
        p = rs.add_parser(name, help=hlp)
        main_campaign_arg(p)
        json_flag(p)
        p.set_defaults(func=fn)
    p = rs.add_parser("main-register-reuse", help="register one authorised historical checkpoint reuse slot")
    main_campaign_arg(p)
    p.add_argument("--slot", required=True)
    json_flag(p)
    p.set_defaults(func=cmd_research_main_register_reuse)
    p = rs.add_parser("main-execute", help="register reuses, then run the training jobs (one process each)")
    main_campaign_arg(p)
    p.add_argument("--timeout", type=float, default=7200.0)
    json_flag(p)
    p.set_defaults(func=cmd_research_main_execute)
    p = rs.add_parser("main-run", help="execute one main-campaign training job (used by main-execute)")
    main_campaign_arg(p)
    p.add_argument("--job", required=True)
    json_flag(p)
    p.set_defaults(func=cmd_research_main_run)
    # FAZ 9 final test (amendment v1.0.5)
    p = rs.add_parser("final-plan-validate", help="resolve the 670-evaluation final test plan (no test data)")
    json_flag(p)
    p.set_defaults(func=cmd_research_final_plan_validate)
    p = rs.add_parser(
        "final-plan-write", help="write the final checkpoint manifest and final test plan (once)"
    )
    p.add_argument("--allow-incomplete", action="store_true", help="synthetic repositories only")
    json_flag(p)
    p.set_defaults(func=cmd_research_final_plan_write)
    p = rs.add_parser("final-sign", help="sign a test-access authorisation for the final test plan")
    p.add_argument("--campaign", required=True)
    p.add_argument("--key", required=True, help="HMAC key file outside the repository")
    p.add_argument("--authorized-by", required=True)
    p.add_argument("--valid-hours", type=float, default=72.0)
    p.add_argument("--test-authorization")
    json_flag(p)
    p.set_defaults(func=cmd_research_final_sign)
    p = rs.add_parser(
        "final-authorize", help="write a sealed final-test-campaign-authorization/v1 file (once)"
    )
    p.add_argument("--authorization", required=True)
    p.add_argument("--campaign", required=True, help="test campaign identity (immutable)")
    p.add_argument("--ops", help="comma-separated operation IDs (default: all 673)")
    p.add_argument("--continuation-of")
    p.add_argument("--statement", required=True)
    p.add_argument("--reference", required=True)
    p.add_argument("--valid-hours", type=float, default=72.0)
    p.add_argument("--test-authorization")
    json_flag(p)
    p.set_defaults(func=cmd_research_final_authorize)
    for name, fn, hlp in (
        (
            "final-dry-run",
            cmd_research_final_dry_run,
            "guard decisions for a final test campaign; executes nothing",
        ),
        ("final-status", cmd_research_final_status, "final test operations, attempts and lock state"),
        (
            "final-audit",
            cmd_research_final_audit,
            "authorisation, ledger, artifacts, provenance, chain, lock",
        ),
        ("final-aggregate", cmd_research_final_aggregate, "immutable final prediction and metric manifests"),
        ("final-close", cmd_research_final_close, "close and revoke a final-test authorisation"),
    ):
        p = rs.add_parser(name, help=hlp)
        p.add_argument("--authorization", required=True)
        p.add_argument("--test-authorization")
        json_flag(p)
        p.set_defaults(func=fn)
    for name, fn, hlp in (
        (
            "final-execute",
            cmd_research_final_execute,
            "open or continue the single campaign; run never-attempted operations",
        ),
        ("final-run", cmd_research_final_run, "execute one final test operation (used by final-execute)"),
    ):
        p = rs.add_parser(name, help=hlp)
        p.add_argument("--authorization", required=True)
        p.add_argument("--key", required=True)
        p.add_argument("--test-authorization")
        if name == "final-execute":
            p.add_argument("--timeout", type=float, default=7200.0)
            p.add_argument(
                "--stop-after",
                type=int,
                help="stop after N operations (interruption; continuation runs the rest)",
            )
        else:
            p.add_argument("--op", required=True)
        json_flag(p)
        p.set_defaults(func=fn)
    p = rs.add_parser("final-lock-close", help="close the single test campaign permanently")
    p.add_argument("--campaign", required=True)
    p.add_argument("--reason", required=True)
    json_flag(p)
    p.set_defaults(func=cmd_research_final_lock_close)
    # FAZ 10 (amendment v1.0.6): analysis of stored artifacts only (no execution rights)
    for name, fn, hlp in (
        ("analysis-plan-write", cmd_research_analysis_plan_write, "write the FAZ 10 analysis plan (once)"),
        (
            "analysis-plan-validate",
            cmd_research_analysis_plan_validate,
            "recompute and compare the analysis plan",
        ),
    ):
        p = rs.add_parser(name, help=hlp)
        json_flag(p)
        p.set_defaults(func=fn)
    p = rs.add_parser("analysis-authorize", help="write a sealed analysis-only authorisation (once)")
    p.add_argument("--authorization", required=True)
    p.add_argument("--statement", required=True)
    p.add_argument("--reference", required=True)
    p.add_argument("--valid-hours", type=float, default=72.0)
    json_flag(p)
    p.set_defaults(func=cmd_research_analysis_authorize)
    for name, fn, hlp in (
        (
            "analysis-dry-run",
            cmd_research_analysis_dry_run,
            "non-executing check of every analysis operation",
        ),
        (
            "analysis-run",
            cmd_research_analysis_run,
            "run the authorised FAZ 10 analysis (stored artifacts only)",
        ),
        ("analysis-close", cmd_research_analysis_close, "close and revoke an analysis authorisation"),
    ):
        p = rs.add_parser(name, help=hlp)
        p.add_argument("--authorization", required=True)
        json_flag(p)
        p.set_defaults(func=fn)
    p = rs.add_parser("analysis-verify", help="verify analysis outputs (optionally repeat the computation)")
    p.add_argument("--recompute", action="store_true")
    json_flag(p)
    p.set_defaults(func=cmd_research_analysis_verify)
    p = rs.add_parser("compatibility-chain", help="verify the chain of compatibility records")
    json_flag(p)
    p.set_defaults(func=cmd_research_compatibility_chain)
    # FAZ 8 (amendment v1.0.4): operations campaigns (graph construction, controlled training, inference)
    p = rs.add_parser("e2-verify", help="re-verify the E2-TOPO graphs against their manifest")
    json_flag(p)
    p.set_defaults(func=cmd_research_e2_verify)
    p = rs.add_parser(
        "phase8-plan-validate", help="executable resolution of the whole FAZ 8 plan (no execution)"
    )
    p.add_argument("--campaign", default="FAZ8-PLAN")
    json_flag(p)
    p.set_defaults(func=cmd_research_phase8_plan_validate)
    p = rs.add_parser(
        "phase8-authorize", help="write a sealed operations-campaign-authorization/v1 file (once)"
    )
    p.add_argument("--campaign", required=True)
    p.add_argument("--operation", choices=["graph_build", "train", "inference"])
    p.add_argument("--ops", help="comma-separated operation IDs (default: every operation of --operation)")
    p.add_argument("--statement", required=True)
    p.add_argument("--reference", required=True)
    p.add_argument("--valid-hours", type=float, default=72.0)
    json_flag(p)
    p.set_defaults(func=cmd_research_phase8_authorize)
    for name, fn, hlp in (
        (
            "phase8-dry-run",
            cmd_research_phase8_dry_run,
            "guard decisions for a FAZ 8 campaign; executes nothing",
        ),
        ("phase8-status", cmd_research_phase8_status, "FAZ 8 operations and attempts"),
        (
            "phase8-audit",
            cmd_research_phase8_audit,
            "authorisation, ledger, artifacts, provenance, chain, test lock",
        ),
        (
            "phase8-aggregate",
            cmd_research_phase8_aggregate,
            "immutable FAZ 8 checkpoint, threshold, robustness manifests",
        ),
        ("phase8-close", cmd_research_phase8_close, "close and revoke an operations authorisation"),
    ):
        p = rs.add_parser(name, help=hlp)
        p.add_argument("--campaign", required=True)
        json_flag(p)
        p.set_defaults(func=fn)
    p = rs.add_parser("phase8-execute", help="run the authorised operations in order (one process each)")
    p.add_argument("--campaign", required=True)
    p.add_argument("--timeout", type=float, default=7200.0)
    json_flag(p)
    p.set_defaults(func=cmd_research_phase8_execute)
    p = rs.add_parser("phase8-run", help="execute one authorised FAZ 8 operation (used by phase8-execute)")
    p.add_argument("--campaign", required=True)
    p.add_argument("--op", required=True)
    json_flag(p)
    p.set_defaults(func=cmd_research_phase8_run)
    p = rs.add_parser("hpo-candidates", help="final HPO candidate lists (FAZ 6C)")
    p.add_argument("--write", action="store_true", help="create the frozen candidate file (once)")
    json_flag(p)
    p.set_defaults(func=cmd_research_hpo_candidates)
    p = rs.add_parser("freeze-validate", help="freeze and authorisation sentinels F1-F32")
    json_flag(p)
    p.set_defaults(func=cmd_research_freeze_validate)
    p = rs.add_parser("freeze-build", help="write the protocol freeze manifest (once; grants no execution)")
    json_flag(p)
    p.set_defaults(func=cmd_research_freeze_build)
    p = rs.add_parser("freeze-verify", help="recompute every hash bound by the protocol freeze manifest")
    p.add_argument("--ignore-environment", action="store_true")
    json_flag(p)
    p.set_defaults(func=cmd_research_freeze_verify)
    p = rs.add_parser("provenance", help="git and source/configuration provenance for a campaign")
    json_flag(p)
    p.set_defaults(func=cmd_research_provenance)
    p = rs.add_parser("determinism-assess", help="synthetic CUDA determinism benchmark (FAZ 6C)")
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=30)
    json_flag(p)
    p.set_defaults(func=cmd_research_determinism_assess)

    for name in DEFERRED:
        p = sub.add_parser(name, help=f"not implemented: {DEFERRED[name]}")
        p.set_defaults(func=_deferred(name))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # never crash on a console that cannot encode a character
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(errors="backslashreplace")
    parser = build_parser()
    try:
        args, extra = parser.parse_known_args(argv)
        if extra and args.command not in DEFERRED:
            parser.error(f"unrecognized arguments: {' '.join(extra)}")
    except SystemExit as exc:  # argparse: --help -> 0, usage error -> 2
        return int(exc.code) if isinstance(exc.code, int) else EXIT_USAGE
    try:
        result: int = args.func(args)
    except EllipticGNNError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return EXIT_FAILED
    except Exception as exc:
        print(f"INTERNAL ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_INTERNAL
    return result


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
