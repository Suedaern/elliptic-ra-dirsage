"""Documentation consistency validator.

Checks the research-design documents and draft YAML files for internal consistency.
This is documentation tooling only: it reads no data and trains nothing.

Usage:  python scripts/validate_docs.py [--root PATH] [--skip-git]   (requires PyYAML)
Exit code 0 = all checks passed, 1 = at least one failure.

``--root`` lets the test suite run the validator on temporary copies of the repository, so negative
tests never modify the real files.
"""

from __future__ import annotations

import argparse
import itertools
import re
import subprocess
import sys
from pathlib import Path

import yaml


def run(root: Path, *, check_git: bool = True) -> tuple[list[str], list[str]]:
    """Run every check under ``root``. Returns (failures, notes)."""
    docs = root / "docs"
    failures: list[str] = []
    notes: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    def load_yaml(rel: str) -> dict:
        with (root / rel).open(encoding="utf-8") as fh:
            return yaml.safe_load(fh)

    def doc_text(name: str) -> str:
        return (docs / name).read_text(encoding="utf-8")

    # ---------------------------------------------------------------- YAML parse
    proto = load_yaml("configs/protocols/research_protocol_draft.yaml")
    matrix = load_yaml("configs/experiments/experiment_matrix_draft.yaml")
    notes.append("YAML parse: OK (2 files)")

    for name, d in (("protocol", proto), ("matrix", matrix)):
        check(
            d.get("status") in {"DRAFT", "PENDING_APPROVAL"}, f"{name}: status must be DRAFT/PENDING_APPROVAL"
        )
        check(d.get("frozen") is False, f"{name}: frozen must be false")

    # ---------------------------------------------------------------- frozen protocol (FAZ 6C)
    # The drafts above stay as history. The files named by configs/project.yaml may be FROZEN only if the
    # protocol freeze manifest exists and binds exactly their current content.
    import hashlib
    import json

    project = load_yaml("configs/project.yaml")
    manifest_path = root / "artifacts/manifests/protocol_freeze/protocol_freeze_v1.0.0_r2.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else None
    bound = {v["path"]: v["sha256"] for v in (manifest or {}).get("bound_files", {}).values()}
    for key in ("protocol_file", "experiment_matrix_file"):
        rel = project[key]
        d = load_yaml(rel)
        if d.get("status") == "FROZEN" or d.get("frozen") is True:
            frozen_ok = d.get("status") == "FROZEN" and d.get("frozen") is True
            check(frozen_ok, f"{rel}: FROZEN needs frozen: true")
            digest = hashlib.sha256((root / rel).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            check(manifest is not None, f"{rel}: FROZEN without a protocol freeze manifest")
            check(bound.get(rel) == digest, f"{rel}: content differs from the protocol freeze manifest")
            check(
                manifest is None or manifest.get("grants_execution_authorization") is False,
                "protocol freeze manifest must not grant execution",
            )
        else:
            check(d.get("frozen") is False, f"{rel}: frozen must be false")
    configured = f"{project['protocol_file']}, {project['experiment_matrix_file']}"
    notes.append(f"Configured protocol files: {configured}")

    # ---------------------------------------------------------------- IDs
    groups = matrix["groups"]
    gids = [g["id"] for g in groups] + list(matrix.get("optional_groups", {}))
    check(len(gids) == len(set(gids)), f"duplicate experiment IDs: {gids}")
    rqs = matrix["research_questions"] + matrix.get("supporting_analyses", [])
    check(len(rqs) == len(set(rqs)), "duplicate RQ identifiers")

    proto_text = doc_text("RESEARCH_PROTOCOL.md")
    for rq in matrix["research_questions"]:
        check(f"**{rq} " in proto_text, f"{rq} not defined in RESEARCH_PROTOCOL.md")

    # ---------------------------------------------------------------- RQ coverage
    covered = {r for g in groups if g.get("mandatory") is True for r in g["rq"]}
    missing = set(rqs) - covered
    check(not missing, f"RQs / analyses without a mandatory experiment: {missing}")

    # ---------------------------------------------------------------- mandatory/optional consistency
    mand_models = set(matrix["models"]["mandatory"])
    opt_models = set(matrix["models"]["optional"])
    check(not (mand_models & opt_models), "a model is both mandatory and optional")

    # ---------------------------------------------------------------- arithmetic + duplicates
    folds = {f["id"]: f for f in proto["splits"]["folds"]}
    test_start = proto["splits"]["test_steps"][0]
    seen: dict[tuple, str] = {}
    fits_by_cat: dict[str, int] = {}
    for g in groups:
        calc = 0
        for k in g.get("train_keys", []):
            check(set(k["models"]) <= mand_models, f"{g['id']}: non-mandatory model in mandatory group")
            for f in k["folds"]:
                check(f in folds, f"{g['id']}: unknown fold {f}")
            n = len(k["models"]) * len(k["feature_sets"]) * len(k["folds"]) * len(k["seeds"]) * k["configs"]
            calc += n
            if k.get("tag", "").startswith("pilot"):
                continue  # pilot artifacts are isolated by design
            for m, fs, fo, s, c in itertools.product(
                k["models"], k["feature_sets"], k["folds"], k["seeds"], range(k["configs"])
            ):
                cfg = f"hpo{c}" if k["tag"] == "hpo" else "selected"
                key = (m, fs, fo, s, k["graph"], cfg)
                check(
                    key not in seen,
                    f"duplicate training configuration {key} in {g['id']} and {seen.get(key)}",
                )
                seen[key] = g["id"]
        check(
            calc == g["training_fits"], f"{g['id']}: training_fits {g['training_fits']} != recomputed {calc}"
        )
        ef = g.get("eval_factors")
        if ef:
            prod = 1
            for v in ef.values():
                prod *= v
            check(
                prod == g["inference_evals"], f"{g['id']}: inference_evals {g['inference_evals']} != {prod}"
            )
        fits_by_cat[g["category"]] = fits_by_cat.get(g["category"], 0) + g["training_fits"]

    t = matrix["totals"]
    check(fits_by_cat.get("pilot", 0) == t["pilot_training"], "pilot total mismatch")
    check(fits_by_cat.get("baseline_hpo", 0) == t["baseline_hpo"], "baseline HPO total mismatch")
    check(fits_by_cat.get("gnn_hpo", 0) == t["gnn_hpo"], "GNN HPO total mismatch")
    check(fits_by_cat.get("primary_main", 0) == t["primary_main_training"], "primary main total mismatch")
    check(
        fits_by_cat.get("secondary_benchmark", 0) == t["secondary_benchmark_training"],
        "secondary benchmark total mismatch",
    )
    check(fits_by_cat.get("ablation", 0) == t["ablation_training"], "ablation total mismatch")
    check(
        fits_by_cat.get("shuffled_proxy_control", 0) == t["shuffled_proxy_training"],
        "shuffled-proxy total mismatch",
    )
    # TX is the primary feature set (D-37): HPO and every ablation/control/robustness group use TX only
    primary_fs = matrix["conventions"]["primary_feature_set"]
    for g in groups:
        if g["category"] in {"baseline_hpo", "gnn_hpo", "primary_main", "ablation", "shuffled_proxy_control"}:
            for k in g.get("train_keys", []):
                check(k["feature_sets"] == [primary_fs], f"{g['id']}: must use only the primary feature set")
    check(
        proto["feature_sets"]["topology_and_robustness_primary"] == primary_fs, "primary feature set mismatch"
    )
    check(
        sum(fits_by_cat.values()) == t["training_runs"],
        f"training_runs {t['training_runs']} != {sum(fits_by_cat.values())}",
    )
    dev_inf = sum(g["inference_evals"] for g in groups if g["category"] != "pilot")
    check(dev_inf == t["inference_only_dev"], f"inference_only_dev {t['inference_only_dev']} != {dev_inf}")

    # final eligible checkpoints = F3 final-tag fits + reused seed-42 checkpoints
    final_ckpt = sum(
        len(k["models"]) * len(k["feature_sets"]) * len(k["seeds"])
        for g in groups
        for k in g.get("train_keys", [])
        if k.get("tag") == "final"
    ) + sum(g.get("reused_checkpoints", {}).get("count", 0) for g in groups)
    check(
        final_ckpt == t["final_eligible_checkpoints"],
        f"final checkpoints {t['final_eligible_checkpoints']} != {final_ckpt}",
    )
    p9 = matrix["phase9_test_evals"]
    check(p9["clean"] == final_ckpt, "phase9 clean evals must equal final checkpoints")
    rob = next(g for g in groups if g["id"] == "E5-ROB")
    check(p9["perturbed"] == rob["inference_evals"], "phase9 perturbed evals must mirror E5-ROB")
    check(p9["clean"] + p9["perturbed"] == t["inference_only_test_phase9"], "phase9 total mismatch")
    # reuse requires the seed-42 HPO checkpoint for every tuned model
    reuse = next(g for g in groups if g["id"] == "E1-TX")["reused_checkpoints"]["count"]
    check(
        reuse == len(matrix["models"]["tuned"]),
        "reused seed-42 checkpoints must equal number of tuned models",
    )

    # ---------------------------------------------------------------- temporal isolation / test access
    for f in proto["splits"]["folds"]:
        check(f["train"][1] + 1 == f["val"][0], f"{f['id']}: train/val gap or overlap")
        check(f["val"][1] < test_start, f"{f['id']}: validation touches test period")
    check(proto["test_lock"]["campaigns_allowed"] == 1, "exactly one test campaign allowed")
    check(proto["splits"]["final_policy"]["retrain_on_1_34"] is False, "D-04: no retraining on 1-34")

    # ---------------------------------------------------------------- primary family consistency
    sap = doc_text("STATISTICAL_ANALYSIS_PLAN.md")
    pf_doc = sorted(set(re.findall(r"^\| (PF\d+) \|", sap, re.M)))
    check(pf_doc == sorted(proto["statistics"]["primary_family"]), f"primary family mismatch: {pf_doc}")

    # ---------------------------------------------------------------- obsolete references
    obsolete = [
        r"DA-Gated",
        r"Direction-Aware GraphSAGE",
        r"\bE9[abc]\b",
        r"\bE10\b",
        r"\bdirsage_gated\b",
        r"\bdirsage_pm\b",
        r"20 trials per",
        r"PM-Dir-SAGE-G",
        r"\bdirsage_g_pm\b",
    ]
    exempt = {
        "DECISION_LOG.md",
        "ERRATA.md",
        "PHASE_0_REPORT.md",
        "NOVELTY_ASSESSMENT.md",
        "MODEL_DESIGN.md",
        "PHASE_0_R1_REPORT.md",
        "PHASE_1_REPORT.md",
        "PHASE_1_R1_REPORT.md",
    }
    for p in [*sorted(docs.glob("*.md")), root / "README.md"]:
        if p.name in exempt:
            continue
        txt = p.read_text(encoding="utf-8")
        for pat in obsolete:
            for m in re.finditer(pat, txt):
                failures.append(f"obsolete reference '{m.group(0)}' in {p.name}")

    # ---------------------------------------------------------------- literature verification + citations
    lit = doc_text("LITERATURE_REVIEW.md")
    tags = re.findall(r"^### (L\d+)\..*?\[(V-FULL|V-META|V-SECONDARY|PARTIAL)", lit, re.M)
    ids = [i for i, _ in tags]
    check(len(ids) == len(set(ids)), "duplicate literature IDs")
    check(
        len(re.findall(r"^### L\d+\.", lit, re.M)) == len(ids), "a literature entry lacks a verification tag"
    )
    counts = {k: sum(1 for _, v in tags if v == k) for k in ("V-FULL", "V-META", "V-SECONDARY", "PARTIAL")}
    notes.append(f"Literature: {len(ids)} entries, {counts}")
    m = re.search(
        r"\*\*Counts[^*]*\*\*\s*(\d+) sources: (\d+) V-FULL, (\d+) V-META, "
        r"(\d+) V-SECONDARY.*?, (\d+) PARTIAL",
        lit,
    )
    check(bool(m), "literature counts line not found")
    if m:
        check(
            tuple(map(int, m.groups()))
            == (len(ids), counts["V-FULL"], counts["V-META"], counts["V-SECONDARY"], counts["PARTIAL"]),
            f"literature counts line {m.groups()} disagrees with tags",
        )
    known = set(ids)
    for p in sorted(docs.glob("*.md")):
        for ref in set(re.findall(r"\bL(\d{2})\b", p.read_text(encoding="utf-8"))):
            check(f"L{ref}" in known, f"{p.name} cites unknown literature ID L{ref}")

    # ---------------------------------------------------------------- decision / threat IDs
    for fname, pat in (
        ("DECISION_LOG.md", r"^\| (D-\d+R?) \|"),
        ("THREATS_TO_VALIDITY.md", r"^\| (T\d+) \|"),
    ):
        found = re.findall(pat, doc_text(fname), re.M)
        check(len(found) == len(set(found)), f"duplicate IDs in {fname}")
        notes.append(f"{fname}: {len(found)} IDs")

    # ---------------------------------------------------------------- doc reference integrity
    refs: set[str] = set()
    for p in [*sorted(docs.glob("*.md")), root / "README.md"]:
        txt = p.read_text(encoding="utf-8")
        refs.update(re.findall(r"(?:docs|configs|scripts)/[\w/\-.]+\.(?:md|yaml|py)", txt))
        refs.update("docs/" + r for r in re.findall(r"\b([A-Z][A-Z_0-9]+\.md)\b", txt) if r != "README.md")
    missing_refs = sorted(r for r in refs if not (root / r).exists())
    check(not missing_refs, f"missing referenced files: {missing_refs}")
    notes.append(f"Document references checked: {len(refs)}")

    # ---------------------------------------------------------------- .gitignore
    must_ignore = [
        ".venv/x",
        "data/raw/a.csv",
        "data/processed/a.pt",
        "artifacts/checkpoints/m.pt",
        "artifacts/predictions/p.parquet",
        "artifacts/perturbations/g.npz",
        ".env",
        "kaggle.json",
        "logs/a.log",
        "artifacts/manifests/ledger.sqlite",
        "artifacts/test_access/authorization.json",
        "papers/x.pdf",
        "docs/evidence/paper.pdf",
        "data/manifests/splits/F1_train.json",
        "artifacts/graphs/abc/features/F3/TX/snapshot_01.npz",
    ]
    must_track = [
        "src/elliptic_gnn/models/gnn/ra_dirsage.py",
        "data/manifests/raw_hashes.json",
        "artifacts/manifests/ledger.jsonl",
        "artifacts/manifests/test_access_audit.jsonl",
        "artifacts/manifests/test_campaigns.json",
        "configs/models/sage.yaml",
        "scripts/validate_docs.py",
        "docs/evidence/kaggle_license_2026-01-01.png",
        "data/manifests/license_record.template.json",
        "requirements/lock-win-py312-cu124.txt",
    ]
    if not check_git:
        notes.append("Git ignore rules skipped (--skip-git)")
    else:
        try:
            for f in must_ignore:
                r = subprocess.run(["git", "check-ignore", "-q", f], cwd=root, check=False)
                check(r.returncode == 0, f".gitignore should ignore {f}")
            for f in must_track:
                r = subprocess.run(["git", "check-ignore", "-q", f], cwd=root, check=False)
                check(r.returncode == 1, f".gitignore must not ignore {f}")
            notes.append("Git ignore rules checked")
        except FileNotFoundError:
            notes.append("git not available: ignore rules NOT checked")

    return failures, notes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Documentation consistency validator")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--skip-git", action="store_true", help="skip the git check-ignore checks")
    args = parser.parse_args(argv)
    failures, notes = run(args.root.resolve(), check_git=not args.skip_git)
    for n in notes:
        print("  -", n)
    if failures:
        print(f"FAILED ({len(failures)}):")
        for f in failures:
            print("  x", f)
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
