"""Documentation validator: positive run on the repository and negative runs on temporary copies.

The negative tests corrupt only files inside ``tmp_path`` copies; the repository is never modified.
This replaces the Phase 0-R1 negative self-test that was not run.
"""

from __future__ import annotations

import importlib.util
import re
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest


def load_validator(repo_root: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("validate_docs", repo_root / "scripts/validate_docs.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_repository_passes(repo_root: Path) -> None:
    failures, notes = load_validator(repo_root).run(repo_root, check_git=True)
    assert failures == [], failures
    assert any("Git ignore rules checked" in n for n in notes)


def test_main_exit_codes(repo_root: Path, repo_copy: Path, capsys: pytest.CaptureFixture[str]) -> None:
    v = load_validator(repo_root)
    assert v.main(["--root", str(repo_root)]) == 0
    p = repo_copy / "configs/experiments/experiment_matrix_draft.yaml"
    p.write_text(
        p.read_text(encoding="utf-8").replace("training_runs: 265", "training_runs: 999"), encoding="utf-8"
    )
    assert v.main(["--root", str(repo_copy), "--skip-git"]) == 1
    assert "FAILED" in capsys.readouterr().out


def edit(rel: str, transform: Callable[[str], str]) -> Callable[[Path], None]:
    def apply(root: Path) -> None:
        p = root / rel
        new = transform(p.read_text(encoding="utf-8"))
        assert new != p.read_text(encoding="utf-8"), f"mutation of {rel} had no effect"
        p.write_text(new, encoding="utf-8")

    return apply


MATRIX = "configs/experiments/experiment_matrix_draft.yaml"
PROTO = "configs/protocols/research_protocol_draft.yaml"

NEGATIVE_CASES = {
    "training_fits_arithmetic": (
        edit(MATRIX, lambda t: t.replace("training_fits: 10\n", "training_fits: 9\n", 1)),
        "training_fits",
    ),
    "total_runs": (
        edit(MATRIX, lambda t: t.replace("training_runs: 265", "training_runs: 225")),
        "training_runs",
    ),
    "duplicate_group": (
        edit(MATRIX, lambda t: t.replace("  O-LR: {training_fits: 13}", "  E1-TX: {training_fits: 13}")),
        "duplicate experiment IDs",
    ),
    "fold_touches_test": (
        edit(PROTO, lambda t: t.replace("val: [29, 34]", "val: [29, 35]", 1)),
        "validation touches test",
    ),
    "fold_gap": (edit(PROTO, lambda t: t.replace("val: [17, 22]", "val: [18, 22]")), "gap or overlap"),
    "frozen_flag": (
        edit(PROTO, lambda t: t.replace("frozen: false", "frozen: true")),
        "frozen must be false",
    ),
    "pf_family": (
        edit("docs/STATISTICAL_ANALYSIS_PLAN.md", lambda t: t.replace("| PF7 |", "| PF8 |")),
        "primary family mismatch",
    ),
    "obsolete_name": (
        edit("docs/PROJECT_SCOPE.md", lambda t: t + "\nDA-Gated GraphSAGE\n"),
        "obsolete reference",
    ),
    "literature_counts": (
        edit(
            "docs/LITERATURE_REVIEW.md",
            lambda t: re.sub(r"(\*\*Counts[^*]*\*\*\s*)(\d+)", lambda m: m.group(1) + "99", t, count=1),
        ),
        "literature counts line",
    ),
    "unknown_citation": (
        edit("docs/PROJECT_SCOPE.md", lambda t: t + "\nSee L99.\n"),
        "unknown literature ID L99",
    ),
    "duplicate_decision": (
        edit("docs/DECISION_LOG.md", lambda t: t + "\n| D-15 | duplicate | x | PROPOSED |\n"),
        "duplicate IDs in DECISION_LOG.md",
    ),
    "missing_reference": (
        edit("docs/PROJECT_SCOPE.md", lambda t: t + "\nSee docs/NO_SUCH_FILE.md\n"),
        "missing referenced files",
    ),
    "rq_without_experiment": (
        edit(
            MATRIX,
            lambda t: t.replace(
                "research_questions: [RQ1, RQ2, RQ3, RQ4, RQ5, RQ6]",
                "research_questions: [RQ1, RQ2, RQ3, RQ4, RQ5, RQ6, RQ7]",
            ),
        ),
        "RQ7",
    ),
}


@pytest.mark.parametrize("case", sorted(NEGATIVE_CASES))
def test_negative_case_detected(repo_root: Path, repo_copy: Path, case: str) -> None:
    mutate, expected = NEGATIVE_CASES[case]
    mutate(repo_copy)
    failures, _ = load_validator(repo_root).run(repo_copy, check_git=False)
    assert any(expected in f for f in failures), failures


def test_repository_untouched_by_negative_tests(repo_root: Path) -> None:
    failures, _ = load_validator(repo_root).run(repo_root, check_git=False)
    assert failures == []
