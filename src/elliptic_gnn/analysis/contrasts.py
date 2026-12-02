"""Frozen PF1-PF8 family and the pre-specified secondary contrasts (SAP §7, §8a, §15-§17; amendment v1.0.6).

PF definitions are transcribed from STATISTICAL_ANALYSIS_PLAN §7 and RESEARCH_PROTOCOL §2 (RQ1-RQ4) and
checked against the frozen ``primary_family`` of ``research_protocol_v1.0.0.yaml`` and the
``statistical_analysis`` policy section. PF1 is resolved only from the **validation** summary of the main
development campaign (mean per-seed F3 validation AP among {sage, dirsage, dirsage_g, ra_dirsage} and {rf,
xgb}); a test-derived source, a tie or an incomplete seed set is refused. No contrast is added to, removed
from or redirected within the family.

Direction: every statistic is "A minus B" such that a positive value favours A (for PF7: -(RDA_A - RDA_B)).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml

from elliptic_gnn.analysis.inputs import CLEAN, E2_CONDITION, MAIN_MODELS, MODEL_SEEDS, ROBUSTNESS_MODELS
from elliptic_gnn.errors import IntegrityError

__all__ = [
    "PF1_CANDIDATES",
    "PF_FAMILY",
    "Arm",
    "Contrast",
    "primary_family",
    "resolve_pf1",
    "secondary_contrasts",
    "validate_contrast",
    "verify_family_against_protocol",
]

PF_FAMILY = tuple(f"PF{i}" for i in range(1, 9))
PF1_CANDIDATES = {"gnn": ("sage", "dirsage", "dirsage_g", "ra_dirsage"), "tabular": ("rf", "xgb")}
MAIN_SUMMARY = Path("artifacts/manifests/main/main_development_summary_FAZ7B-MAIN.json")
INTERPRETATION = (
    "Method D (SAP §17): estimation only; nominal 95 % bootstrap uncertainty interval (L = 1; under-coverage "
    "disclosed); exploratory sharp-null randomization p-value with descriptive Holm bookkeeping; no "
    "significance, superiority, equivalence or non-inferiority claim"
)
PF7_RULE = (
    "SAP §6.1: 'more robust' only if RDA is lower AND mean perturbed AP is not lower (point estimate); "
    "otherwise 'degrades less from a lower clean level' or no robustness statement"
)


@dataclass(frozen=True)
class Arm:
    model: str
    feature_set: str = "TX"
    condition: str = CLEAN  # clean | p2_max_rewired


@dataclass(frozen=True)
class Contrast:
    cid: str
    family: Literal["primary", "secondary"]
    rq: str
    question: str
    a: Arm
    b: Arm
    statistic: Literal["dAP", "-dRDA"]
    perturbation: str | None = None  # P1 | P2 for -dRDA
    metric: str = "pooled AP (seed mean of per-seed pooled AP)"
    eligibility: str = "all five paired model seeds with a complete, eligible prediction set"
    interpretation: str = INTERPRETATION

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["direction"] = (
            f"positive favours {self.a.model}"
            if self.statistic == "dAP"
            else f"positive favours {self.a.model} (lower RDA)"
        )
        d["seed_pairing"] = f"model seed s of A with model seed s of B, s in {list(MODEL_SEEDS)}"
        return d


def resolve_pf1(summary: dict[str, Any], feature_set: str = "TX") -> dict[str, Any]:
    """Frozen PF1 selection rule, from validation results only (never from test results)."""
    if summary.get("development_only") is not True or "VALIDATION" not in str(summary.get("label", "")):
        raise IntegrityError(
            "PF1 is selected from the development validation summary only (test-selected comparator)"
        )
    if summary.get("schema_id") != "main-development-summary/v1":
        raise IntegrityError("PF1 needs the main development summary (main-development-summary/v1)")
    vals: dict[str, dict[int, float]] = {}
    for s in summary.get("slots", []):
        if s.get("feature_set") == feature_set and s.get("fold") == "F3" and s.get("eligible"):
            vals.setdefault(str(s["model_id"]), {})[int(s["seed"])] = float(s["metrics"]["pooled_ap"])
    out: dict[str, Any] = {
        "feature_set": feature_set,
        "rule": "max mean per-seed F3 validation AP",
        "means": {},
    }
    for group, models in PF1_CANDIDATES.items():
        means = {}
        for m in models:
            if sorted(vals.get(m, {})) != list(MODEL_SEEDS):
                raise IntegrityError(f"PF1: {m}/{feature_set} lacks the five validation seeds")
            means[m] = float(np.mean([vals[m][s] for s in MODEL_SEEDS]))
        best = max(means.values())
        winners = sorted(m for m, v in means.items() if v == best)
        if len(winners) != 1:
            raise IntegrityError(f"PF1: tie among {winners}; a tie rule is not frozen (user decision needed)")
        out["means"][group] = means
        out[group] = winners[0]
    return out


def load_pf1(root: Path, feature_set: str = "TX") -> dict[str, Any]:
    summary = json.loads((Path(root) / MAIN_SUMMARY).read_text(encoding="utf-8"))
    return resolve_pf1(summary, feature_set) | {
        "source": MAIN_SUMMARY.as_posix(),
        "source_sha256": summary.get("manifest_sha256"),
    }


def primary_family(pf1: dict[str, Any]) -> list[Contrast]:
    g, t = pf1["gnn"], pf1["tabular"]
    return [
        Contrast(
            "PF1",
            "primary",
            "RQ1(a)",
            "Does the best GNN beat the best tabular model on TX?",
            Arm(g),
            Arm(t),
            "dAP",
        ),
        Contrast(
            "PF2",
            "primary",
            "RQ1(b)",
            "Does GraphSAGE on the real graph beat GraphSAGE trained and evaluated on the maximally "
            "degree-preserving rewired graph (E2-TOPO)?",
            Arm("sage"),
            Arm("sage", "TX", E2_CONDITION),
            "dAP",
        ),
        Contrast(
            "PF3",
            "primary",
            "RQ2(a)",
            "Does directional aggregation improve on GraphSAGE?",
            Arm("dirsage"),
            Arm("sage"),
            "dAP",
        ),
        Contrast(
            "PF4",
            "primary",
            "RQ2(b)",
            "Does node-specific directional gating improve on Dir-SAGE?",
            Arm("dirsage_g"),
            Arm("dirsage"),
            "dAP",
        ),
        Contrast(
            "PF5",
            "primary",
            "RQ3(a)",
            "Does reliability conditioning improve on the gated control?",
            Arm("ra_dirsage"),
            Arm("dirsage_g"),
            "dAP",
        ),
        Contrast(
            "PF6",
            "primary",
            "RQ3(b)",
            "Does reliability conditioning improve on the input-feature proxy control?",
            Arm("ra_dirsage"),
            Arm("ri_dirsage_g"),
            "dAP",
        ),
        Contrast(
            "PF7",
            "primary",
            "RQ4",
            "Does RA-DirSAGE degrade less than Dir-SAGE-G under P2 rewiring (RDA), with mean perturbed AP "
            "not "
            "lower?",
            Arm("ra_dirsage"),
            Arm("dirsage_g"),
            "-dRDA",
            "P2",
            metric="nominal-grid RDA under P2 (realisation mean -> per-seed RDA -> seed mean)",
            eligibility="five paired seeds; clean + 9 P2 realisations; no FAILED_REWIRING condition",
            interpretation=INTERPRETATION + "; " + PF7_RULE,
        ),
        Contrast(
            "PF8",
            "primary",
            "RQ3(c)",
            "Does reliability conditioning improve on the shuffled-proxy control?",
            Arm("ra_dirsage"),
            Arm("sp_dirsage"),
            "dAP",
        ),
    ]


def secondary_contrasts(pf1: dict[str, Any], pf1_by_fs: dict[str, dict[str, Any]]) -> list[Contrast]:
    """Pre-specified secondary (exploratory, unadjusted) contrasts: SAP §7 secondary list and §8a."""
    lab: Literal["primary", "secondary"] = "secondary"
    out: list[Contrast] = []
    for fs in ("LOCAL", "FULL"):
        sel = pf1_by_fs[fs]
        out.append(
            Contrast(
                f"S-PF1-{fs}",
                lab,
                "RQ1(a)/RQ6",
                f"PF1 analogue on {fs} (rule applied to {fs} validation)",
                Arm(sel["gnn"], fs),
                Arm(sel["tabular"], fs),
                "dAP",
            )
        )
        out.append(
            Contrast(
                f"S-PF1-{fs}-TXPAIR",
                lab,
                "RQ1(a)/RQ6",
                f"PF1 analogue on {fs} (TX-resolved pair)",
                Arm(pf1["gnn"], fs),
                Arm(pf1["tabular"], fs),
                "dAP",
            )
        )
        for cid, a, b in (
            ("PF3", "dirsage", "sage"),
            ("PF4", "dirsage_g", "dirsage"),
            ("PF5", "ra_dirsage", "dirsage_g"),
        ):
            out.append(
                Contrast(
                    f"S-{cid}-{fs}",
                    lab,
                    "RQ2/RQ3/RQ6",
                    f"{cid} analogue on {fs}",
                    Arm(a, fs),
                    Arm(b, fs),
                    "dAP",
                )
            )
    out.append(
        Contrast(
            "S-E2-DIRSAGE",
            lab,
            "RQ1(b)",
            "Dir-SAGE real vs E2-TOPO rewired (descriptive companion of PF2)",
            Arm("dirsage"),
            Arm("dirsage", "TX", E2_CONDITION),
            "dAP",
        )
    )
    out.append(
        Contrast(
            "S-UNIFORM",
            lab,
            "RQ2(b)",
            "Dir-SAGE-G vs uniform directional fusion (ablation)",
            Arm("dirsage_g"),
            Arm("dirsage_uniform"),
            "dAP",
        )
    )
    out.append(
        Contrast(
            "S-PF7-P1",
            lab,
            "RQ4",
            "PF7 analogue under P1 deletion",
            Arm("ra_dirsage"),
            Arm("dirsage_g"),
            "-dRDA",
            "P1",
            interpretation=INTERPRETATION + "; " + PF7_RULE,
        )
    )
    for o in ROBUSTNESS_MODELS:
        if o in ("ra_dirsage", "dirsage_g"):
            continue
        for pt in ("P1", "P2"):
            out.append(
                Contrast(
                    f"S-RDA-{pt}-RA-{o}",
                    lab,
                    "RQ4",
                    f"RA-DirSAGE vs {o} RDA under {pt} (descriptive)",
                    Arm("ra_dirsage"),
                    Arm(o),
                    "-dRDA",
                    pt,
                    interpretation=INTERPRETATION + "; " + PF7_RULE,
                )
            )
    for i, a in enumerate(MAIN_MODELS):
        for pair in (("TX", "LOCAL"), ("TX", "FULL"), ("LOCAL", "FULL")):
            out.append(
                Contrast(
                    f"S-FS-{a}-{pair[0]}-{pair[1]}",
                    lab,
                    "RQ6",
                    f"{a}: {pair[0]} minus {pair[1]} (not a leakage-inflation estimate)",
                    Arm(a, pair[0]),
                    Arm(a, pair[1]),
                    "dAP",
                )
            )
        del i
    return out


def validate_contrast(c: Contrast) -> None:
    """Refuse a contrast outside the frozen design (wrong feature set, condition or perturbation)."""
    for arm in (c.a, c.b):
        if arm.feature_set not in ("TX", "LOCAL", "FULL"):
            raise IntegrityError(f"{c.cid}: unknown feature set {arm.feature_set}")
        if arm.condition not in (CLEAN, E2_CONDITION):
            raise IntegrityError(f"{c.cid}: unknown graph condition {arm.condition}")
        if arm.condition == E2_CONDITION and (
            arm.model not in ("sage", "dirsage") or arm.feature_set != "TX"
        ):
            raise IntegrityError(f"{c.cid}: E2-TOPO exists only for sage/dirsage on TX")
    if c.statistic == "-dRDA":
        if c.perturbation not in ("P1", "P2"):
            raise IntegrityError(f"{c.cid}: RDA needs perturbation P1 or P2")
        if any(
            arm.model not in ROBUSTNESS_MODELS or arm.feature_set != "TX" or arm.condition != CLEAN
            for arm in (c.a, c.b)
        ):
            raise IntegrityError(
                f"{c.cid}: RDA contrasts use the six TX robustness models on the clean reference"
            )
    elif c.perturbation is not None:
        raise IntegrityError(f"{c.cid}: a dAP contrast has no perturbation condition")
    if c.a == c.b:
        raise IntegrityError(f"{c.cid}: a contrast compares two different arms")


def verify_family_against_protocol(root: Path, family: list[Contrast], pf1: dict[str, Any]) -> dict[str, Any]:
    """The family equals the frozen primary family (ids, order, RQ mapping, statistics, PF1 by the frozen
    rule).
    """
    proto = yaml.safe_load(
        (Path(root) / "configs/protocols/research_protocol_v1.0.0.yaml").read_text(encoding="utf-8")
    )
    pol = yaml.safe_load(
        (Path(root) / "configs/protocols/protocol_policies_v1.0.0.yaml").read_text(encoding="utf-8")
    )
    ids = [c.cid for c in family]
    problems = []
    if ids != list(proto["statistics"]["primary_family"]) or ids != list(
        pol["statistical_analysis"]["contrasts"]
    ):
        problems.append(f"family {ids} differs from the frozen primary family")
    expected = {
        "PF1": (pf1["gnn"], pf1["tabular"], "dAP", None),
        "PF2": ("sage", "sage", "dAP", None),
        "PF3": ("dirsage", "sage", "dAP", None),
        "PF4": ("dirsage_g", "dirsage", "dAP", None),
        "PF5": ("ra_dirsage", "dirsage_g", "dAP", None),
        "PF6": ("ra_dirsage", "ri_dirsage_g", "dAP", None),
        "PF7": ("ra_dirsage", "dirsage_g", "-dRDA", "P2"),
        "PF8": ("ra_dirsage", "sp_dirsage", "dAP", None),
    }
    for c in family:
        validate_contrast(c)
        e = expected.get(c.cid)
        if e is None or (c.a.model, c.b.model, c.statistic, c.perturbation) != e:
            problems.append(
                f"{c.cid}: {c.a.model} vs {c.b.model} {c.statistic} differs from the frozen definition"
            )
        if any(arm.feature_set != "TX" for arm in (c.a, c.b)):
            problems.append(f"{c.cid}: primary contrasts are TX")
    pf2 = next((c for c in family if c.cid == "PF2"), None)
    if pf2 is None or (pf2.a.condition, pf2.b.condition) != (CLEAN, E2_CONDITION):
        problems.append("PF2 compares the real graph with the E2-TOPO rewired graph")
    if any(c.family != "primary" for c in family):
        problems.append("the primary family contains a non-primary contrast")
    return {"passed": not problems, "problems": problems, "family": ids}
