"""Independent result consistency audit of the FAZ 9B reports against the FAZ 10 recomputation (amendment
v1.0.6).

Two layers: (1) the FAZ 9B aggregate table file ``artifacts/metrics/phase9b/final_test_tables.json`` (the
source of the FAZ 9B documents) is compared value by value at full precision with the FAZ 10 recomputation;
(2) every rounded number quoted in the FAZ 9B documents for the items the FAZ 10 instruction names is checked:
the full-precision value must round to the quoted value at the quoted precision. Discrepancies are returned as
errata candidates; original artifacts and reports are never modified.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from elliptic_gnn.analysis.inputs import MAIN_MODELS, MODEL_SEEDS, ROBUSTNESS_MODELS

__all__ = ["DOCUMENT_CLAIMS", "audit"]

FAZ9B_TABLES = Path("artifacts/metrics/phase9b/final_test_tables.json")
TOL = 1e-12


def _get(d: Any, *path: Any) -> Any:
    for p in path:
        if d is None:
            return None
        d = d.get(p) if isinstance(d, dict) else None
    return d


def _pf(results: dict[str, Any], cid: str, key: str = "estimate") -> float:
    block = results["primary"].get(cid) or results["secondary"].get(cid)
    return float(block["L1"][key])


def _clean_mean(results: dict[str, Any], arm: str) -> float:
    return float(results["descriptive"]["clean"]["by_arm"][arm]["pooled_ap"]["mean"])


def _rob(results: dict[str, Any], m: str, pt: str, key: str) -> float:
    return float(results["descriptive"]["robustness"]["summary"][f"{m}/{pt}"][key]["mean"])


#: (claim id, document, quoted value, decimals, extractor)
DOCUMENT_CLAIMS: tuple[tuple[str, str, float, int, Any], ...] = (
    (
        "RA - Dir-SAGE-G (PF5)",
        "PHASE_9B_REPORT / FINAL_TEST_ABLATION_RESULTS",
        -0.056,
        3,
        lambda r: _pf(r, "PF5"),
    ),
    ("Dir-SAGE - GraphSAGE (PF3)", "PHASE_9B_REPORT", 0.094, 3, lambda r: _pf(r, "PF3")),
    ("Dir-SAGE-G - uniform", "PHASE_9B_REPORT", 0.157, 3, lambda r: _pf(r, "S-UNIFORM")),
    ("RA - RI (PF6)", "PHASE_9B_REPORT", 0.019, 3, lambda r: _pf(r, "PF6")),
    ("RA - SP (PF8)", "PHASE_9B_REPORT", -0.069, 3, lambda r: _pf(r, "PF8")),
    (
        "Dir-SAGE real - rewired",
        "PHASE_9B_REPORT / FINAL_TEST_TOPOLOGY_RESULTS",
        0.124,
        3,
        lambda r: _pf(r, "S-E2-DIRSAGE"),
    ),
    (
        "GraphSAGE real - rewired (PF2)",
        "PHASE_9B_REPORT / FINAL_TEST_TOPOLOGY_RESULTS",
        -0.046,
        3,
        lambda r: _pf(r, "PF2"),
    ),
    (
        "Kendall tau TX-LOCAL",
        "FINAL_TEST_FEATURE_SENSITIVITY",
        0.238,
        3,
        lambda r: r["descriptive"]["kendall_tau"]["TX-LOCAL"]["tau"],
    ),
    (
        "Kendall tau TX-FULL",
        "FINAL_TEST_FEATURE_SENSITIVITY",
        0.143,
        3,
        lambda r: r["descriptive"]["kendall_tau"]["TX-FULL"]["tau"],
    ),
    (
        "Kendall tau LOCAL-FULL",
        "FINAL_TEST_FEATURE_SENSITIVITY",
        0.143,
        3,
        lambda r: r["descriptive"]["kendall_tau"]["LOCAL-FULL"]["tau"],
    ),
    (
        "E2 test pooled achieved ratio",
        "FINAL_TEST_TOPOLOGY_RESULTS",
        0.9909,
        4,
        lambda r: r["descriptive"]["e2_topology"]["test_graphs"]["pooled_edge_weighted_achieved_ratio"],
    ),
    (
        "E2 development pooled achieved ratio",
        "TOPOLOGY_EXPERIMENT_RESULTS",
        0.9941,
        4,
        lambda r: r["descriptive"]["e2_topology"]["development_graphs"][
            "pooled_edge_weighted_achieved_ratio"
        ],
    ),
    (
        "RA-DirSAGE TX test AP",
        "FINAL_TEST_RESULTS",
        0.4072,
        4,
        lambda r: _clean_mean(r, "ra_dirsage/TX/clean"),
    ),
    (
        "Dir-SAGE-G TX test AP",
        "FINAL_TEST_RESULTS",
        0.4636,
        4,
        lambda r: _clean_mean(r, "dirsage_g/TX/clean"),
    ),
    ("RF TX test AP", "FINAL_TEST_RESULTS", 0.5078, 4, lambda r: _clean_mean(r, "rf/TX/clean")),
    (
        "PF7 P2 RDA RA-DirSAGE",
        "FINAL_TEST_ROBUSTNESS_RESULTS",
        0.0515,
        4,
        lambda r: _rob(r, "ra_dirsage", "P2", "rda"),
    ),
    (
        "PF7 P2 RDA Dir-SAGE-G",
        "FINAL_TEST_ROBUSTNESS_RESULTS",
        0.0484,
        4,
        lambda r: _rob(r, "dirsage_g", "P2", "rda"),
    ),
    (
        "P1 RDA Dir-SAGE-G",
        "FINAL_TEST_ROBUSTNESS_RESULTS",
        0.0071,
        4,
        lambda r: _rob(r, "dirsage_g", "P1", "rda"),
    ),
    (
        "PF1 validation AP Dir-SAGE",
        "FAZ10_ANALYSIS_INPUT_READINESS",
        0.7978,
        4,
        lambda r: r["_pf1"]["means"]["gnn"]["dirsage"],
    ),
    (
        "PF1 validation AP XGBoost",
        "FAZ10_ANALYSIS_INPUT_READINESS",
        0.6371,
        4,
        lambda r: r["_pf1"]["means"]["tabular"]["xgb"],
    ),
)


def _cmp(
    name: str, reported: Any, recomputed: Any, problems: list[dict[str, Any]], checks: list[str]
) -> None:
    checks.append(name)
    if reported is None or recomputed is None:
        if reported != recomputed:
            problems.append({"item": name, "reported": reported, "recomputed": recomputed})
        return
    if isinstance(reported, (int, float)) and isinstance(recomputed, (int, float)):
        if not math.isclose(float(reported), float(recomputed), rel_tol=0, abs_tol=TOL):
            problems.append(
                {
                    "item": name,
                    "reported": reported,
                    "recomputed": recomputed,
                    "abs_difference": abs(float(reported) - float(recomputed)),
                }
            )
    elif reported != recomputed:
        problems.append({"item": name, "reported": reported, "recomputed": recomputed})


def audit(root: Path, results: dict[str, Any]) -> dict[str, Any]:
    from elliptic_gnn.analysis.contrasts import load_pf1

    root = Path(root)
    r = dict(results)
    r["_pf1"] = load_pf1(root)
    out: dict[str, Any] = {"tables_file": FAZ9B_TABLES.as_posix()}
    t9 = None
    if (root / FAZ9B_TABLES).is_file():
        t9 = json.loads((root / FAZ9B_TABLES).read_text(encoding="utf-8"))
    problems: list[dict[str, Any]] = []
    checks: list[str] = []
    if t9 is not None:
        d = results["descriptive"]
        for arm, block in t9.get("clean_results", {}).items():
            for k in ("pooled_ap", "macro_snapshot_ap", "roc_auc"):
                _cmp(
                    f"clean {arm} {k} mean",
                    _get(block, k, "mean"),
                    _get(d, "clean", "by_arm", arm, k, "mean"),
                    problems,
                    checks,
                )
        for fs in ("TX", "LOCAL", "FULL"):
            _cmp(
                f"ranking {fs}",
                [m for m, _ in t9.get(f"ranking_{fs}", [])],
                [m for m, _ in d["clean"]["rankings"][fs]],
                problems,
                checks,
            )
        for pair in ("TX-LOCAL", "TX-FULL", "LOCAL-FULL"):
            _cmp(
                f"kendall {pair} (FAZ 9B tau-a vs scipy tau-b)",
                _get(t9, "kendall_tau", pair),
                d["kendall_tau"][pair]["tau"],
                problems,
                checks,
            )
        for m in ("sage", "dirsage"):
            _cmp(
                f"E2 {m} real-rewired mean",
                _get(t9, "e2_topology", m, "real_minus_rewired", "mean"),
                d["e2_topology"]["test"][m]["real_minus_rewired"]["mean"],
                problems,
                checks,
            )
            _cmp(
                f"E2 {m} positive seeds",
                _get(t9, "e2_topology", m, "real_minus_rewired", "positive_seeds"),
                d["e2_topology"]["test"][m]["real_minus_rewired"]["positive"],
                problems,
                checks,
            )
        pmap = {
            "dirsage-sage": "PF3",
            "dirsage_g-dirsage": "PF4",
            "dirsage_g-dirsage_uniform": "S-UNIFORM",
            "ra_dirsage-dirsage_g": "PF5",
            "ra_dirsage-ri_dirsage_g": "PF6",
            "ra_dirsage-sp_dirsage": "PF8",
            "dirsage-xgb": "PF1",
        }
        for k, cid in pmap.items():
            _cmp(f"paired {k} mean", _get(t9, "paired_clean", k, "mean"), _pf(results, cid), problems, checks)
            _cmp(
                f"paired {k} positive seeds",
                _get(t9, "paired_clean", k, "positive_seeds"),
                (results["primary"].get(cid) or results["secondary"].get(cid))["L1"]["seed_level"][
                    "positive"
                ],
                problems,
                checks,
            )
        for m in ROBUSTNESS_MODELS:
            for pt in ("P1", "P2"):
                for k9, k10 in (
                    ("rda", "rda"),
                    ("mean_perturbed_ap", "mean_perturbed_ap"),
                    ("clean_ap", "clean_ap"),
                    ("worst_perturbed_ap", "worst_level_ap_within_type"),
                ):
                    _cmp(
                        f"robustness {m}/{pt} {k9}",
                        _get(t9, "robustness_summary", f"{m}/{pt}", k9, "mean"),
                        _get(d, "robustness", "summary", f"{m}/{pt}", k10, "mean"),
                        problems,
                        checks,
                    )
        for o in ("sage", "dirsage", "dirsage_g", "ri_dirsage_g", "sp_dirsage"):
            for pt in ("P1", "P2"):
                cid = (
                    "PF7"
                    if (o, pt) == ("dirsage_g", "P2")
                    else ("S-PF7-P1" if o == "dirsage_g" else f"S-RDA-{pt}-RA-{o}")
                )
                blk = results["primary"].get(cid) or results["secondary"][cid]
                _cmp(
                    f"joint criterion {pt} RA vs {o}",
                    _get(t9, "paired_robustness", f"{pt}/ra_dirsage-{o}", "joint_descriptive_criterion"),
                    blk["L1"]["joint_descriptive_criterion"]["met"],
                    problems,
                    checks,
                )
        for m in MAIN_MODELS:
            _cmp(
                f"temporal degradation {m}/TX",
                _get(t9, "temporal", f"{m}/TX/clean", "degradation_pre_minus_post", "mean"),
                d["temporal"]["arms"][f"{m}/TX/clean"]["degradation_pre_minus_post"]["mean"],
                problems,
                checks,
            )
    out["faz9b_table_checks"] = len(checks)
    out["faz9b_table_discrepancies"] = problems
    claims = []
    for cid, doc, quoted, dec, fn in DOCUMENT_CLAIMS:
        try:
            full = float(fn(r))
        except (KeyError, TypeError):
            claims.append({"claim": cid, "document": doc, "quoted": quoted, "status": "NOT_EVALUATED"})
            continue
        ok = round(full, dec) == round(quoted, dec)
        claims.append(
            {
                "claim": cid,
                "document": doc,
                "quoted": quoted,
                "decimals": dec,
                "full_precision": full,
                "status": "CONSISTENT" if ok else "DISCREPANT",
            }
        )
    out["document_claims"] = claims
    rounded = round(_clean_mean(results, "ra_dirsage/TX/clean"), 4) - round(
        _clean_mean(results, "dirsage_g/TX/clean"), 4
    )
    out["rounding_reconciliation"] = {
        "RA_minus_DirSAGE_G_full_precision_seed_mean_difference": _pf(results, "PF5"),
        "difference_of_rounded_table_means": rounded,
        "difference_of_full_precision_means": _clean_mean(results, "ra_dirsage/TX/clean")
        - _clean_mean(results, "dirsage_g/TX/clean"),
        "note": "the mean of per-seed differences equals the difference of means (same five seeds); "
        "differences "
        "taken from 4-decimal table entries can deviate by up to 1e-4 and are not used for calculations",
    }
    pf7 = results["primary"]["PF7"]["L1"]
    out["pf7"] = {
        "joint_descriptive_criterion": pf7["joint_descriptive_criterion"],
        "rda_a": pf7["rda_a"],
        "rda_b": pf7["rda_b"],
        "delta_mean_perturbed_ap": pf7["delta_mean_perturbed_ap"],
        "outcome": "NOT MET (descriptive)"
        if not pf7["joint_descriptive_criterion"]["met"]
        else "MET (descriptive)",
    }
    worst_def = []
    for m in ROBUSTNESS_MODELS:
        six = results["descriptive"]["robustness"]["summary"][f"{m}/worst_condition_ap_6"]["mean"]
        p1 = results["descriptive"]["robustness"]["summary"][f"{m}/P1"]["worst_level_ap_within_type"]["mean"]
        p2 = results["descriptive"]["robustness"]["summary"][f"{m}/P2"]["worst_level_ap_within_type"]["mean"]
        worst_def.append(
            {
                "model": m,
                "sap_worst_condition_ap_6_seed_mean": six,
                "faz9b_p1_within_type": p1,
                "faz9b_p2_within_type": p2,
            }
        )
    out["worst_condition_definition"] = {
        "finding": "FAZ 9B reported a within-type minimum ('P1 worst', 'P2 worst'); SAP §6.1 defines "
        "worst-condition AP "
        "as the minimum over the 6 conditions (2 types x 3 levels). The FAZ 9B values are correct for what "
        "they "
        "compute; the SAP quantity is added as a corrected derivative output",
        "values": worst_def,
        "seeds": list(MODEL_SEEDS),
    }
    out["passed"] = not problems and all(c["status"] == "CONSISTENT" for c in claims)
    return out
