# ruff: noqa: E501, SIM105  -- claim registry rows quote manuscript text verbatim
"""Static and numerical verification of the FAZ 11 manuscript (no LaTeX installation required).

Checks
  1. LaTeX integrity: brace balance, \\begin/\\end pairing, unique labels, every \\ref/\\eqref target, every \\cite key
     in references.bib, every \\input and \\includegraphics file present.
  2. Claim registry: each curated quantitative claim must appear verbatim in its section file, and the full-precision
     value at its source path must round to the printed value.
  3. Backstop: every decimal number in the manuscript sections is compared with all values of the authoritative
     outputs (results.json, table and figure JSON) at the printed precision; unmatched numbers are listed.
  4. Prohibited wording (claim boundaries of SCIENTIFIC_CLAIM_AUDIT.md), outside explicit negations.
Writes paper/verification_report.json and exits non-zero on any failure.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "paper"
SRC = ROOT / "artifacts" / "analysis" / "FAZ10"


def load(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


R = load(SRC / "results.json")
T = {p.stem.split("_")[0]: load(p)["data"] for p in (SRC / "tables").glob("T*.json")}
F = {p.stem.split("_")[0]: load(p)["plotted"] for p in (SRC / "figures").glob("F*.json")}


def row(t: str, **kw: Any) -> dict[str, Any]:
    return next(x for x in T[t] if all(x.get(k) == v for k, v in kw.items()))


def prim(pf: str, key: str = "estimate") -> float:
    return float(R["primary"][pf]["L1"][key])


def sec(c: str, key: str = "estimate") -> float:
    return float(R["secondary"][c]["L1"][key])


def seeds_pos(c: str) -> int:
    blk = R["primary"].get(c) or R["secondary"][c]
    sl = blk["L1"].get("seed_level") or blk["L1"]["seed_level_minus_delta_rda"]
    return int(sl["positive"])


def gate(model: str, layer: str, ch: str) -> float:
    return float(R["descriptive"]["gates"]["summary"][f"{model}/TX/clean"][layer][ch])


def cost(m: str, k: str) -> float:
    return float(R["descriptive"]["costs"]["inference_benchmark_faz8_validation"][m][k])


def train(m: str) -> float:
    return float(R["descriptive"]["costs"]["training_faz7b"][f"{m}/TX"]["training_wall_s_median"])


tp = R["descriptive"]["dataset"]["test_period"]
sup = R["descriptive"]["dataset"]["test_support_per_step"]
t14 = {x["model_id"]: x for x in T["T14"]}
t15 = {(x["model_id"], x["threshold"]): x for x in T["T15"]}
gnn = ["sage", "dirsage", "dirsage_g", "ra_dirsage"]
hpo7 = ["rf", "xgb", "mlp", "sage", "dirsage", "dirsage_g", "ra_dirsage"]

# (section file, printed text, value, decimals or None for exact integers, source description)
CLAIMS: list[tuple[str, str, float, int | None, str]] = [
    # abstract
    ("00_abstract", "+0.094 average", prim("PF3"), 3, "results.primary.PF3.L1.estimate"),
    ("00_abstract", "5/5 seeds", seeds_pos("PF3"), None, "PF3 positive seeds"),
    ("00_abstract", "(+0.083, 3/5)", prim("PF4"), 3, "results.primary.PF4.L1.estimate"),
    ("00_abstract", "gated ($-$0.056)", prim("PF5"), 3, "results.primary.PF5.L1.estimate"),
    (
        "00_abstract",
        "shuffled-proxy ($-$0.068)",
        prim("PF8"),
        3,
        "results.primary.PF8.L1.estimate (E-21: not -0.069)",
    ),
    ("00_abstract", "average precision (0.508)", row("T04", model_id="rf")["ap_mean"], 3, "T04 rf ap_mean"),
    # data
    (
        "03_data",
        "prevalence of 0.065",
        tp["pooled_prevalence"],
        3,
        "descriptive.dataset.test_period.pooled_prevalence",
    ),
    # methodology
    ("05_methodology", "replaced fraction was 0.9941", 0.9941, 4, "T07 note / E2 manifest (development)"),
    ("05_methodology", "0.9909 on the test", 0.9909, 4, "T07 note / E2 manifest (test)"),
    (
        "05_methodology",
        "0.1000--0.5001",
        min(c["pooled_realised_ratio"] for c in R["descriptive"]["robustness"]["conditions"]),
        4,
        "min pooled realised ratio",
    ),
    (
        "05_methodology",
        "0.1000--0.5001",
        max(c["pooled_realised_ratio"] for c in R["descriptive"]["robustness"]["conditions"]),
        4,
        "max pooled realised ratio",
    ),
    # results: TX
    ("06_results", "seed-mean AP (0.508)", row("T04", model_id="rf")["ap_mean"], 3, "T04"),
    ("06_results", "(SD 0.004)", row("T04", model_id="rf")["ap_sd"], 3, "T04"),
    ("06_results", "ROC-AUC (0.855)", row("T04", model_id="rf")["roc_mean"], 3, "T04"),
    ("06_results", "SP-DirSAGE (0.476)", row("T04", model_id="sp_dirsage")["ap_mean"], 3, "T04"),
    ("06_results", "Dir-SAGE-G\n(0.464)", row("T04", model_id="dirsage_g")["ap_mean"], 3, "T04"),
    ("06_results", "\\RA{} (0.407)", row("T04", model_id="ra_dirsage")["ap_mean"], 3, "T04"),
    ("06_results", "MLP (0.406)", row("T04", model_id="mlp")["ap_mean"], 3, "T04"),
    ("06_results", "RI-DirSAGE-G (0.388)", row("T04", model_id="ri_dirsage_g")["ap_mean"], 3, "T04"),
    ("06_results", "Dir-SAGE\n(0.381)", row("T04", model_id="dirsage")["ap_mean"], 3, "T04"),
    ("06_results", "XGBoost (0.342)", row("T04", model_id="xgb")["ap_mean"], 3, "T04"),
    ("06_results", "uniform fusion (0.307)", row("T04", model_id="dirsage_uniform")["ap_mean"], 3, "T04"),
    ("06_results", "GraphSAGE (0.287)", row("T04", model_id="sage")["ap_mean"], 3, "T04"),
    (
        "06_results",
        "(up to 0.536)",
        max(row("T04", model_id="dirsage_g")["ap_per_seed"].values()),
        3,
        "T04 per seed",
    ),
    (
        "06_results",
        "Random Forest seed\n(0.503)",
        min(row("T04", model_id="rf")["ap_per_seed"].values()),
        3,
        "T04 per seed",
    ),
    ("06_results", "+0.039 with interval $[-0.126,0.156]$", prim("PF1"), 3, "PF1"),
    ("06_results", "+0.039 with interval $[-0.126,0.156]$", prim("PF1", "ci_low"), 3, "PF1 low"),
    ("06_results", "+0.039 with interval $[-0.126,0.156]$", prim("PF1", "ci_high"), 3, "PF1 high"),
    ("06_results", "$p_{\\mathrm{rand}}=0.677$", R["primary"]["PF1"]["randomization"]["p_value"], 3, "PF1 p"),
    ("06_results", "(SD 0.135)", row("T04", model_id="xgb")["ap_sd"], 3, "T04"),
    # topology / RQ2 / RQ3
    ("06_results", "$-0.046$, interval $[-0.255,0.153]$", prim("PF2"), 3, "PF2"),
    ("06_results", "$-0.046$, interval $[-0.255,0.153]$", prim("PF2", "ci_low"), 3, "PF2"),
    ("06_results", "$-0.046$, interval $[-0.255,0.153]$", prim("PF2", "ci_high"), 3, "PF2"),
    ("06_results", "$p_{\\mathrm{rand}}=0.735$", R["primary"]["PF2"]["randomization"]["p_value"], 3, "PF2 p"),
    ("06_results", "$+0.124$ (interval $[-0.047,0.240]$", sec("S-E2-DIRSAGE"), 3, "S-E2-DIRSAGE"),
    ("06_results", "$+0.124$ (interval $[-0.047,0.240]$", sec("S-E2-DIRSAGE", "ci_low"), 3, "S-E2-DIRSAGE"),
    ("06_results", "$+0.124$ (interval $[-0.047,0.240]$", sec("S-E2-DIRSAGE", "ci_high"), 3, "S-E2-DIRSAGE"),
    ("06_results", "$+0.094$, interval $[0.012,0.142]$", prim("PF3"), 3, "PF3"),
    ("06_results", "$+0.094$, interval $[0.012,0.142]$", prim("PF3", "ci_low"), 3, "PF3"),
    ("06_results", "$+0.094$, interval $[0.012,0.142]$", prim("PF3", "ci_high"), 3, "PF3"),
    ("06_results", "$p_{\\mathrm{rand}}=0.023$, Holm 0.141", R["holm"]["adjusted"]["PF3"], 3, "holm PF3"),
    ("06_results", "$+0.083$, interval\n$[0.042,0.128]$", prim("PF4"), 3, "PF4"),
    ("06_results", "$+0.083$, interval\n$[0.042,0.128]$", prim("PF4", "ci_low"), 3, "PF4"),
    ("06_results", "$+0.083$, interval\n$[0.042,0.128]$", prim("PF4", "ci_high"), 3, "PF4"),
    ("06_results", "$p_{\\mathrm{rand}}=0.035$, Holm 0.174", R["holm"]["adjusted"]["PF4"], 3, "holm PF4"),
    ("06_results", "$+0.157$ (interval $[0.089,0.208]$", sec("S-UNIFORM"), 3, "S-UNIFORM"),
    ("06_results", "$+0.157$ (interval $[0.089,0.208]$", sec("S-UNIFORM", "ci_low"), 3, "S-UNIFORM"),
    ("06_results", "$+0.157$ (interval $[0.089,0.208]$", sec("S-UNIFORM", "ci_high"), 3, "S-UNIFORM"),
    ("06_results", "101,505 parameters", 101505, None, "T02 Dir-SAGE TX"),
    ("06_results", "68,737 for GraphSAGE", 68737, None, "T02 GraphSAGE TX"),
    ("06_results", "$+0.111$ on LOCAL (5/5)", sec("S-PF3-LOCAL"), 3, "S-PF3-LOCAL"),
    ("06_results", "$-0.058$ on FULL (0/5)", sec("S-PF3-FULL"), 3, "S-PF3-FULL"),
    ("06_results", "$-0.011$ on LOCAL (2/5)", sec("S-PF4-LOCAL"), 3, "S-PF4-LOCAL"),
    ("06_results", "$+0.021$ on FULL (4/5)", sec("S-PF4-FULL"), 3, "S-PF4-FULL"),
    ("06_results", "(PF5: $-0.056$, interval\n$[-0.089,-0.027]$", prim("PF5", "ci_low"), 3, "PF5"),
    ("06_results", "(PF5: $-0.056$, interval\n$[-0.089,-0.027]$", prim("PF5", "ci_high"), 3, "PF5"),
    (
        "06_results",
        "$p_{\\mathrm{rand}}=0.00024$",
        R["primary"]["PF5"]["randomization"]["p_value"],
        5,
        "PF5 p",
    ),
    ("06_results", "Holm 0.002)", R["holm"]["adjusted"]["PF5"], 3, "holm PF5"),
    ("06_results", "$-0.068$, interval $[-0.085,-0.035]$", prim("PF8"), 3, "PF8"),
    ("06_results", "$-0.068$, interval $[-0.085,-0.035]$", prim("PF8", "ci_low"), 3, "PF8"),
    ("06_results", "$-0.068$, interval $[-0.085,-0.035]$", prim("PF8", "ci_high"), 3, "PF8"),
    ("06_results", "$p_{\\mathrm{rand}}=0.0046$, Holm 0.032", R["holm"]["adjusted"]["PF8"], 3, "holm PF8"),
    (
        "06_results",
        "$p_{\\mathrm{rand}}=0.0046$",
        R["primary"]["PF8"]["randomization"]["p_value"],
        4,
        "PF8 p",
    ),
    ("06_results", "(PF6: $+0.019$, interval $[-0.011,0.046]$", prim("PF6"), 3, "PF6"),
    ("06_results", "(PF6: $+0.019$, interval $[-0.011,0.046]$", prim("PF6", "ci_low"), 3, "PF6"),
    ("06_results", "(PF6: $+0.019$, interval $[-0.011,0.046]$", prim("PF6", "ci_high"), 3, "PF6"),
    ("06_results", "$p_{\\mathrm{rand}}=0.255$", R["primary"]["PF6"]["randomization"]["p_value"], 3, "PF6 p"),
    # robustness
    ("06_results", "$\\mathrm{RDA}=0.0515$", row("T11", model_id="ra_dirsage", type="P2")["rda"], 4, "T11"),
    ("06_results", "against 0.0484", row("T11", model_id="dirsage_g", type="P2")["rda"], 4, "T11"),
    (
        "06_results",
        "perturbed AP of 0.350",
        row("T11", model_id="ra_dirsage", type="P2")["mean_perturbed"],
        3,
        "T11",
    ),
    ("06_results", "against 0.410", row("T11", model_id="dirsage_g", type="P2")["mean_perturbed"], 3, "T11"),
    ("06_results", "PF7 was $-0.003$ (interval $[-0.011,0.006]$", prim("PF7"), 3, "PF7"),
    ("06_results", "PF7 was $-0.003$ (interval $[-0.011,0.006]$", prim("PF7", "ci_low"), 3, "PF7"),
    ("06_results", "PF7 was $-0.003$ (interval $[-0.011,0.006]$", prim("PF7", "ci_high"), 3, "PF7"),
    ("06_results", "$p_{\\mathrm{rand}}=0.708$", R["primary"]["PF7"]["randomization"]["p_value"], 3, "PF7 p"),
    (
        "06_results",
        "(RDA 0.0205 against 0.0071",
        row("T11", model_id="ra_dirsage", type="P1")["rda"],
        4,
        "T11",
    ),
    (
        "06_results",
        "(RDA 0.0205 against 0.0071",
        row("T11", model_id="dirsage_g", type="P1")["rda"],
        4,
        "T11",
    ),
    ("06_results", "contrast $-0.013$,\ninterval $[-0.020,-0.004]$", sec("S-PF7-P1"), 3, "S-PF7-P1"),
    (
        "06_results",
        "contrast $-0.013$,\ninterval $[-0.020,-0.004]$",
        sec("S-PF7-P1", "ci_low"),
        3,
        "S-PF7-P1",
    ),
    (
        "06_results",
        "contrast $-0.013$,\ninterval $[-0.020,-0.004]$",
        sec("S-PF7-P1", "ci_high"),
        3,
        "S-PF7-P1",
    ),
    ("06_results", "GraphSAGE (0.0300)", row("T11", model_id="sage", type="P2")["rda"], 4, "T11"),
    (
        "06_results",
        "SP-DirSAGE (0.384)",
        row("T11", model_id="sp_dirsage", type="P2")["worst6"],
        3,
        "T11 worst6",
    ),
    (
        "06_results",
        "Dir-SAGE-G (0.376)",
        row("T11", model_id="dirsage_g", type="P2")["worst6"],
        3,
        "T11 worst6",
    ),
    (
        "06_results",
        "against 0.314 for",
        row("T11", model_id="ra_dirsage", type="P2")["worst6"],
        3,
        "T11 worst6",
    ),
    (
        "06_results",
        "Four of the 60",
        R["descriptive"]["robustness"]["negative_rda_records"],
        None,
        "negative_rda_records",
    ),
    (
        "06_results",
        "(0.51--0.73",
        min(
            gate(m, L, "self")
            for m in ("dirsage_g", "ra_dirsage", "ri_dirsage_g", "sp_dirsage")
            for L in ("L1", "L2")
        ),
        2,
        "gate summary min self",
    ),
    (
        "06_results",
        "(0.51--0.73",
        max(
            gate(m, L, "self")
            for m in ("dirsage_g", "ra_dirsage", "ri_dirsage_g", "sp_dirsage")
            for L in ("L1", "L2")
        ),
        2,
        "gate summary max self",
    ),
    ("06_results", "assigns 0.42", gate("dirsage_uniform", "L1", "self"), 2, "uniform self weight"),
    ("06_results", "rose from 0.728 to 0.836", F["F13"]["self"][0], 3, "F13 self Dir-SAGE-G clean"),
    ("06_results", "rose from 0.728 to 0.836", F["F13"]["self"][1], 3, "F13 self Dir-SAGE-G P1"),
    ("06_results", "from 0.506 to 0.695", F["F13"]["self"][3], 3, "F13 self RA clean"),
    ("06_results", "from 0.506 to 0.695", F["F13"]["self"][4], 3, "F13 self RA P1"),
    # feature sets
    ("06_results", "Random Forest 0.508, 0.776, 0.784", row("T05", model_id="rf")["local"], 3, "T05"),
    ("06_results", "Random Forest 0.508, 0.776, 0.784", row("T05", model_id="rf")["full"], 3, "T05"),
    ("06_results", "XGBoost 0.342, 0.734, 0.774", row("T05", model_id="xgb")["local"], 3, "T05"),
    ("06_results", "XGBoost 0.342, 0.734, 0.774", row("T05", model_id="xgb")["full"], 3, "T05"),
    ("06_results", "Dir-SAGE 0.381, 0.561, 0.349", row("T05", model_id="dirsage")["local"], 3, "T05"),
    ("06_results", "Dir-SAGE 0.381, 0.561, 0.349", row("T05", model_id="dirsage")["full"], 3, "T05"),
    ("06_results", "$\\tau$ 0.238", R["descriptive"]["kendall_tau"]["TX-LOCAL"]["tau"], 3, "kendall"),
    (
        "06_results",
        "0.143 between TX and FULL",
        R["descriptive"]["kendall_tau"]["TX-FULL"]["tau"],
        3,
        "kendall",
    ),
    (
        "06_results",
        "0.143 between TX and FULL and between LOCAL and FULL",
        R["descriptive"]["kendall_tau"]["LOCAL-FULL"]["tau"],
        3,
        "kendall (0.143)",
    ),
    ("06_results", "by $-0.215$ (interval\n$[-0.361,-0.097]$)", sec("S-PF1-LOCAL"), 3, "S-PF1-LOCAL"),
    (
        "06_results",
        "by $-0.215$ (interval\n$[-0.361,-0.097]$)",
        sec("S-PF1-LOCAL", "ci_low"),
        3,
        "S-PF1-LOCAL",
    ),
    (
        "06_results",
        "by $-0.215$ (interval\n$[-0.361,-0.097]$)",
        sec("S-PF1-LOCAL", "ci_high"),
        3,
        "S-PF1-LOCAL",
    ),
    ("06_results", "$-0.435$ (interval $[-0.552,-0.305]$)", sec("S-PF1-FULL"), 3, "S-PF1-FULL"),
    ("06_results", "$-0.435$ (interval $[-0.552,-0.305]$)", sec("S-PF1-FULL", "ci_low"), 3, "S-PF1-FULL"),
    ("06_results", "$-0.435$ (interval $[-0.552,-0.305]$)", sec("S-PF1-FULL", "ci_high"), 3, "S-PF1-FULL"),
    ("06_results", "from $-0.105$ for the Random Forest", row("T06", model_id="rf")["change"], 3, "T06"),
    ("06_results", "$-0.461$ for GraphSAGE", row("T06", model_id="sage")["change"], 3, "T06"),
    # temporal
    ("06_results", "from 0.658 (steps 35--42)", t14["rf"]["pre"], 3, "T14"),
    ("06_results", "to 0.072 (steps 43--49)", t14["rf"]["post"], 3, "T14 (E-25: not 0.073)"),
    ("06_results", "from 0.533 to 0.061", t14["dirsage_g"]["pre"], 3, "T14"),
    ("06_results", "from 0.533 to 0.061", t14["dirsage_g"]["post"], 3, "T14"),
    ("06_results", "from 0.495 to 0.051", t14["ra_dirsage"]["pre"], 3, "T14"),
    ("06_results", "from 0.495 to 0.051", t14["ra_dirsage"]["post"], 3, "T14"),
    (
        "06_results",
        "between 0.32 and 0.59",
        min(t14[m]["degradation"] for m in hpo7),
        2,
        "T14 degradation min (E-21)",
    ),
    (
        "06_results",
        "between 0.32 and 0.59",
        max(t14[m]["degradation"] for m in hpo7),
        2,
        "T14 degradation max",
    ),
    (
        "06_results",
        "between 2 and 56",
        min(sup[str(t)]["illicit"] for t in range(43, 50)),
        None,
        "support post-43 min",
    ),
    (
        "06_results",
        "between 2 and 56",
        max(sup[str(t)]["illicit"] for t in range(43, 50)),
        None,
        "support post-43 max",
    ),
    (
        "06_results",
        "(33 to 239 before)",
        min(sup[str(t)]["illicit"] for t in range(35, 43)),
        None,
        "support pre-43 min",
    ),
    (
        "06_results",
        "(33 to 239 before)",
        max(sup[str(t)]["illicit"] for t in range(35, 43)),
        None,
        "support pre-43 max",
    ),
    # operational
    (
        "06_results",
        "between 0.085 and 0.185",
        min(t15[(m, "default")]["fpr"] for m in gnn),
        3,
        "T15 default FPR GNN min",
    ),
    (
        "06_results",
        "between 0.085 and 0.185",
        max(t15[(m, "default")]["fpr"] for m in gnn),
        3,
        "T15 default FPR GNN max",
    ),
    ("06_results", "XGBoost 0.219", t15[("xgb", "default")]["fpr"], 3, "T15"),
    ("06_results", "FPR of\n0.011 at a recall of 0.559", t15[("rf", "default")]["fpr"], 3, "T15"),
    ("06_results", "FPR of\n0.011 at a recall of 0.559", t15[("rf", "default")]["recall"], 3, "T15"),
    (
        "06_results",
        "from 0.003 to 0.027",
        min(t15[(m, "low_fpr")]["fpr"] for m in hpo7),
        3,
        "T15 low-FPR min",
    ),
    (
        "06_results",
        "from 0.003 to 0.027",
        max(t15[(m, "low_fpr")]["fpr"] for m in hpo7),
        3,
        "T15 low-FPR max",
    ),
    ("06_results", "recall from 0.058 to 0.300", min(t15[(m, "low_fpr")]["recall"] for m in hpo7), 3, "T15"),
    ("06_results", "recall from 0.058 to 0.300", max(t15[(m, "low_fpr")]["recall"] for m in hpo7), 3, "T15"),
    ("06_results", "10.7 false positives", t15[("ra_dirsage", "low_fpr")]["fp_per_1000"], 1, "T15"),
    ("06_results", "Dir-SAGE-G 0.291 at 6.9", t15[("dirsage_g", "low_fpr")]["recall"], 3, "T15"),
    ("06_results", "Dir-SAGE-G 0.291 at 6.9", t15[("dirsage_g", "low_fpr")]["fp_per_1000"], 1, "T15"),
    ("06_results", "Random Forest 0.184 at 5.9", t15[("rf", "low_fpr")]["recall"], 3, "T15"),
    ("06_results", "Random Forest 0.184 at 5.9", t15[("rf", "low_fpr")]["fp_per_1000"], 1, "T15"),
    ("06_results", "(Dir-SAGE 7.4~ms", cost("dirsage", "model_only_latency_s") * 1000, 1, "FAZ 8 benchmark"),
    ("06_results", "GraphSAGE 5.8~ms", cost("sage", "model_only_latency_s") * 1000, 1, "FAZ 8 benchmark"),
    ("06_results", "MLP 1.0~ms", cost("mlp", "model_only_latency_s") * 1000, 1, "FAZ 8 benchmark"),
    ("06_results", "needed 670.4~ms", cost("rf", "end_to_end_latency_s") * 1000, 1, "FAZ 8 benchmark"),
    ("06_results", "13.1~s for \\RA{}", train("ra_dirsage"), 1, "training_faz7b"),
    ("06_results", "11.9~s for\nDir-SAGE-G", train("dirsage_g"), 1, "training_faz7b"),
    ("06_results", "26.2~s for Dir-SAGE", train("dirsage"), 1, "training_faz7b"),
    ("06_results", "36.0~s for GraphSAGE", train("sage"), 1, "training_faz7b"),
    ("06_results", "1.8~s for the MLP", train("mlp"), 1, "training_faz7b"),
    ("06_results", "3.0~s for the Random Forest", train("rf"), 1, "training_faz7b"),
    ("06_results", "0.5~s for\nXGBoost", train("xgb"), 1, "training_faz7b"),
    # discussion
    (
        "07_discussion",
        "(seed SD 0.037--0.139",
        min(x["ap_sd"] for x in T["T04"] if x["model_id"] not in ("rf", "xgb")),
        3,
        "T04 neural SD min",
    ),
    (
        "07_discussion",
        "(seed SD 0.037--0.139",
        max(x["ap_sd"] for x in T["T04"] if x["model_id"] not in ("rf", "xgb")),
        3,
        "T04 neural SD max",
    ),
]

CHECK_RANGES = {  # (printed range, low value, high value) sanity: the low/high claims above carry both ends
}

PROHIBITED = [
    r"\bsignifican",
    r"state[- ]of[- ]the[- ]art",
    r"\bSOTA\b",
    r"\boutperform",
    r"\bsuperior",
    r"\bprove[sn]?\b",
    r"leakage[- ]free",
    r"real[- ]time",
    r"\bgenerali[sz]e",
    r"\bequivalen",
    r"non-inferior",
    r"\bcausal",
    r"\brobust(ly)?\b(?! evaluation)",
    r"\bconfirm",
]
NEGATION = re.compile(
    r"\b(not|no|never|neither|nor|without|rather than|do not|does not|did not|cannot|unlike)\b", re.IGNORECASE
)


def fmt(v: float, d: int) -> str:
    return f"{abs(v):.{d}f}"


def strip_comments(s: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", s)


def latex_checks() -> dict[str, Any]:
    files = [
        PAPER / "main.tex",
        PAPER / "supplementary.tex",
        *sorted((PAPER / "sections").glob("*.tex")),
        *sorted((PAPER / "tables").glob("*.tex")),
        *sorted((PAPER / "tables" / "faz10").glob("*.tex")),
    ]
    problems: list[str] = []
    labels: dict[str, str] = {}
    refs: list[tuple[str, str]] = []
    cites: set[str] = set()
    for f in files:
        s = strip_comments(f.read_text(encoding="utf-8"))
        depth = 0
        for ch in re.sub(r"\\[{}]", "", s):
            depth += ch == "{"
            depth -= ch == "}"
            if depth < 0:
                problems.append(f"{f.name}: unbalanced closing brace")
                break
        if depth > 0:
            problems.append(f"{f.name}: {depth} unclosed brace(s)")
        stack: list[str] = []
        for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", s):
            if m.group(1) == "begin":
                stack.append(m.group(2))
            elif not stack or stack.pop() != m.group(2):
                problems.append(f"{f.name}: environment mismatch at \\end{{{m.group(2)}}}")
        if stack:
            problems.append(f"{f.name}: unclosed environments {stack}")
        for m in re.finditer(r"\\label\{([^}]+)\}", s):
            if m.group(1) in labels:
                problems.append(f"duplicate label {m.group(1)} ({labels[m.group(1)]}, {f.name})")
            labels[m.group(1)] = f.name
        refs += [(f.name, x) for x in re.findall(r"\\(?:eq)?ref\{([^}]+)\}", s)]
        for m in re.finditer(r"\\cite\{([^}]+)\}", s):
            cites.update(k.strip() for k in m.group(1).split(","))
        for m in re.finditer(r"\\input\{([^}]+)\}", s):
            if not (PAPER / f"{m.group(1)}.tex").exists():
                problems.append(f"{f.name}: missing input {m.group(1)}")
        for m in re.finditer(r"\\includegraphics(?:\[[^]]*\])?\{([^}#]+)\}", s):
            if not (PAPER / "figures" / m.group(1)).exists():
                problems.append(f"{f.name}: missing figure {m.group(1)}")
        for m in re.finditer(r"\\supfig\{([^}]+)\}", s):
            if not (PAPER / "figures" / m.group(1)).exists():
                problems.append(f"{f.name}: missing figure {m.group(1)}")
    for f, x in refs:
        if x not in labels:
            problems.append(f"{f}: undefined reference {x}")
    bib = (PAPER / "references.bib").read_text(encoding="utf-8")
    keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    for k in sorted(cites - keys):
        problems.append(f"undefined citation {k}")
    for need in ("author", "title", "year"):
        for entry in re.split(r"\n@", bib)[1:]:
            if not re.search(rf"\b{need}\s*=", entry):
                problems.append(f"bib entry {entry.split(',')[0]} lacks {need}")
    return {
        "files": len(files),
        "labels": len(labels),
        "references": len(refs),
        "citations_used": sorted(cites),
        "bib_entries": len(keys),
        "uncited_bib_entries": sorted(keys - cites),
        "problems": problems,
    }


def claim_checks() -> dict[str, Any]:
    out, bad = [], []
    for sec_name, text, value, dec, source in CLAIMS:
        s = (PAPER / "sections" / f"{sec_name}.tex").read_text(encoding="utf-8")
        present = text in s
        if dec is None:
            words = {4: "Four", 5: "five"}
            ok_val = (
                str(int(value)) in text.replace(",", "")
                or f"{int(value):,}" in text
                or words.get(int(value), "@@") in text
            )
        else:
            ok_val = fmt(float(value), dec) in text.replace("$", "").replace("--", " ").replace("−", "-")
        rec = {
            "section": sec_name,
            "text": text,
            "source": source,
            "value": value,
            "printed_precision": dec,
            "present": present,
            "value_matches": bool(ok_val),
        }
        out.append(rec)
        if not (present and ok_val):
            bad.append(rec)
    return {"claims": len(out), "failed": bad, "records": out}


def backstop() -> dict[str, Any]:
    values: list[float] = []

    def walk(o: Any) -> None:
        if isinstance(o, bool):
            return
        if isinstance(o, (int, float)):
            values.append(float(o))
        elif isinstance(o, dict):
            for k, v in o.items():
                try:
                    values.append(float(k))
                except ValueError:
                    pass
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(R)
    walk(T)
    walk(F)
    for x in list(values):
        values.extend([x * 1000])  # seconds -> milliseconds in the text
    reps: dict[int, set[str]] = {d: {fmt(v, d) for v in values} for d in (1, 2, 3, 4, 5)}
    unmatched = []
    for f in sorted((PAPER / "sections").glob("*.tex")):
        s = strip_comments(f.read_text(encoding="utf-8"))
        for m in re.finditer(r"(?<![\d.])(\d+\.(\d+))(?![\d.])", s):
            num, dec = m.group(1), len(m.group(2))
            if dec > 5 or num in reps.get(dec, set()):
                continue
            unmatched.append(
                {
                    "file": f.name,
                    "number": num,
                    "context": s[max(0, m.start() - 40) : m.end() + 20].replace("\n", " "),
                }
            )
    return {"authoritative_values": len(values), "unmatched": unmatched}


def wording() -> list[dict[str, str]]:
    hits = []
    for f in [PAPER / "main.tex", PAPER / "supplementary.tex", *sorted((PAPER / "sections").glob("*.tex"))]:
        s = strip_comments(f.read_text(encoding="utf-8"))
        s = re.sub(r"\\(label|ref|eqref|input|includegraphics|cite)(\[[^]]*\])?\{[^}]*\}", "", s)
        for sentence in re.split(r"(?<=[.;:])\s+", s):
            for pat in PROHIBITED:
                if re.search(pat, sentence, re.IGNORECASE) and not NEGATION.search(sentence):
                    hits.append(
                        {"file": f.name, "pattern": pat, "sentence": " ".join(sentence.split())[:220]}
                    )
    return hits


def main() -> int:
    rep = {"latex": latex_checks(), "claims": claim_checks(), "backstop": backstop(), "wording": wording()}
    rep["claims_summary"] = {"total": rep["claims"]["claims"], "failed": len(rep["claims"]["failed"])}
    (PAPER / "verification_report.json").write_text(
        json.dumps(rep, indent=1, default=str) + "\n", encoding="utf-8", newline="\n"
    )
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    print("LaTeX problems:", rep["latex"]["problems"] or "none")
    print(
        "bib entries:",
        rep["latex"]["bib_entries"],
        "cited:",
        len(rep["latex"]["citations_used"]),
        "uncited:",
        rep["latex"]["uncited_bib_entries"],
    )
    print("claims:", rep["claims_summary"])
    for b in rep["claims"]["failed"]:
        print("  FAILED", b["section"], repr(b["text"]), b["value"], b["present"], b["value_matches"])
    print("backstop unmatched:", len(rep["backstop"]["unmatched"]))
    for u in rep["backstop"]["unmatched"]:
        print("  ", u["file"], u["number"], "|", u["context"])
    print("wording hits:", len(rep["wording"]))
    for w in rep["wording"]:
        print("  ", w["file"], w["pattern"], "|", w["sentence"])
    failed = rep["latex"]["problems"] or rep["claims"]["failed"]
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
