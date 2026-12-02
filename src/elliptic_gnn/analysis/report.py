"""Publication tables (machine-readable JSON + IEEE-style LaTeX fragments) and figures (SVG + PNG) (v1.0.6).

Every table is built from ``results`` only (full precision in JSON; rounding only in LaTeX). Every figure is
drawn from the tables and writes a sidecar JSON of the plotted values, which :func:`check_figure_sources`
regenerates and compares. Styling: no significance stars, no bolding of any model, identity by label (single
neutral hue for model comparisons), at most three series colours from the Okabe-Ito set plus marker/line-style
redundancy for grayscale. Uncertainty intervals are labelled "nominal 95 % bootstrap interval"; points are
seed means, whiskers are labelled.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

__all__ = [
    "FIGURES",
    "NAMES",
    "build_tables",
    "check_figure_sources",
    "to_latex",
    "write_figures",
    "write_tables",
]

NAMES = {
    "rf": "RF",
    "xgb": "XGBoost",
    "mlp": "MLP",
    "sage": "GraphSAGE",
    "dirsage": "Dir-SAGE",
    "dirsage_g": "Dir-SAGE-G",
    "ra_dirsage": "RA-DirSAGE",
    "ri_dirsage_g": "RI-DirSAGE-G",
    "sp_dirsage": "SP-DirSAGE",
    "dirsage_uniform": "Uniform Dir-SAGE",
}
MAIN = ("rf", "xgb", "mlp", "sage", "dirsage", "dirsage_g", "ra_dirsage")
ROB = ("sage", "dirsage", "dirsage_g", "ra_dirsage", "ri_dirsage_g", "sp_dirsage")
SERIES = ("#0072B2", "#D55E00", "#009E73")  # Okabe-Ito blue, vermillion, bluish green
NEUTRAL, INK, GRID = "#4d4d4d", "#222222", "#e3e3e3"
MARKERS = ("o", "s", "^")
LINES = ("-", "--", ":")
NOTE_CI = "whiskers: nominal 95 % bootstrap interval (L = 1); under-coverage disclosed; exploratory"


def _n(m: str) -> str:
    return NAMES.get(m, m)


def _arm(a: dict[str, Any]) -> str:
    """Display name of a contrast arm (graph condition and non-TX feature set appended)."""
    name = _n(a["model"]) + (" (rewired)" if a.get("condition") == "p2_max_rewired" else "")
    return name + (f" [{a['feature_set']}]" if a.get("feature_set", "TX") != "TX" else "")


def _s(stats: dict[str, Any] | None, k: str = "mean") -> Any:
    return None if stats is None else stats.get(k)


# ================================================================ tables
def _t(
    title: str, columns: list[tuple[str, str, int | None]], rows: list[dict[str, Any]], note: str
) -> dict[str, Any]:
    """columns: (key, header, decimals or None for text)."""
    return {
        "title": title,
        "columns": [{"key": k, "header": h, "decimals": d} for k, h, d in columns],
        "data": rows,
        "note": note,
    }


def build_tables(r: dict[str, Any]) -> dict[str, dict[str, Any]]:
    d = r["descriptive"]
    clean = d["clean"]["by_arm"]
    tb: dict[str, dict[str, Any]] = {}
    ds = d["dataset"]
    tb["T01_dataset"] = _t(
        "Dataset and temporal split characteristics",
        [
            ("split", "Split", None),
            ("steps", "Steps", None),
            ("transactions", "Transactions", 0),
            ("labelled", "Labelled", 0),
            ("illicit", "Illicit", 0),
            ("prevalence", "Prevalence", 3),
        ],
        [
            {
                "split": f"{p['fold']} {p['role']}",
                "steps": f"{p['steps']['start']}-{p['steps']['end']}",
                "transactions": p["n_transactions"],
                "labelled": p["n_labelled"],
                "illicit": None,
                "prevalence": None,
            }
            for p in ds["partitions"]
        ]
        + [
            {
                "split": "Test (locked)",
                "steps": "35-49",
                "transactions": None,
                "labelled": ds["test_period"]["labelled"],
                "illicit": ds["test_period"]["illicit"],
                "prevalence": ds["test_period"]["pooled_prevalence"],
            }
        ],
        "Elliptic Bitcoin dataset (CC BY-NC-ND 4.0). Unknown-label nodes are graph context only.",
    )
    cfg = d["configurations"]
    tb["T02_architecture"] = _t(
        "Model architectures and trainable parameters",
        [("model", "Model", None), ("feature_set", "Features", None), ("parameters", "Parameters", 0)],
        [
            {
                "model": _n(k.split("/")[0]),
                "feature_set": k.split("/")[1],
                "parameters": v[0] if len(v) == 1 else None,
                "parameters_all": v,
            }
            for k, v in cfg["parameters"].items()
        ],
        "Trainable parameters of the final checkpoints (tree ensembles: not applicable).",
    )
    tb["T03_hyperparameters"] = _t(
        "Selected hyperparameters (F1-F3 rolling-origin HPO; inherited controls)",
        [
            ("model", "Model", None),
            ("candidate", "Candidate", None),
            ("hidden_dim", "Hidden", 0),
            ("num_layers", "Layers", 0),
            ("dropout", "Dropout", 2),
            ("lr", "LR", None),
            ("weight_decay", "WD", None),
        ],
        [
            {
                "model": _n(m),
                "candidate": c.get("candidate"),
                "hidden_dim": c.get("hidden_dim"),
                "num_layers": c.get("num_layers"),
                "dropout": c.get("dropout"),
                "lr": c.get("training.lr"),
                "weight_decay": c.get("training.weight_decay"),
                "all": c,
            }
            for m, c in cfg["selected"].items()
        ],
        f"Inherited configurations: {cfg['inherited']}.",
    )
    tb["T04_tx_primary"] = _t(
        "TX (primary) locked-test results, mean (SD) over five seeds",
        [
            ("model", "Model", None),
            ("ap_mean", "Pooled AP", 4),
            ("ap_sd", "SD", 4),
            ("macro_mean", "Macro AP", 4),
            ("roc_mean", "ROC-AUC", 4),
        ],
        [
            {
                "model": _n(m),
                "model_id": m,
                "ap_mean": _s(clean[f"{m}/TX/clean"]["pooled_ap"]),
                "ap_sd": _s(clean[f"{m}/TX/clean"]["pooled_ap"], "sd"),
                "ap_per_seed": clean[f"{m}/TX/clean"]["pooled_ap"]["per_seed"],
                "macro_mean": _s(clean[f"{m}/TX/clean"]["macro_snapshot_ap"]),
                "roc_mean": _s(clean[f"{m}/TX/clean"]["roc_auc"]),
            }
            for m in (*MAIN, "ri_dirsage_g", "sp_dirsage", "dirsage_uniform")
        ],
        "Descriptive seed means and sample SD (ddof = 1); SD is seed variability, not temporal uncertainty.",
    )
    tb["T05_local_full"] = _t(
        "LOCAL and FULL (secondary) results",
        [("model", "Model", None), ("tx", "TX AP", 4), ("local", "LOCAL AP", 4), ("full", "FULL AP", 4)],
        [
            {
                "model": _n(m),
                "model_id": m,
                **{fs.lower(): _s(clean[f"{m}/{fs}/clean"]["pooled_ap"]) for fs in ("TX", "LOCAL", "FULL")},
            }
            for m in MAIN
        ],
        "LOCAL contains address aggregates computed after the test period (M2); FULL adds precomputed "
        "neighbourhood aggregates. Differences are not leakage-inflation estimates.",
    )
    vt = d["validation_vs_test"]
    tb["T06_validation_vs_test"] = _t(
        "F3 validation versus locked test (TX)",
        [
            ("model", "Model", None),
            ("validation", "Validation AP", 4),
            ("test", "Test AP", 4),
            ("change", "Change", 4),
            ("val_rank", "Val. rank", 0),
            ("test_rank", "Test rank", 0),
        ],
        [
            {
                "model": _n(m),
                "model_id": m,
                "validation": vt["TX"]["models"][m]["validation"]["mean"],
                "test": vt["TX"]["models"][m]["test"]["mean"],
                "change": vt["TX"]["models"][m]["test_minus_validation"]["mean"],
                "val_rank": vt["TX"]["validation_ranking"].index(m) + 1,
                "test_rank": vt["TX"]["test_ranking"].index(m) + 1,
            }
            for m in MAIN
        ],
        "Validation: steps 29-34; test: steps 35-49. The validation ranking did not transfer.",
    )

    def eff(cid: str) -> dict[str, Any]:
        blk = r["primary"].get(cid) or r["secondary"][cid]
        l1 = blk["L1"]
        sl = l1.get("seed_level") or l1.get("seed_level_minus_delta_rda")
        return {
            "contrast": cid,
            "a": _arm(blk["definition"]["a"]),
            "b": _arm(blk["definition"]["b"]),
            "estimate": l1["estimate"],
            "ci_low": l1.get("ci_low"),
            "ci_high": l1.get("ci_high"),
            "seed_sd": sl["sd"],
            "positive_seeds": sl["positive"],
            "seed_min": sl["min"],
            "seed_max": sl["max"],
        }

    ecols = [
        ("contrast", "Contrast", None),
        ("a", "A", None),
        ("b", "B", None),
        ("estimate", "Delta", 4),
        ("ci_low", "Low", 4),
        ("ci_high", "High", 4),
        ("seed_sd", "Seed SD", 4),
        ("positive_seeds", "A>B seeds", 0),
    ]
    e2 = d["e2_topology"]
    tb["T07_e2_topology"] = _t(
        "E2-TOPO: real versus degree-preserving rewired graph (TX, test)",
        ecols,
        [eff("PF2"), eff("S-E2-DIRSAGE")],
        f"Achieved rewiring: test {e2['test_graphs']['pooled_edge_weighted_achieved_ratio']:.4f}, "
        f"development {e2['development_graphs']['pooled_edge_weighted_achieved_ratio']:.4f}; one "
        "realisation; not 100 %. " + NOTE_CI,
    )
    tb["T08_fusion_ablation"] = _t(
        "Directional and adaptive fusion ablation (TX, test)",
        ecols,
        [eff("PF3"), eff("PF4"), eff("S-UNIFORM")],
        NOTE_CI,
    )
    tb["T09_proxy_ablation"] = _t(
        "Reliability-proxy ablation (TX, test)",
        ecols,
        [eff("PF5"), eff("PF6"), eff("PF8")],
        "RI: indirect gating and neighbour-propagation confounds; SP changes proxy "
        "correspondence and may add noise. " + NOTE_CI,
    )
    rs = d["robustness"]["summary"]
    tb["T10_robustness"] = _t(
        "Structural robustness: AP per corruption level (seed means)",
        [
            ("model", "Model", None),
            ("type", "Type", None),
            ("clean", "Clean", 4),
            ("ap_0.1", "0.10", 4),
            ("ap_0.25", "0.25", 4),
            ("ap_0.5", "0.50", 4),
        ],
        [
            {
                "model": _n(m),
                "model_id": m,
                "type": pt,
                "clean": rs[f"{m}/{pt}"]["clean_ap"]["mean"],
                **{f"ap_{lv}": rs[f"{m}/{pt}"][f"ap_{lv}"]["mean"] for lv in ("0.1", "0.25", "0.5")},
            }
            for m in ROB
            for pt in ("P1", "P2")
        ],
        "Realisation mean (3 perturbation seeds) per level, then seed mean. 18/18 conditions ACHIEVED.",
    )
    tb["T11_rda"] = _t(
        "RDA and absolute perturbed AP (seed means)",
        [
            ("model", "Model", None),
            ("type", "Type", None),
            ("rda", "RDA", 4),
            ("rda_sd", "SD", 4),
            ("mean_perturbed", "Mean pert. AP", 4),
            ("worst6", "Worst cond. AP", 4),
            ("realised_rda", "Realised RDA*", 4),
        ],
        [
            {
                "model": _n(m),
                "model_id": m,
                "type": pt,
                "rda": rs[f"{m}/{pt}"]["rda"]["mean"],
                "rda_sd": rs[f"{m}/{pt}"]["rda"]["sd"],
                "mean_perturbed": rs[f"{m}/{pt}"]["mean_perturbed_ap"]["mean"],
                "worst6": rs[f"{m}/worst_condition_ap_6"]["mean"],
                "realised_rda": rs[f"{m}/{pt}"]["realised_ratio_rda"]["mean"],
            }
            for m in ROB
            for pt in ("P1", "P2")
        ],
        "RDA = 0.25 dAP(0.10) + 0.40 dAP(0.25) + 0.25 dAP(0.50). Worst condition: min over the 6 conditions "
        "(SAP). "
        "*Realised-ratio RDA: sensitivity only, never compared with nominal RDA. Lower RDA alone is not "
        "superiority.",
    )
    pf_rows = []
    for cid, blk in r["primary"].items():
        l1 = blk["L1"]
        rnd = blk["randomization"]
        sl = l1.get("seed_level") or l1.get("seed_level_minus_delta_rda")
        pf_rows.append(
            {
                "contrast": cid,
                "rq": blk["definition"]["rq"],
                "a": _arm(blk["definition"]["a"]),
                "b": _arm(blk["definition"]["b"]),
                "statistic": blk["definition"]["statistic"],
                "estimate": l1["estimate"],
                "ci_low": l1.get("ci_low"),
                "ci_high": l1.get("ci_high"),
                "positive_seeds": sl["positive"],
                "seed_sd": sl["sd"],
                "p_rand": rnd["p_value"],
                "p_holm": blk["holm_adjusted_p"],
            }
        )
    tb["T12_pf1_pf8"] = _t(
        "PF1-PF8 (Method D; exploratory)",
        [
            ("contrast", "PF", None),
            ("a", "A", None),
            ("b", "B", None),
            ("statistic", "Stat.", None),
            ("estimate", "Delta", 4),
            ("ci_low", "Low", 4),
            ("ci_high", "High", 4),
            ("positive_seeds", "A>B", 0),
            ("p_rand", "p (rand.)", 4),
            ("p_holm", "p (Holm)", 4),
        ],
        pf_rows,
        "Delta: seed mean of paired per-seed differences (PF7: -dRDA under P2). Interval: nominal 95 % "
        "bootstrap "
        "uncertainty interval (L = 1, B = 10,000, seed 42); calibration showed under-coverage. p (rand.): "
        "exhaustive "
        "step-level swap test, exact only for the sharp null of within-step exchangeability; Holm: "
        "descriptive "
        "bookkeeping. No significance, superiority, equivalence or non-inferiority claim.",
    )
    bl = []
    for cid, blk in r["primary"].items():
        row: dict[str, Any] = {"contrast": cid, "estimate": blk["L1"]["estimate"]}
        for lk in ("L1", "L2", "L3"):
            row[f"{lk}_low"], row[f"{lk}_high"] = blk[lk].get("ci_low"), blk[lk].get("ci_high")
            row[f"{lk}_width"] = blk[lk].get("width")
        bl.append(row)
    tb["T13_block_length"] = _t(
        "Bootstrap block-length sensitivity (nominal 95 % intervals)",
        [
            ("contrast", "PF", None),
            ("estimate", "Delta", 4),
            ("L1_low", "L=1 low", 4),
            ("L1_high", "L=1 high", 4),
            ("L2_low", "L=2 low", 4),
            ("L2_high", "L=2 high", 4),
            ("L3_low", "L=3 low", 4),
            ("L3_high", "L=3 high", 4),
        ],
        bl,
        "Moving blocks, non-circular, starts uniform in [0, n - L], truncated to 15 steps. L = 1 is primary; "
        "L = 2, 3 "
        "are pre-specified sensitivity analyses (not selected by result).",
    )
    tm = d["temporal"]
    tb["T14_temporal"] = _t(
        "Temporal performance (TX): pre/post step 43",
        [
            ("model", "Model", None),
            ("pre", "Mean AP 35-42", 4),
            ("post", "Mean AP 43-49", 4),
            ("degradation", "Degradation", 4),
            ("degradation_sd", "SD", 4),
            ("slope", "Theil-Sen", 4),
        ],
        [
            {
                "model": _n(m),
                "model_id": m,
                "pre": tm["arms"][f"{m}/TX/clean"]["pre_mean_ap"],
                "post": tm["arms"][f"{m}/TX/clean"]["post_mean_ap"],
                "degradation": tm["arms"][f"{m}/TX/clean"]["degradation_pre_minus_post"]["mean"],
                "degradation_sd": tm["arms"][f"{m}/TX/clean"]["degradation_pre_minus_post"]["sd"],
                "slope": tm["arms"][f"{m}/TX/clean"]["theil_sen_slope_seed_mean_curve"],
            }
            for m in MAIN
        ],
        "Mean of per-step AP. Post-43 steps have 2-56 illicit nodes; AP depends on prevalence; no causal "
        "claim.",
    )
    th = d["thresholds"]["clean"]
    trows = []
    for m in MAIN:
        for thr in ("default", "f1_opt", "low_fpr"):
            c = th[f"{m}/TX/clean"][thr]
            trows.append(
                {
                    "model": _n(m),
                    "model_id": m,
                    "threshold": thr,
                    "precision": _s(c["precision"]),
                    "recall": _s(c["recall"]),
                    "f1": _s(c["f1_illicit"]),
                    "fpr": _s(c["fpr"]),
                    "fp_per_1000": _s(c["fp_per_1000_licit"]),
                    "tp": _s(c["tp"]),
                    "fp": _s(c["fp"]),
                    "fn": _s(c["fn"]),
                    "tn": _s(c["tn"]),
                }
            )
    tb["T15_thresholds"] = _t(
        "Operational thresholds (TX, clean; seed means)",
        [
            ("model", "Model", None),
            ("threshold", "Threshold", None),
            ("precision", "Prec.", 3),
            ("recall", "Recall", 3),
            ("f1", "F1", 3),
            ("fpr", "FPR", 4),
            ("fp_per_1000", "FP/1000 licit", 1),
        ],
        trows,
        "Frozen per-seed clean-validation thresholds (0.5, F1-optimal, low-FPR target 0.01); none "
        "re-selected.",
    )
    cost = d["costs"]
    bench = cost.get("inference_benchmark_faz8_validation") or {}
    crow = []
    for m in (*MAIN, "ri_dirsage_g", "sp_dirsage", "dirsage_uniform"):
        b = bench.get(m) or {}
        t = cost["test_inference_median_by_model"].get(m) or {}
        crow.append(
            {
                "model": _n(m),
                "model_id": m,
                "model_only_ms": None
                if b.get("model_only_latency_s") is None
                else 1000 * b["model_only_latency_s"],
                "end_to_end_ms": None
                if b.get("end_to_end_latency_s") is None
                else 1000 * b["end_to_end_latency_s"],
                "test_predict_s": t.get("predict_wall_s"),
                "peak_rss_mb": None
                if t.get("process_os_peak_rss_bytes") is None
                else t["process_os_peak_rss_bytes"] / 2**20,
                "peak_cuda_mb": None
                if not t.get("gpu_peak_allocated_bytes")
                else t["gpu_peak_allocated_bytes"] / 2**20,
                "checkpoint_mb": None if b.get("checkpoint_bytes") is None else b["checkpoint_bytes"] / 2**20,
            }
        )
    tb["T16_costs"] = _t(
        "Computational cost (existing profiling artifacts; no new benchmark)",
        [
            ("model", "Model", None),
            ("model_only_ms", "Model-only ms", 2),
            ("end_to_end_ms", "End-to-end ms", 2),
            ("test_predict_s", "Test predict s", 3),
            ("peak_rss_mb", "Peak RSS MB", 0),
            ("peak_cuda_mb", "Peak CUDA MB", 0),
            ("checkpoint_mb", "Checkpoint MB", 2),
        ],
        crow,
        "Latency: FAZ 8 benchmark on F3 validation (19,736 nodes). Test: FAZ 9B job body medians; process "
        "start-up "
        "dominated campaign wall time. Training costs are historical.",
    )
    tb["T17_limitations"] = _t(
        "Scientific limitations and eligibility",
        [("item", "Item", None), ("status", "Status", None)],
        [
            {
                "item": "Analysis inputs",
                "status": f"{r['input_validation']['records']} records, all eligible",
            },
            {"item": "Undefined per-step metrics", "status": "none (every test step has both classes)"},
            {
                "item": "Invalid bootstrap draws",
                "status": ", ".join(f"L={k}: {v['invalid']}" for k, v in r["draws"].items()),
            },
            {"item": "Perturbation conditions", "status": "18/18 ACHIEVED; 60/60 nominal RDA records"},
            {"item": "E2-TOPO", "status": "one realisation; about 99 % rewired; BELOW_TARGET snapshots"},
            {
                "item": "Bootstrap coverage",
                "status": "not validated (synthetic 0.84-0.92, lower under dependence)",
            },
            {
                "item": "Randomization",
                "status": "sharp null only; within-step exchangeability not established",
            },
            {
                "item": "Entity overlap",
                "status": "not auditable (no identifiers); intervals conditional on it",
            },
            {
                "item": "Feature provenance",
                "status": "TX not proven leakage-free; LOCAL/FULL contain M2 aggregates",
            },
            {"item": "Post-43 support", "status": "2-56 illicit nodes per step; low power"},
            {
                "item": "Not executed",
                "status": "hierarchical seed bootstrap (pending decision); PSI/Wasserstein (needs raw "
                "features)",
            },
        ],
        "All inference exploratory; no confirmatory claim.",
    )
    return tb


def _fmt(v: Any, dec: int | None) -> str:
    if v is None:
        return "--"
    if dec is None:
        return str(v).replace("_", r"\_").replace("%", r"\%")
    if isinstance(v, (int, float)):
        return (
            f"{v:,.{dec}f}"
            if dec == 0
            else f"{v:.{dec}f}".replace("-", "$-$", 1)
            if v < 0
            else f"{v:.{dec}f}"
        )
    return str(v)


def to_latex(name: str, t: dict[str, Any]) -> str:
    cols = t["columns"]
    align = "".join("l" if c["decimals"] is None else "r" for c in cols)
    lines = [
        "% generated by elliptic_gnn.analysis.report; values rounded for presentation only",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{" + _fmt(t["title"], None) + "}",
        r"\label{tab:" + name.lower() + "}",
        r"\scriptsize",
        r"\begin{tabular}{" + align + "}",
        r"\toprule",
        " & ".join(_fmt(c["header"], None) for c in cols) + r" \\",
        r"\midrule",
    ]
    for row in t["data"]:
        lines.append(" & ".join(_fmt(row.get(c["key"]), c["decimals"]) for c in cols) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip\parbox{\linewidth}{\scriptsize " + _fmt(t["note"], None) + "}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def write_tables(out: Path, tables: dict[str, dict[str, Any]]) -> dict[str, str]:
    out.mkdir(parents=True, exist_ok=False)
    files = {}
    for name, t in tables.items():
        for ext, text in (
            ("json", json.dumps(t, indent=1, allow_nan=False, sort_keys=True) + "\n"),
            ("tex", to_latex(name, t)),
        ):
            p = out / f"{name}.{ext}"
            with p.open("x", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
            files[f"tables/{p.name}"] = hashlib.sha256(p.read_bytes()).hexdigest()
    return files


# ================================================================ figures
def _plt() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.edgecolor": "#9a9a9a",
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.hashsalt": "faz10",
            "svg.fonttype": "none",
            "font.family": "DejaVu Sans",
        }
    )
    return plt


def _grid(ax: Any, axis: str = "x") -> None:
    ax.grid(axis=axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _row(tb: dict[str, Any], table: str, key: str, value: str) -> dict[str, Any]:
    return next(x for x in tb[table]["data"] if x.get(key) == value)


def _dots(
    ax: Any,
    labels: list[str],
    est: list[float],
    lo: list[Any] | None = None,
    hi: list[Any] | None = None,
    seeds: list[list[float]] | None = None,
    zero: bool = False,
) -> None:
    y = list(range(len(labels)))[::-1]
    if seeds:
        for yi, ss in zip(y, seeds, strict=True):
            ax.scatter(ss, [yi] * len(ss), s=9, color="#9a9a9a", zorder=2, linewidths=0)
    if lo is not None and hi is not None:
        for yi, a, b in zip(y, lo, hi, strict=True):
            if a is not None and b is not None:
                ax.plot([a, b], [yi, yi], color=NEUTRAL, linewidth=1.4, zorder=3)
    ax.scatter(est, y, s=26, color=INK, zorder=4, marker="D")
    if zero:
        ax.axvline(0, color="#7a7a7a", linewidth=0.8, linestyle="--")
    ax.set_yticks(y, labels)
    _grid(ax)


def fig_primary(tb: dict[str, Any], r: dict[str, Any], ax: Any) -> dict[str, Any]:
    rows = sorted(tb["T04_tx_primary"]["data"], key=lambda x: -x["ap_mean"])
    lab, est = [x["model"] for x in rows], [x["ap_mean"] for x in rows]
    seeds = [list(x["ap_per_seed"].values()) for x in rows]
    _dots(ax, lab, est, seeds=seeds)
    ax.set_xlabel("Pooled test AP (TX); diamonds: seed mean; grey: five seeds")
    ax.set_xlim(0, max(max(s) for s in seeds) * 1.1)
    return {"labels": lab, "estimates": est}


def fig_feature_sets(tb: dict[str, Any], r: dict[str, Any], ax: Any) -> dict[str, Any]:
    rows = tb["T05_local_full"]["data"]
    import numpy as np

    x = np.arange(len(rows))
    out = {}
    for i, fs in enumerate(("tx", "local", "full")):
        vals = [row[fs] for row in rows]
        ax.bar(
            x + (i - 1) * 0.27,
            vals,
            width=0.25,
            color=SERIES[i],
            label=fs.upper(),
            hatch=("", "//", "..")[i],
            edgecolor="white",
            linewidth=0.5,
        )
        out[fs] = vals
    ax.set_xticks(x, [row["model"] for row in rows], rotation=30, ha="right")
    ax.set_ylabel("Pooled test AP (seed mean)")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, ncols=3, loc="upper left")
    _grid(ax, "y")
    return out


def fig_ranking(tb: dict[str, Any], r: dict[str, Any], ax: Any) -> dict[str, Any]:
    rk = r["descriptive"]["clean"]["rankings"]
    out = {}
    for m in MAIN:
        pos = [[x[0] for x in rk[fs]].index(m) + 1 for fs in ("TX", "LOCAL", "FULL")]
        out[m] = pos
        ax.plot([0, 1, 2], pos, color=NEUTRAL, linewidth=1, marker="o", markersize=3)
        ax.text(-0.05, pos[0], _n(m), ha="right", va="center", fontsize=7)
        ax.text(2.05, pos[2], _n(m), ha="left", va="center", fontsize=7)
    tau = r["descriptive"]["kendall_tau"]
    ax.set_xticks(
        [0, 1, 2],
        [
            "TX",
            f"LOCAL\n(tau vs TX {tau['TX-LOCAL']['tau']:.3f})",
            f"FULL\n(tau vs TX {tau['TX-FULL']['tau']:.3f})",
        ],
    )
    ax.set_xlim(-0.8, 2.8)
    ax.invert_yaxis()
    ax.set_yticks(range(1, 8))
    ax.set_ylabel("Rank (1 = highest mean AP)")
    return out


def fig_val_test(tb: dict[str, Any], r: dict[str, Any], ax: Any) -> dict[str, Any]:
    rows = tb["T06_validation_vs_test"]["data"]
    for row in rows:
        ax.plot(
            [0, 1], [row["validation"], row["test"]], color=NEUTRAL, linewidth=1, marker="o", markersize=3
        )
        ax.text(1.04, row["test"], row["model"], va="center", fontsize=7)
    ax.set_xticks([0, 1], ["F3 validation (29-34)", "Locked test (35-49)"])
    ax.set_xlim(-0.2, 1.5)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Pooled AP (TX, seed mean)")
    return {row["model_id"]: [row["validation"], row["test"]] for row in rows}


def _effect_fig(rows: list[dict[str, Any]], ax: Any, xlabel: str, r: dict[str, Any]) -> dict[str, Any]:
    lab = [f"{x['contrast']}: {x['a']} - {x['b']}" for x in rows]
    seeds = []
    for x in rows:
        blk = r["primary"].get(x["contrast"]) or r["secondary"][x["contrast"]]
        sl = blk["L1"].get("seed_level") or blk["L1"]["seed_level_minus_delta_rda"]
        seeds.append(list(sl["per_seed"].values()))
    _dots(
        ax,
        lab,
        [x["estimate"] for x in rows],
        [x["ci_low"] for x in rows],
        [x["ci_high"] for x in rows],
        seeds,
        True,
    )
    ax.set_xlabel(xlabel)
    return {
        "labels": lab,
        "estimates": [x["estimate"] for x in rows],
        "low": [x["ci_low"] for x in rows],
        "high": [x["ci_high"] for x in rows],
    }


def fig_e2(tb: dict[str, Any], r: dict[str, Any], ax: Any) -> dict[str, Any]:
    return _effect_fig(
        tb["T07_e2_topology"]["data"], ax, "Real minus rewired pooled AP (diamond: seed mean; grey: seeds)", r
    )


def fig_ablation(tb: dict[str, Any], r: dict[str, Any], ax: Any) -> dict[str, Any]:
    rows = tb["T08_fusion_ablation"]["data"] + tb["T09_proxy_ablation"]["data"]
    return _effect_fig(rows, ax, "Paired pooled-AP difference A - B", r)


def _curves(tb: dict[str, Any], r: dict[str, Any], ax: Any, pt: str) -> dict[str, Any]:
    out = {}
    for i, row in enumerate([x for x in tb["T10_robustness"]["data"] if x["type"] == pt]):
        y = [row["clean"], row["ap_0.1"], row["ap_0.25"], row["ap_0.5"]]
        ax.plot(
            [0, 0.10, 0.25, 0.50],
            y,
            color=NEUTRAL,
            linewidth=1,
            linestyle=LINES[i % 3],
            marker=("o", "s", "^", "v", "D", "P")[i],
            markersize=4,
        )
        ax.text(0.515, y[-1], row["model"], fontsize=7, va="center")
        out[row["model_id"]] = y
    ax.set_xlim(-0.02, 0.66)
    ax.set_ylim(0, None)
    ax.set_xlabel(f"Nominal {pt} corruption ratio rho")
    ax.set_ylabel("Pooled test AP (realisation mean, seed mean)")
    _grid(ax, "y")
    return out


def fig_p1(tb: dict[str, Any], r: dict[str, Any], ax: Any) -> dict[str, Any]:
    return _curves(tb, r, ax, "P1")


def fig_p2(tb: dict[str, Any], r: dict[str, Any], ax: Any) -> dict[str, Any]:
    return _curves(tb, r, ax, "P2")


def fig_rda(tb: dict[str, Any], r: dict[str, Any], ax: Any) -> dict[str, Any]:
    out = {}
    for i, pt in enumerate(("P1", "P2")):
        rows = [x for x in tb["T11_rda"]["data"] if x["type"] == pt]
        ax.scatter(
            [x["rda"] for x in rows],
            [x["mean_perturbed"] for x in rows],
            color=SERIES[i],
            marker=MARKERS[i],
            s=24,
            label=pt,
        )
        for x in rows:
            ax.annotate(
                x["model"],
                (x["rda"], x["mean_perturbed"]),
                fontsize=6,
                xytext=(3, 2),
                textcoords="offset points",
            )
        out[pt] = [[x["model_id"], x["rda"], x["mean_perturbed"]] for x in rows]
    ax.set_xlabel("RDA (lower = less degradation)")
    ax.set_ylabel("Mean perturbed AP (higher = better)")
    ax.legend(frameon=False)
    _grid(ax, "both")
    return out


def fig_temporal(tb: dict[str, Any], r: dict[str, Any], axes: Any) -> dict[str, Any]:
    tm = r["descriptive"]["temporal"]
    steps = tm["steps"]
    ax1, ax2 = axes
    out: dict[str, Any] = {}
    for i, m in enumerate(("rf", "dirsage_g", "ra_dirsage")):
        y = [tm["arms"][f"{m}/TX/clean"]["per_step_mean_ap"][str(t)] for t in steps]
        ax1.plot(steps, y, color=SERIES[i], linestyle=LINES[i], marker=MARKERS[i], markersize=3, label=_n(m))
        out[m] = y
    for m in MAIN:
        if m in out:
            continue
        y = [tm["arms"][f"{m}/TX/clean"]["per_step_mean_ap"][str(t)] for t in steps]
        ax1.plot(steps, y, color="#b5b5b5", linewidth=0.8)
        out[m] = y
    ax1.axvline(42.5, color="#7a7a7a", linestyle="--", linewidth=0.8)
    ax1.set_ylabel("Per-step AP (seed mean)")
    ax1.set_ylim(0, 1)
    ax1.legend(frameon=False, fontsize=7, title="grey: other models", title_fontsize=6)
    prev = [tm["prevalence"][str(t)] for t in steps]
    ax2.bar(steps, prev, color=NEUTRAL, width=0.7)
    ax2.axvline(42.5, color="#7a7a7a", linestyle="--", linewidth=0.8)
    ax2.set_ylabel("Illicit prevalence")
    ax2.set_xlabel("Test time step (dashed: pre-registered 43 boundary)")
    out["prevalence"] = prev
    return out


def fig_prepost(tb: dict[str, Any], r: dict[str, Any], ax: Any) -> dict[str, Any]:
    rows = tb["T14_temporal"]["data"]
    import numpy as np

    x = np.arange(len(rows))
    ax.bar(x - 0.2, [row["pre"] for row in rows], width=0.38, color=SERIES[0], label="steps 35-42")
    ax.bar(
        x + 0.2,
        [row["post"] for row in rows],
        width=0.38,
        color=SERIES[1],
        hatch="//",
        edgecolor="white",
        label="steps 43-49",
    )
    ax.set_xticks(x, [row["model"] for row in rows], rotation=30, ha="right")
    ax.set_ylabel("Mean per-step AP (TX, seed mean)")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    _grid(ax, "y")
    return {row["model_id"]: [row["pre"], row["post"]] for row in rows}


def fig_thresholds(tb: dict[str, Any], r: dict[str, Any], ax: Any) -> dict[str, Any]:
    out = {}
    for i, thr in enumerate(("default", "f1_opt", "low_fpr")):
        rows = [x for x in tb["T15_thresholds"]["data"] if x["threshold"] == thr]
        ax.scatter(
            [x["fpr"] for x in rows],
            [x["recall"] for x in rows],
            color=SERIES[i],
            marker=MARKERS[i],
            s=22,
            label={"default": "0.5", "f1_opt": "F1-optimal (val.)", "low_fpr": "low-FPR (val., target 0.01)"}[
                thr
            ],
        )
        out[thr] = [[x["model_id"], x["fpr"], x["recall"]] for x in rows]
    ax.axvline(0.01, color="#7a7a7a", linestyle="--", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("Test FPR (log scale; dashed: 0.01 target)")
    ax.set_ylabel("Illicit recall")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=7)
    _grid(ax, "both")
    return out


def fig_gates(tb: dict[str, Any], r: dict[str, Any], ax: Any) -> dict[str, Any]:
    g = r["descriptive"]["gates"]["summary"]
    import numpy as np

    keys = [
        k
        for k in (
            "dirsage_g/TX/clean",
            "dirsage_g/TX/P1-500",
            "dirsage_g/TX/P2-500",
            "ra_dirsage/TX/clean",
            "ra_dirsage/TX/P1-500",
            "ra_dirsage/TX/P2-500",
        )
        if k in g
    ]
    out = {}
    left = np.zeros(len(keys))
    for i, ch in enumerate(("self", "in", "out")):
        vals = np.array([g[k]["L1"][ch] for k in keys])
        ax.barh(
            range(len(keys)),
            vals,
            left=left,
            color=SERIES[i],
            hatch=("", "//", "..")[i],
            edgecolor="white",
            label=ch,
        )
        left += vals
        out[ch] = vals.tolist()
    ax.set_yticks(
        range(len(keys)),
        [
            k.replace("/TX/", " ")
            .replace("dirsage_g", "Dir-SAGE-G")
            .replace("ra_dirsage", "RA-DirSAGE")
            .replace("-500", " rho=0.5")
            for k in keys
        ],
    )
    ax.invert_yaxis()
    ax.set_xlabel("Mean layer-1 gate weight (all nodes; descriptive, not causal)")
    ax.legend(frameon=False, ncols=3, loc="lower right", fontsize=7)
    out["keys"] = keys
    return out


def fig_pf(tb: dict[str, Any], r: dict[str, Any], ax: Any) -> dict[str, Any]:
    rows = tb["T12_pf1_pf8"]["data"]
    return _effect_fig(rows, ax, "Delta (PF7: -dRDA under P2); positive favours A", r)


def fig_block(tb: dict[str, Any], r: dict[str, Any], ax: Any) -> dict[str, Any]:
    rows = tb["T13_block_length"]["data"]
    out = {}
    for j, row in enumerate(rows[::-1]):
        for i, lk in enumerate(("L1", "L2", "L3")):
            y = j + (1 - i) * 0.22
            ax.plot(
                [row[f"{lk}_low"], row[f"{lk}_high"]],
                [y, y],
                color=SERIES[i],
                linestyle=LINES[i],
                linewidth=1.4,
                label=f"L = {lk[1]}" if j == 0 else None,
            )
        ax.scatter([row["estimate"]], [j], color=INK, marker="D", s=16, zorder=4)
        out[row["contrast"]] = [
            row["L1_low"],
            row["L1_high"],
            row["L2_low"],
            row["L2_high"],
            row["L3_low"],
            row["L3_high"],
        ]
    ax.set_yticks(range(len(rows)), [row["contrast"] for row in rows[::-1]])
    ax.axvline(0, color="#7a7a7a", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Nominal 95 % bootstrap interval by block length (exploratory)")
    ax.legend(frameon=False, fontsize=7)
    _grid(ax)
    return out


def fig_costs(tb: dict[str, Any], r: dict[str, Any], ax: Any) -> dict[str, Any]:
    rows = [x for x in tb["T16_costs"]["data"] if x["end_to_end_ms"] is not None]
    rows = sorted(rows, key=lambda x: x["end_to_end_ms"])
    _dots(ax, [x["model"] for x in rows], [x["end_to_end_ms"] for x in rows])
    ax.set_xscale("log")
    ax.set_xlabel("End-to-end inference latency, ms (log; FAZ 8 benchmark, 19,736 nodes)")
    return {x["model_id"]: x["end_to_end_ms"] for x in rows}


FIGURES: tuple[tuple[str, str, Callable[..., dict[str, Any]], tuple[float, float], int], ...] = (
    ("F01_primary_tx", "Primary TX model comparison (locked test)", fig_primary, (5.2, 3.4), 1),
    ("F02_feature_sets", "Feature-set performance comparison", fig_feature_sets, (6.0, 3.2), 1),
    ("F03_ranking_sensitivity", "Feature-set ranking sensitivity", fig_ranking, (5.4, 3.4), 1),
    ("F04_validation_to_test", "Validation-to-test performance change", fig_val_test, (4.6, 3.4), 1),
    ("F05_e2_topology", "E2-TOPO topology comparison", fig_e2, (5.4, 1.9), 1),
    ("F06_ablation_effects", "Ablation paired effects", fig_ablation, (6.0, 3.0), 1),
    ("F07_p1_curves", "P1 edge-deletion robustness curves", fig_p1, (5.0, 3.4), 1),
    ("F08_p2_curves", "P2 rewiring robustness curves", fig_p2, (5.0, 3.4), 1),
    ("F09_rda_vs_perturbed_ap", "RDA versus absolute perturbed AP", fig_rda, (5.0, 3.6), 1),
    ("F10_temporal_ap_prevalence", "Temporal AP and class prevalence", fig_temporal, (6.0, 4.2), 2),
    ("F11_pre_post_43", "Before/after step 43", fig_prepost, (5.6, 3.2), 1),
    ("F12_threshold_tradeoffs", "Operational threshold trade-offs", fig_thresholds, (5.0, 3.6), 1),
    ("F13_gate_summaries", "Gate diagnostic summaries", fig_gates, (5.6, 2.8), 1),
    ("F14_pf_intervals", "PF1-PF8 nominal uncertainty intervals", fig_pf, (6.2, 3.4), 1),
    ("F15_block_length", "Bootstrap block-length sensitivity", fig_block, (5.4, 3.8), 1),
    ("F16_costs", "Computational cost comparison", fig_costs, (5.2, 3.2), 1),
)


def _draw(
    spec: tuple[str, str, Callable[..., dict[str, Any]], tuple[float, float], int],
    tb: dict[str, Any],
    r: dict[str, Any],
) -> tuple[Any, dict[str, Any]]:
    plt = _plt()
    _name, title, fn, size, panels = spec
    if panels == 2:
        fig, axes = plt.subplots(2, 1, figsize=size, sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
        data = fn(tb, r, axes)
    else:
        fig, ax = plt.subplots(figsize=size)
        data = fn(tb, r, ax)
    fig.suptitle(
        f"{title}\nLOCKED TEST (steps 35-49); descriptive / exploratory; no significance claims",
        fontsize=8,
        color=INK,
    )
    fig.tight_layout()
    return fig, json.loads(json.dumps(data, allow_nan=False))


def write_figures(out: Path, r: dict[str, Any]) -> dict[str, str]:
    plt = _plt()
    tb = build_tables(r)
    out.mkdir(parents=True, exist_ok=False)
    files = {}
    for spec in FIGURES:
        fig, data = _draw(spec, tb, r)
        for ext, kw in (
            ("svg", {"metadata": {"Date": None}}),
            ("png", {"dpi": 300, "metadata": {"Software": None}}),
        ):
            p = out / f"{spec[0]}.{ext}"
            fig.savefig(p, format=ext, **kw)
            files[f"figures/{p.name}"] = hashlib.sha256(p.read_bytes()).hexdigest()
        p = out / f"{spec[0]}.json"
        with p.open("x", encoding="utf-8", newline="\n") as fh:
            fh.write(
                json.dumps({"figure": spec[0], "title": spec[1], "plotted": data}, indent=1, sort_keys=True)
                + "\n"
            )
        files[f"figures/{p.name}"] = hashlib.sha256(p.read_bytes()).hexdigest()
        plt.close(fig)
    return files


def check_figure_sources(fig_dir: Path, r: dict[str, Any], tb: dict[str, Any]) -> dict[str, Any]:
    plt = _plt()
    bad = []
    for spec in FIGURES:
        side = fig_dir / f"{spec[0]}.json"
        fig, data = _draw(spec, tb, r)
        plt.close(fig)
        if not side.is_file() or json.loads(side.read_text(encoding="utf-8"))["plotted"] != data:
            bad.append(spec[0])
    return {"passed": not bad, "differing": bad, "figures": len(FIGURES)}
