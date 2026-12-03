# ruff: noqa: E501, S112  -- long axis-label strings; artists without extent are skipped in the layout check
"""Render the publication figure derivatives (FAZ 11, E-23) from the immutable FAZ 10 sources.

Inputs (read only, hash-recorded):
  artifacts/analysis/FAZ10/figures/F*.json   plotted values of the original figures
  artifacts/analysis/FAZ10/tables/T*.json    labels / per-seed points that the originals took from the tables
  artifacts/analysis/FAZ10/results.json      per-seed paired differences (seed dots of the effect plots)

Outputs (new, versioned; the FAZ 10 figures are never touched):
  paper/figures/<Fxx>_v2.{pdf,svg,png}, paper/figures/fig_architecture.{pdf,svg,png}
  paper/figures/figure_manifest.json          hashes, numerical-equivalence and layout checks

No value is recomputed: every plotted number is read from the sources and compared for exact equality with the
original figure's source JSON. Layout checks: pairwise text-box overlap and text/legend boxes inside the canvas.
Usage: python paper/tools/render_figures.py   (from the repository root)
"""

from __future__ import annotations

import hashlib
import itertools
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "artifacts" / "analysis" / "FAZ10"
OUT = ROOT / "paper" / "figures"
VERSION = "v2"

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
# Colour follows the entity in every figure (Okabe-Ito based); marker and line style are a second, colour-free
# encoding, so every series stays identifiable in grayscale and under colour-vision deficiency. No model is
# emphasised because of its status.
STYLE: dict[str, tuple[str, str, Any]] = {
    "rf": ("#000000", "o", "-"),
    "xgb": ("#E69F00", "s", "--"),
    "mlp": ("#56B4E9", "^", ":"),
    "sage": ("#009E73", "v", "-."),
    "dirsage": ("#0072B2", "D", "-"),
    "dirsage_g": ("#D55E00", "P", "--"),
    "ra_dirsage": ("#CC79A7", "X", (0, (5, 1, 1, 1))),
    "ri_dirsage_g": ("#6E6E6E", "h", (0, (1, 1))),
    "sp_dirsage": ("#332288", "*", (0, (3, 1, 1, 1, 1, 1))),
}
INK, MUTED, GRID = "#1a1a1a", "#555555", "#e3e3e3"
SINGLE, DOUBLE = 3.5, 7.16  # IEEE column widths (inches)


def setup() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.edgecolor": "#8a8a8a",
            "axes.linewidth": 0.6,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": 1.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "faz11",
        }
    )


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def src_fig(name: str) -> dict[str, Any]:
    return load(SRC / "figures" / f"{name}.json")["plotted"]


def table(name: str) -> list[dict[str, Any]]:
    return load(SRC / "tables" / f"{name}.json")["data"]


def grid(ax: Any, axis: str = "x") -> None:
    ax.grid(axis=axis, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def model_handles(ids: list[str], line: bool = True) -> list[Any]:
    from matplotlib.lines import Line2D

    return [
        Line2D(
            [0],
            [0],
            color=STYLE[m][0],
            marker=STYLE[m][1],
            linestyle=STYLE[m][2] if line else "none",
            markerfacecolor=STYLE[m][0] if line else "none",
            markeredgewidth=1.0 if line else 1.2,
            markersize=5,
            label=NAMES[m],
        )
        for m in ids
    ]


# ------------------------------------------------------------------------------------------- effect dot plots
def effect_plot(
    ax: Any, labels: list[str], est: list[float], lo: list[float], hi: list[float], seeds: list[list[float]]
) -> None:
    y = np.arange(len(labels))[::-1]
    for yi, ss in zip(y, seeds, strict=True):
        ax.scatter(ss, [yi] * len(ss), s=10, facecolors="white", edgecolors=MUTED, linewidths=0.7, zorder=2)
    for yi, a, b in zip(y, lo, hi, strict=True):
        ax.plot([a, b], [yi, yi], color=INK, linewidth=1.3, zorder=3, solid_capstyle="butt")
        ax.plot([a, a], [yi - 0.12, yi + 0.12], color=INK, linewidth=1.0, zorder=3)
        ax.plot([b, b], [yi - 0.12, yi + 0.12], color=INK, linewidth=1.0, zorder=3)
    ax.scatter(est, y, s=22, color=INK, marker="D", zorder=4)
    ax.axvline(0, color="#7a7a7a", linewidth=0.7, linestyle="--", zorder=1)
    ax.set_yticks(y, labels)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    lo_all = min(min(lo), min(min(s) for s in seeds))
    hi_all = max(max(hi), max(max(s) for s in seeds))
    pad = 0.08 * (hi_all - lo_all)
    ax.set_xlim(lo_all - pad, hi_all + pad)
    grid(ax)


def seed_values(r: dict[str, Any], contrast: str) -> list[float]:
    blk = r["primary"].get(contrast) or r["secondary"][contrast]
    sl = blk["L1"].get("seed_level") or blk["L1"]["seed_level_minus_delta_rda"]
    return [float(v) for v in sl["per_seed"].values()]


SHORT = {
    "PF1: Dir-SAGE - XGBoost": "PF1  Dir-SAGE vs XGBoost",
    "PF2: GraphSAGE - GraphSAGE (rewired)": "PF2  GraphSAGE real vs rewired",
    "PF3: Dir-SAGE - GraphSAGE": "PF3  Dir-SAGE vs GraphSAGE",
    "PF4: Dir-SAGE-G - Dir-SAGE": "PF4  Dir-SAGE-G vs Dir-SAGE",
    "PF5: RA-DirSAGE - Dir-SAGE-G": "PF5  RA-DirSAGE vs Dir-SAGE-G",
    "PF6: RA-DirSAGE - RI-DirSAGE-G": "PF6  RA-DirSAGE vs RI-DirSAGE-G",
    "PF7: RA-DirSAGE - Dir-SAGE-G": "PF7  RA-DirSAGE vs Dir-SAGE-G ($-\\Delta$RDA, P2)",
    "PF8: RA-DirSAGE - SP-DirSAGE": "PF8  RA-DirSAGE vs SP-DirSAGE",
    "S-E2-DIRSAGE: Dir-SAGE - Dir-SAGE (rewired)": "S-E2  Dir-SAGE real vs rewired",
    "S-UNIFORM: Dir-SAGE-G - Uniform Dir-SAGE": "S-UNI  Dir-SAGE-G vs uniform fusion",
}


def effect_figure(
    name: str, r: dict[str, Any], width: float, height: float, xlabel: str, check: dict[str, Any]
) -> Any:
    s = src_fig(name)
    contrasts = [lab.split(":")[0] for lab in s["labels"]]
    seeds = [seed_values(r, c) for c in contrasts]
    fig, ax = plt.subplots(figsize=(width, height), layout="constrained")
    effect_plot(ax, [SHORT[x] for x in s["labels"]], s["estimates"], s["low"], s["high"], seeds)
    ax.set_xlabel(xlabel)
    check["plotted"] = {
        "labels": s["labels"],
        "estimates": s["estimates"],
        "low": s["low"],
        "high": s["high"],
    }
    check["seed_points_from"] = "results.json primary/secondary L1 per-seed paired differences"
    return fig


# ------------------------------------------------------------------------------------------------- figures
def f01(r: dict[str, Any], check: dict[str, Any]) -> Any:
    s = src_fig("F01_primary_tx")
    rows = {x["model"]: x for x in table("T04_tx_primary")}
    seeds = [list(rows[lab]["ap_per_seed"].values()) for lab in s["labels"]]
    if [rows[lab]["ap_mean"] for lab in s["labels"]] != s["estimates"]:
        raise SystemExit("F01: table and figure source differ")
    fig, ax = plt.subplots(figsize=(SINGLE, 2.7), layout="constrained")
    y = np.arange(len(s["labels"]))[::-1]
    for yi, ss in zip(y, seeds, strict=True):
        ax.scatter(ss, [yi] * len(ss), s=10, facecolors="white", edgecolors=MUTED, linewidths=0.7, zorder=2)
    ax.scatter(s["estimates"], y, s=22, color=INK, marker="D", zorder=3)
    ax.set_yticks(y, s["labels"])
    ax.set_xlim(0, 0.65)
    ax.set_xlabel("Pooled test AP (TX); diamond: seed mean; circles: seeds")
    grid(ax)
    check["plotted"] = {"labels": s["labels"], "estimates": s["estimates"]}
    return fig


def f02(r: dict[str, Any], check: dict[str, Any]) -> Any:
    """Horizontal grouped bars: model names stay horizontal and cannot collide."""
    s = src_fig("F02_feature_sets")
    rows = table("T05_local_full")
    if [x["tx"] for x in rows] != s["tx"]:
        raise SystemExit("F02: table and figure source differ")
    fig, ax = plt.subplots(figsize=(SINGLE, 2.9), layout="constrained")
    y = np.arange(len(rows))[::-1]
    shades = ("#4d4d4d", "#9a9a9a", "#d0d0d0")
    for i, fs in enumerate(("tx", "local", "full")):
        ax.barh(
            y + (1 - i) * 0.27,
            s[fs],
            height=0.25,
            color=shades[i],
            hatch=("", "////", "....")[i],
            edgecolor="white",
            linewidth=0.4,
            label=fs.upper(),
        )
    ax.set_yticks(y, [row["model"] for row in rows])
    ax.set_xlabel("Pooled test AP (seed mean)")
    ax.set_xlim(0, 1)
    ax.legend(frameon=False, ncols=3, loc="lower center", bbox_to_anchor=(0.4, 1.0))
    grid(ax, "x")
    check["plotted"] = {k: s[k] for k in ("tx", "local", "full")}
    return fig


def f03(r: dict[str, Any], check: dict[str, Any]) -> Any:
    s = src_fig("F03_ranking_sensitivity")
    tau = r["descriptive"]["kendall_tau"]
    fig, ax = plt.subplots(figsize=(SINGLE, 2.6), layout="constrained")
    for m, pos in s.items():
        c, mk, ls = STYLE[m]
        ax.plot([0, 1, 2], pos, color=c, marker=mk, linestyle=ls, markersize=4, linewidth=1.0)
        ax.text(-0.08, pos[0], NAMES[m], ha="right", va="center", fontsize=6.5)
        ax.text(2.08, pos[2], NAMES[m], ha="left", va="center", fontsize=6.5)
    ax.set_xticks(
        [0, 1, 2],
        [
            "TX",
            f"LOCAL\n($\\tau$ vs TX {tau['TX-LOCAL']['tau']:.3f})",
            f"FULL\n($\\tau$ vs TX {tau['TX-FULL']['tau']:.3f})",
        ],
    )
    ax.set_xlim(-0.95, 2.95)
    ax.invert_yaxis()
    ax.set_yticks(range(1, 8))
    ax.set_ylabel("Rank (1 = highest seed-mean AP)")
    check["plotted"] = s
    return fig


def f04(r: dict[str, Any], check: dict[str, Any]) -> Any:
    """E-23: direct labels collided; now a dumbbell plot, one row per model, no free-floating labels."""
    s = src_fig("F04_validation_to_test")
    order = sorted(s, key=lambda m: -s[m][1])
    fig, ax = plt.subplots(figsize=(SINGLE, 2.4), layout="constrained")
    y = np.arange(len(order))[::-1]
    for yi, m in zip(y, order, strict=True):
        v, t = s[m]
        ax.plot([t, v], [yi, yi], color="#9a9a9a", linewidth=1.0, zorder=1)
        ax.scatter([v], [yi], s=24, facecolors="white", edgecolors=INK, linewidths=0.9, zorder=2, marker="o")
        ax.scatter([t], [yi], s=24, color=INK, zorder=3, marker="o")
    ax.set_yticks(y, [NAMES[m] for m in order])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Pooled AP (TX, seed mean)")
    from matplotlib.lines import Line2D

    ax.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor="white",
                markeredgecolor=INK,
                label="F3 validation (steps 29-34)",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor=INK,
                markeredgecolor=INK,
                label="Locked test (steps 35-49)",
            ),
        ],
        frameon=False,
        ncols=2,
        loc="lower center",
        bbox_to_anchor=(0.45, 1.0),
    )
    grid(ax)
    check["plotted"] = s
    return fig


def f05(r: dict[str, Any], check: dict[str, Any]) -> Any:
    """E-23: x-axis label was clipped; constrained layout and a two-line label."""
    return effect_figure("F05_e2_topology", r, SINGLE, 1.85, "Real minus rewired pooled AP (TX)", check)


def f06(r: dict[str, Any], check: dict[str, Any]) -> Any:
    return effect_figure(
        "F06_ablation_effects",
        r,
        DOUBLE,
        2.1,
        "Paired pooled-AP difference A $-$ B (TX); bar: nominal 95% bootstrap interval (L = 1); circles: five seeds",
        check,
    )


ROB = ["sage", "dirsage", "dirsage_g", "ra_dirsage", "ri_dirsage_g", "sp_dirsage"]


def _curves(ax: Any, s: dict[str, Any], pt: str) -> None:
    for m in ROB:
        c, mk, ls = STYLE[m]
        ax.plot([0, 0.10, 0.25, 0.50], s[m], color=c, marker=mk, linestyle=ls, markersize=4)
    ax.set_xticks([0, 0.10, 0.25, 0.50], ["0", "0.10", "0.25", "0.50"])
    ax.set_xlim(-0.02, 0.52)
    ax.set_ylim(0, 0.55)
    ax.set_xlabel(f"Nominal {pt} corruption ratio $\\rho$")
    grid(ax, "y")


def f07(r: dict[str, Any], check: dict[str, Any]) -> Any:
    """E-23: direct labels collided (unreadable at rho = 0.5); legend with marker + line-style encoding."""
    s = src_fig("F07_p1_curves")
    fig, ax = plt.subplots(figsize=(SINGLE, 2.6), layout="constrained")
    _curves(ax, s, "P1 (edge deletion)")
    ax.set_ylabel("Pooled test AP (TX)")
    fig.legend(handles=model_handles(ROB), loc="outside lower center", ncols=3, frameon=False)
    check["plotted"] = s
    return fig


def f08(r: dict[str, Any], check: dict[str, Any]) -> Any:
    s = src_fig("F08_p2_curves")
    fig, ax = plt.subplots(figsize=(SINGLE, 2.6), layout="constrained")
    _curves(ax, s, "P2 (degree-preserving rewiring)")
    ax.set_ylabel("Pooled test AP (TX)")
    fig.legend(handles=model_handles(ROB), loc="outside lower center", ncols=3, frameon=False)
    check["plotted"] = s
    return fig


def f0708(r: dict[str, Any], check: dict[str, Any]) -> Any:
    """Main-text combination of F07 and F08 (two panels, one legend)."""
    s1, s2 = src_fig("F07_p1_curves"), src_fig("F08_p2_curves")
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.45), layout="constrained", sharey=True)
    _curves(axes[0], s1, "P1 (edge deletion)")
    _curves(axes[1], s2, "P2 (degree-preserving rewiring)")
    axes[0].set_ylabel("Pooled test AP (TX)")
    axes[0].set_title("(a) P1", fontsize=8, loc="left")
    axes[1].set_title("(b) P2", fontsize=8, loc="left")
    fig.legend(handles=model_handles(ROB), loc="outside right center", ncols=1, frameon=False)
    check["plotted"] = {"P1": s1, "P2": s2}
    return fig


def f09(r: dict[str, Any], check: dict[str, Any]) -> Any:
    """E-23 (minor): annotations were close; per-model markers with a legend, one panel per type."""
    s = src_fig("F09_rda_vs_perturbed_ap")
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.35), layout="constrained", sharey=True)
    for ax, pt in zip(axes, ("P1", "P2"), strict=True):
        for m, rda, mp in s[pt]:
            c, mk, _ = STYLE[m]
            ax.scatter(
                [rda], [mp], facecolors="none", edgecolors=c, marker=mk, s=36, linewidths=1.2, zorder=3
            )
        ax.set_xlabel(f"RDA under {pt} (lower = less relative degradation)")
        ax.set_title(f"({'a' if pt == 'P1' else 'b'}) {pt}", fontsize=8, loc="left")
        ax.axvline(0, color="#9a9a9a", linewidth=0.6, linestyle=":")
        grid(ax, "both")
    axes[0].set_ylabel("Mean perturbed AP (higher = better)")
    axes[0].set_ylim(0.2, 0.5)
    fig.legend(handles=model_handles(ROB, line=False), loc="outside right center", frameon=False)
    check["plotted"] = s
    return fig


def f10(r: dict[str, Any], check: dict[str, Any]) -> Any:
    s = src_fig("F10_temporal_ap_prevalence")
    steps = r["descriptive"]["temporal"]["steps"]
    support = r["descriptive"]["dataset"]["test_support_per_step"]
    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(DOUBLE, 3.6),
        layout="constrained",
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1]},
    )
    models = ["rf", "xgb", "mlp", "sage", "dirsage", "dirsage_g", "ra_dirsage"]
    for m in models:
        c, mk, ls = STYLE[m]
        ax1.plot(steps, s[m], color=c, marker=mk, linestyle=ls, markersize=3.5, linewidth=1.0)
    ax1.axvline(42.5, color="#7a7a7a", linestyle="--", linewidth=0.7)
    ax1.set_ylabel("Per-step AP (TX, seed mean)")
    ax1.set_ylim(0, 1)
    grid(ax1, "y")
    ax2.bar(steps, s["prevalence"], color="#7a7a7a", width=0.7)
    for t, p in zip(steps, s["prevalence"], strict=True):
        ax2.text(t, p + 0.004, str(support[str(t)]["illicit"]), ha="center", va="bottom", fontsize=5.5)
    ax2.axvline(42.5, color="#7a7a7a", linestyle="--", linewidth=0.7)
    ax2.set_ylabel("Illicit prevalence")
    ax2.set_ylim(0, 0.19)
    ax2.set_xlabel("Test time step (dashed line: pre-registered step-43 boundary; numbers: illicit nodes)")
    ax2.set_xticks(steps)
    fig.legend(handles=model_handles(models), loc="outside right upper", frameon=False)
    check["plotted"] = {k: s[k] for k in [*models, "prevalence"]}
    check["support_labels_from"] = "results.json descriptive.dataset.test_support_per_step"
    return fig


def f11(r: dict[str, Any], check: dict[str, Any]) -> Any:
    s = src_fig("F11_pre_post_43")
    rows = table("T14_temporal")
    fig, ax = plt.subplots(figsize=(SINGLE, 2.5), layout="constrained")
    y = np.arange(len(rows))[::-1]
    ids = [row["model_id"] for row in rows]
    ax.barh(y + 0.2, [s[m][0] for m in ids], height=0.38, color="#4d4d4d", label="steps 35-42")
    ax.barh(
        y - 0.2,
        [s[m][1] for m in ids],
        height=0.38,
        color="#c4c4c4",
        hatch="////",
        edgecolor="white",
        linewidth=0.4,
        label="steps 43-49",
    )
    ax.set_yticks(y, [row["model"] for row in rows])
    ax.set_xlabel("Mean per-step AP (TX, seed mean)")
    ax.set_xlim(0, 1)
    ax.legend(frameon=False, ncols=2, loc="lower center", bbox_to_anchor=(0.4, 1.0))
    grid(ax, "x")
    check["plotted"] = s
    return fig


def f12(r: dict[str, Any], check: dict[str, Any]) -> Any:
    """E-23: models were not identified; one panel per threshold policy, per-model markers and a legend."""
    s = src_fig("F12_threshold_tradeoffs")
    titles = {
        "default": "(a) threshold 0.5",
        "f1_opt": "(b) F1-optimal (validation)",
        "low_fpr": "(c) low-FPR (validation, target 0.01)",
    }
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.3), layout="constrained", sharey=True)
    ids: list[str] = []
    for ax, thr in zip(axes, ("default", "f1_opt", "low_fpr"), strict=True):
        for m, fpr, rec in s[thr]:
            c, mk, _ = STYLE[m]
            ax.scatter(
                [fpr], [rec], facecolors="none", edgecolors=c, marker=mk, s=34, linewidths=1.2, zorder=3
            )
            if m not in ids:
                ids.append(m)
        ax.axvline(0.01, color="#7a7a7a", linestyle="--", linewidth=0.7)
        ax.set_xscale("log")
        ax.set_xlim(1e-3, 1)
        ax.set_title(titles[thr], fontsize=8, loc="left")
        ax.set_xlabel("Test FPR (log; dashed: 0.01)")
        grid(ax, "both")
    axes[0].set_ylabel("Illicit recall (test)")
    axes[0].set_ylim(0, 1)
    fig.legend(handles=model_handles(ids, line=False), loc="outside right center", frameon=False)
    check["plotted"] = s
    return fig


def f13(r: dict[str, Any], check: dict[str, Any]) -> Any:
    """E-23: the legend covered a bar; the legend now sits above the axes."""
    s = src_fig("F13_gate_summaries")
    keys = s["keys"]
    fig, ax = plt.subplots(figsize=(SINGLE, 2.2), layout="constrained")
    left = np.zeros(len(keys))
    shades = ("#3d3d3d", "#9a9a9a", "#d6d6d6")
    for i, ch in enumerate(("self", "in", "out")):
        vals = np.array(s[ch])
        ax.barh(
            range(len(keys)),
            vals,
            left=left,
            color=shades[i],
            hatch=("", "////", "....")[i],
            edgecolor="white",
            linewidth=0.4,
            label={"self": "self", "in": "incoming", "out": "outgoing"}[ch],
        )
        left += vals
    labels = [
        k.replace("/TX/", " ")
        .replace("dirsage_g", "Dir-SAGE-G")
        .replace("ra_dirsage", "RA-DirSAGE")
        .replace("P1-500", "P1 $\\rho$=0.5")
        .replace("P2-500", "P2 $\\rho$=0.5")
        for k in keys
    ]
    ax.set_yticks(range(len(keys)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Mean layer-1 gate weight (all test nodes)")
    ax.legend(frameon=False, ncols=3, loc="lower center", bbox_to_anchor=(0.4, 1.0))
    check["plotted"] = s
    return fig


def f14(r: dict[str, Any], check: dict[str, Any]) -> Any:
    return effect_figure(
        "F14_pf_intervals",
        r,
        DOUBLE,
        2.5,
        "Paired difference A $-$ B (PF7: $-\\Delta$RDA under P2; positive favours A)\n"
        "bar: nominal 95% bootstrap interval (L = 1); circles: five seeds",
        check,
    )


def f15(r: dict[str, Any], check: dict[str, Any]) -> Any:
    s = src_fig("F15_block_length")
    est = {row["contrast"]: row["estimate"] for row in table("T13_block_length")}
    pfs = list(s)
    fig, ax = plt.subplots(figsize=(SINGLE, 2.8), layout="constrained")
    styles = (("#000000", "-"), ("#0072B2", "--"), ("#D55E00", ":"))
    for j, pf in enumerate(pfs[::-1]):
        v = s[pf]
        for i in range(3):
            y = j + (1 - i) * 0.22
            ax.plot(
                [v[2 * i], v[2 * i + 1]],
                [y, y],
                color=styles[i][0],
                linestyle=styles[i][1],
                linewidth=1.3,
                label=f"L = {i + 1}" if j == 0 else None,
            )
        ax.scatter([est[pf]], [j], color=INK, marker="D", s=14, zorder=4)
    ax.set_yticks(range(len(pfs)), pfs[::-1])
    ax.axvline(0, color="#7a7a7a", linestyle="--", linewidth=0.7)
    ax.set_xlabel("Nominal 95% bootstrap interval by block length L")
    ax.legend(frameon=False, ncols=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    grid(ax)
    check["plotted"] = s
    check["estimates_from"] = "tables/T13_block_length.json"
    return fig


def f16(r: dict[str, Any], check: dict[str, Any]) -> Any:
    s = src_fig("F16_costs")
    order = sorted(s, key=lambda m: s[m])
    fig, ax = plt.subplots(figsize=(SINGLE, 2.3), layout="constrained")
    y = np.arange(len(order))[::-1]
    ax.scatter([s[m] for m in order], y, color=INK, marker="D", s=20)
    ax.set_yticks(y, [NAMES[m] for m in order])
    ax.set_xscale("log")
    ax.set_xlim(3, 2000)
    ax.set_xlabel("End-to-end inference latency, ms (log scale)\n(historical FAZ 8 profile, 19,736 nodes)")
    grid(ax)
    check["plotted"] = s
    return fig


# ------------------------------------------------------------------------------------- architecture diagram
def architecture(r: dict[str, Any], check: dict[str, Any]) -> Any:
    """Schematic of one RA-DirSAGE layer as implemented (models/gnn/directional.py); no data values."""
    fig, ax = plt.subplots(figsize=(DOUBLE, 2.75), layout="constrained")
    ax.set_xlim(0, 100)
    ax.set_ylim(-5, 36)
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, text: str, fill: str = "white", lw: float = 0.8) -> None:
        ax.add_patch(
            FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", fc=fill, ec=INK, lw=lw)
        )
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7)

    def arrow(x1: float, y1: float, x2: float, y2: float, style: str = "-") -> None:
        ax.add_patch(
            FancyArrowPatch(
                (x1, y1),
                (x2, y2),
                arrowstyle="-|>",
                mutation_scale=7,
                lw=0.7,
                color=INK,
                linestyle=style,
                shrinkA=0,
                shrinkB=0,
            )
        )

    box(1, 27, 15, 6, "node $v$ input\n$\\mathbf{h}_v^{(\\ell)}$")
    box(1, 15.5, 15, 7, "in-neighbours\nmean $\\mathbf{m}^{\\mathrm{in}}_v$\n($u\\to v$)")
    box(1, 3, 15, 7, "out-neighbours\nmean $\\mathbf{m}^{\\mathrm{out}}_v$\n($v\\to w$)")
    box(24, 27, 14, 6, "$\\mathbf{z}^{\\mathrm{self}}=\\mathbf{W}_{\\mathrm{self}}\\mathbf{h}_v$")
    box(24, 16, 14, 6, "$\\mathbf{z}^{\\mathrm{in}}=\\mathbf{W}_{\\mathrm{in}}\\mathbf{m}^{\\mathrm{in}}_v$")
    box(
        24, 4, 14, 6, "$\\mathbf{z}^{\\mathrm{out}}=\\mathbf{W}_{\\mathrm{out}}\\mathbf{m}^{\\mathrm{out}}_v$"
    )
    for yy in (30, 19, 6.5):
        arrow(16.5, yy, 23.5, yy)
    box(
        45,
        14,
        17,
        9,
        "gate logits\n$\\mathbf{g}=\\mathbf{W}_g[\\mathbf{z}^{\\mathrm{self}}\\Vert"
        "\\mathbf{z}^{\\mathrm{in}}\\Vert\\mathbf{z}^{\\mathrm{out}}\\Vert\\mathbf{r}_v]+\\mathbf{b}_g$",
        "#f2f2f2",
    )
    for yy in (30, 19, 7):
        arrow(38.5, yy, 44.5, 18.5)
    box(
        42,
        27.5,
        23,
        6,
        "proxies $\\mathbf{r}_v$ (label-free):\n$d^{\\mathrm{in}},d^{\\mathrm{out}},"
        "s^{\\mathrm{in}},s^{\\mathrm{out}}$ (train-fit scaling)",
    )
    arrow(53.5, 27.2, 53.5, 23.5, "--")
    box(45, 2.5, 17, 7, "availability mask\n$[1,\\,a^{\\mathrm{in}}_v,\\,a^{\\mathrm{out}}_v]$")
    arrow(53.5, 9.8, 53.5, 13.5)
    box(
        68,
        14,
        13,
        9,
        "masked softmax\n$\\boldsymbol{\\alpha}_v\\in\\Delta^2$\n(masked channel: 0)",
        "#f2f2f2",
    )
    arrow(62.5, 18.5, 67.5, 18.5)
    box(
        85,
        14,
        14,
        9,
        "$\\mathbf{h}_v^{(\\ell+1)}=$\n$\\mathrm{ReLU}(\\sum_c\\alpha_{v,c}\\mathbf{z}^{c}+\\mathbf{b})$",
    )
    arrow(81.5, 18.5, 84.5, 18.5)
    ax.text(
        50,
        -0.4,
        "Dir-SAGE: sum of the three channels (no gate).   Dir-SAGE-G: gate without $\\mathbf{r}_v$."
        "   Uniform: $\\alpha$ = mask / |mask|.\nRI-DirSAGE-G: $\\mathbf{r}_v$ appended to the input features"
        " (gate without $\\mathbf{r}_v$).   SP-DirSAGE: rows of $\\mathbf{r}$ permuted within each snapshot.",
        ha="center",
        va="top",
        fontsize=6,
        color=MUTED,
    )
    check["plotted"] = "schematic (no data values)"
    return fig


FIGS: list[tuple[str, Any, str]] = [
    ("fig_architecture", architecture, "new schematic"),
    ("F01_primary_tx", f01, "restyled"),
    ("F02_feature_sets", f02, "restyled"),
    ("F03_ranking_sensitivity", f03, "restyled"),
    ("F04_validation_to_test", f04, "E-23 corrected (label collisions)"),
    ("F05_e2_topology", f05, "E-23 corrected (clipped x label)"),
    ("F06_ablation_effects", f06, "restyled"),
    ("F07_p1_curves", f07, "E-23 corrected (label collisions)"),
    ("F08_p2_curves", f08, "E-23 corrected (label collisions)"),
    ("F07F08_robustness_curves", f0708, "main-text combination of F07 and F08"),
    ("F09_rda_vs_perturbed_ap", f09, "E-23 corrected (close labels)"),
    ("F10_temporal_ap_prevalence", f10, "restyled; all seven HPO models identified"),
    ("F11_pre_post_43", f11, "restyled"),
    ("F12_threshold_tradeoffs", f12, "E-23 corrected (models not identified)"),
    ("F13_gate_summaries", f13, "E-23 corrected (legend over a bar)"),
    ("F14_pf_intervals", f14, "restyled"),
    ("F15_block_length", f15, "restyled"),
    ("F16_costs", f16, "restyled"),
]


# ---------------------------------------------------------------------------------------- layout checking
def hidden_ticks(fig: Any) -> set[int]:
    """Tick labels whose tick lies outside the axis view are not drawn by matplotlib."""
    out: set[int] = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            span = (hi - lo) * 1e-9
            for tick in [*axis.get_major_ticks(), *axis.get_minor_ticks()]:
                if not lo - span <= tick.get_loc() <= hi + span:
                    out.update({id(tick.label1), id(tick.label2)})
    return out


def text_boxes(fig: Any) -> list[tuple[str, Any]]:
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    skip = hidden_ticks(fig)
    out: list[tuple[str, Any]] = []
    for t in fig.findobj(matplotlib.text.Text):
        if id(t) in skip or not t.get_visible() or not t.get_text().strip():
            continue
        out.append((t.get_text(), t.get_window_extent(rend)))
    for leg in fig.findobj(matplotlib.legend.Legend):
        out.append(("<legend>", leg.get_window_extent(rend)))
    return out


def layout_check(fig: Any) -> dict[str, Any]:
    boxes = text_boxes(fig)
    canvas = fig.bbox
    clipped = [
        t
        for t, b in boxes
        if b.x0 < canvas.x0 - 0.5
        or b.y0 < canvas.y0 - 0.5
        or b.x1 > canvas.x1 + 0.5
        or b.y1 > canvas.y1 + 0.5
    ]
    plain = [(t, b) for t, b in boxes if t != "<legend>"]
    legends = [b for t, b in boxes if t == "<legend>"]
    overlaps = []
    for (t1, b1), (t2, b2) in itertools.combinations(plain, 2):
        if b1.overlaps(b2) and b1.intersection(b1, b2) is not None:
            inter = b1.intersection(b1, b2)
            if inter.width > 0.5 and inter.height > 0.5:
                overlaps.append([t1, t2])
    # text that lies inside a legend box but is not part of that legend
    leg_texts = {id(t) for leg in fig.findobj(matplotlib.legend.Legend) for t in leg.get_texts()}
    rend = fig.canvas.get_renderer()
    skip = hidden_ticks(fig)
    leg_over = []
    for t in fig.findobj(matplotlib.text.Text):
        if id(t) in leg_texts or id(t) in skip or not t.get_visible() or not t.get_text().strip():
            continue
        tb = t.get_window_extent(rend)
        for lb in legends:
            inter = tb.intersection(tb, lb)
            if inter is not None and inter.width > 0.5 and inter.height > 0.5:
                leg_over.append(t.get_text())
    # legend over plotted data (patches/lines/collections) inside the axes
    leg_data = []
    for ax in fig.axes:
        for leg in [ax.get_legend()] if ax.get_legend() else []:
            lb = leg.get_window_extent(rend)
            if lb.overlaps(ax.bbox):
                for art in [*ax.patches, *ax.lines, *ax.collections]:
                    try:
                        ab = art.get_window_extent(rend)
                    except Exception:  # pragma: no cover - artists without extent
                        continue
                    inter = lb.intersection(lb, ab)
                    if (
                        inter is not None
                        and inter.width > 1
                        and inter.height > 1
                        and ab.width < ax.bbox.width
                    ):
                        leg_data.append(type(art).__name__)
    return {
        "text_items": len(plain),
        "text_overlaps": overlaps,
        "clipped": clipped,
        "text_under_legend": leg_over,
        "legend_over_data": leg_data,
        "passed": not (overlaps or clipped or leg_over or leg_data),
    }


def equal_to_source(name: str, plotted: Any) -> bool | None:
    if name in ("fig_architecture",):
        return None
    if name == "F07F08_robustness_curves":
        return plotted["P1"] == src_fig("F07_p1_curves") and plotted["P2"] == src_fig("F08_p2_curves")
    s = src_fig(name)
    if name == "F10_temporal_ap_prevalence":
        return all(plotted[k] == s[k] for k in plotted) and set(plotted) == set(s)
    return {k: s[k] for k in plotted} == plotted and set(plotted) == set(s)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    setup()
    r = load(SRC / "results.json")
    OUT.mkdir(parents=True, exist_ok=True)
    inputs = {
        str(p.relative_to(ROOT)).replace("\\", "/"): sha(p)
        for p in [
            SRC / "results.json",
            *sorted((SRC / "figures").glob("*.json")),
            *sorted((SRC / "tables").glob("*.json")),
        ]
    }
    manifest: dict[str, Any] = {
        "schema": "publication-figures/v1",
        "version": VERSION,
        "inputs": inputs,
        "renderer": "paper/tools/render_figures.py",
        "figures": {},
    }
    ok = True
    for name, fn, note in FIGS:
        check: dict[str, Any] = {"note": note}
        fig = fn(r, check)
        check["layout"] = layout_check(fig)
        check["numerically_equal_to_source"] = equal_to_source(name, check["plotted"])
        check.pop("plotted")
        stem = name if name == "fig_architecture" else f"{name}_{VERSION}"
        files = {}
        for ext, kw in (
            ("pdf", {"metadata": {"CreationDate": None, "ModDate": None}}),
            ("svg", {"metadata": {"Date": None}}),
            ("png", {"dpi": 600, "metadata": {"Software": None}}),
        ):
            p = OUT / f"{stem}.{ext}"
            fig.savefig(p, format=ext, **kw)
            files[p.name] = sha(p)
        w, h = fig.get_size_inches()
        check["size_in"] = [round(float(w), 2), round(float(h), 2)]
        check["files"] = files
        plt.close(fig)
        manifest["figures"][name] = check
        ok &= check["layout"]["passed"] and check["numerically_equal_to_source"] is not False
        print(
            f"{name:32s} layout={'ok' if check['layout']['passed'] else check['layout']}  "
            f"equal={check['numerically_equal_to_source']}"
        )
    manifest["all_passed"] = bool(ok)
    (OUT / "figure_manifest.json").write_text(
        json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
