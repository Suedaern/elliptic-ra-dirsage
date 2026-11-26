"""Synthetic size/power comparison of candidate paired tests (O-STAT-1 follow-up; SAP §13).

Usage: ``python scripts/stat_alternatives_study.py TRIALS EFFECT OUT.json``. Synthetic data only
(``statistics.calibration.synthetic_pair``: 15 steps, step-level heterogeneity, correlated model scores);
nothing here touches the Elliptic data or says anything about Elliptic results.

Compared p-values per trial: SAP percentile bootstrap and centred-null bootstrap (B = 499); a studentised test
with the bootstrap standard error and t_{n-1} quantiles; the exact sign-flip test and the Wilcoxon signed-rank
test on the per-step AP differences (macro estimand); and a step-level randomization test on the pooled-AP
difference that swaps the two models' predictions within randomly chosen steps (499 random swap patterns).
"""

from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score

from elliptic_gnn.statistics.bootstrap import PairedBundle, paired_bootstrap
from elliptic_gnn.statistics.calibration import synthetic_pair

NAMES = (
    "sap_percentile",
    "centered_bootstrap",
    "bootstrap_se_t14",
    "signflip_macro_exact",
    "wilcoxon_macro",
    "randomization_pooled",
)


def main(trials: int, effect: float, out_path: Path) -> dict[str, object]:
    rng = np.random.default_rng(777 if effect == 0 else 778)
    signs = np.array(list(itertools.product([1, -1], repeat=15)), dtype=float)  # 32,768 exact sign patterns
    rows = []
    t0 = time.time()
    for i in range(trials):
        a, b = synthetic_pair(rng, effect=effect)
        r = paired_bootstrap(PairedBundle({42: a}, {42: b}), n_resamples=499, seed=50_000 + i)
        keep = a.labels >= 0
        steps = np.unique(a.steps)
        d = []
        for t in steps:
            m = (a.steps == t) & keep
            if len(np.unique(a.labels[m])) == 2:
                d.append(
                    average_precision_score(a.labels[m], a.scores[m])
                    - average_precision_score(b.labels[m], b.scores[m])
                )
        diffs = np.array(d)
        k = diffs.size
        flips = np.unique(signs[:, :k], axis=0)
        p_signflip = float(np.mean(np.abs(flips @ diffs / k) >= abs(diffs.mean()) - 1e-12))
        p_wilcoxon = float(stats.wilcoxon(diffs).pvalue) if np.any(diffs != 0) else 1.0
        se = (r.ci_high - r.ci_low) / (2 * 1.959964)  # percentile-interval width as a standard-error proxy
        tstat = r.estimate / se if se > 0 else 0.0
        p_t = float(2 * stats.t.sf(abs(tstat), df=len(steps) - 1))
        rr = np.random.default_rng(90_000 + i)
        y, sa, sb, st = a.labels[keep], a.scores[keep], b.scores[keep], a.steps[keep]
        observed = average_precision_score(y, sa) - average_precision_score(y, sb)
        count, n_perm = 0, 499
        for _ in range(n_perm):
            swap = np.isin(st, steps[rr.random(len(steps)) < 0.5])
            xa, xb = np.where(swap, sb, sa), np.where(swap, sa, sb)
            count += (
                abs(average_precision_score(y, xa) - average_precision_score(y, xb)) >= abs(observed) - 1e-12
            )
        rows.append(
            [r.p_value_sap, r.p_value_centered, p_t, p_signflip, p_wilcoxon, (1 + count) / (n_perm + 1)]
        )
    arr = np.array(rows)
    res: dict[str, object] = {
        "note": "synthetic comparison of candidate tests; not a research result",
        "trials": trials,
        "effect": effect,
        "reject_at_0.05": {n: float(np.mean(arr[:, j] <= 0.05)) for j, n in enumerate(NAMES)},
        "mean_p": {n: float(np.mean(arr[:, j])) for j, n in enumerate(NAMES)},
        "monte_carlo_se": float(np.sqrt(0.05 * 0.95 / trials)),
        "seconds": time.time() - t0,
    }
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    print(json.dumps(main(int(sys.argv[1]), float(sys.argv[2]), Path(sys.argv[3]))))
