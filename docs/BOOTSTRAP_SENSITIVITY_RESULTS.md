# Bootstrap Block-Length Sensitivity (PF1–PF8)

Status: FAZ 10. Pre-specified sensitivity analysis (SAP §17; `statistical_analysis` policy): L = 1 is primary,
L = 2 and L = 3 are sensitivity analyses. The block length was not selected by result; every block length is
reported. Source: `results.json` (`draws`, `primary.*.L1/L2/L3`), table T13, figure F15.

## 1. Draws

| L | Construction | Requested | Attempted | Valid | Invalid | Draws SHA-256 (prefix) |
|---|---|---|---|---|---|---|
| 1 | i.i.d. steps | 10,000 | 10,000 | 10,000 | 0 | `514eaf61…` |
| 2 | moving blocks, starts uniform in [0, n − 2], non-circular, truncated to n = 15 | 10,000 | 10,000 | 10,000 | 0 | `f6c679fd…` |
| 3 | moving blocks, starts uniform in [0, n − 3], non-circular, truncated to n = 15 | 10,000 | 10,000 | 10,000 | 0 | `d7fcf3e0…` |

Seed 42 (`numpy.random.default_rng`) per block length; cap 10 × B = 100,000 attempts; no draw was rejected (every test
step has both classes). One set of draws per block length is shared by all contrasts (common resamples).

## 2. Intervals

| PF | Δ | L = 1 | L = 2 | L = 3 | Position relative to 0 |
|---|---|---|---|---|---|
| PF1 | +0.0394 | [−0.1259, +0.1563] | [−0.1371, +0.1568] | [−0.1529, +0.1558] | covers 0 at every L |
| PF2 | −0.0461 | [−0.2545, +0.1526] | [−0.2698, +0.1761] | [−0.2772, +0.1886] | covers 0 at every L |
| PF3 | +0.0939 | [+0.0123, +0.1416] | [+0.0069, +0.1418] | [+0.0077, +0.1343] | above 0 at every L |
| PF4 | +0.0825 | [+0.0423, +0.1280] | [+0.0339, +0.1249] | [+0.0302, +0.1260] | above 0 at every L |
| PF5 | −0.0564 | [−0.0889, −0.0267] | [−0.0827, −0.0265] | [−0.0785, −0.0252] | below 0 at every L |
| PF6 | +0.0194 | [−0.0110, +0.0460] | [−0.0153, +0.0531] | [−0.0144, +0.0570] | covers 0 at every L |
| PF7 | −0.0031 | [−0.0107, +0.0060] | [−0.0086, +0.0059] | [−0.0077, +0.0059] | covers 0 at every L |
| PF8 | −0.0685 | [−0.0846, −0.0353] | [−0.0890, −0.0303] | [−0.0888, −0.0235] | below 0 at every L |

## 3. Reading

No interval changes its position relative to zero between L = 1, 2 and 3. Widths change by small amounts in both
directions; there is no systematic widening that would indicate strong short-range temporal dependence, but 15 steps
are too few to estimate dependence. The intervals stay nominal: their coverage is not validated, and the same
under-coverage caveat applies to every block length. Bootstrap p-values are not reported (the policy does not
define one); the randomization p-values are block-length independent.
