# Proxy Numerical Consistency (Phase 6A; resolves T40)

## 1. Policy (D-74)

1. Standardised features in **float64**: `FeatureScaler.transform64` of the raw development features (the same
   computation Phase 3 used for the stored clean proxies), read through the audited loader.
2. Raw proxies in float64 with `compute_raw_proxies` on the **active** graph (clean or perturbed).
3. The **training-fitted** proxy scaler (`ProxyScaler.transform`), rebuilt from the proxy-scaler manifest and verified
   against its hash; never refitted.
4. **One** conversion to float32, at the model-input boundary (inside `ProxyScaler.transform`).
5. The same functions for clean and perturbed graphs (`models.proxy_inputs.with_active_graph(..., x64=...)`; the
   adapter passes the float64 features whenever the source provides them).

No artifact needs to be regenerated: the policy reproduces the stored Phase 3 proxies exactly (§3).

## 2. Tolerances and their rationale

| Quantity | Tolerance | Reason |
|---|---|---|
| float64 path vs stored proxies | 1e-6 (observed 0.0) | identical computation; allows a few float32 ulps (ε₃₂ ≈ 1.2e-7) for standardised values of order 1–10 |
| float32-feature path vs stored | 1e-4 (observed 2.4e-7) | fallback only; dot products over 21–165 float32-rounded features |
| log-degree proxies vs (log1p(deg) − mean)/std | 1e-6 (observed 4.8e-7) | stored values are float32-rounded float64 results |

## 3. Development comparison (F3, TX; steps 1–34; no model)

| Check | Result |
|---|---|
| float64 path vs stored clean proxies, max \|diff\| | **0.0** (bitwise identical) |
| float32-feature path vs stored, max \|diff\| | 2.4e-7 |
| log-degree consistency, max \|diff\| | 4.8e-7 |
| zero-norm feature pairs (cosine set to 0) | 0 |
| unavailable similarities not equal to 0 | 0 |
| all values finite | yes |
| deterministic node alignment (node-order hashes vs construction and SP manifests) | yes |
| P2 (ρ = 0.25, seed 101): degree proxies identical to clean | yes; similarity proxies change |
| clean / perturbed common path | yes (one function; on the clean edge index it reproduces the stored proxies) |

Synthetic counterpart: readiness sentinel R13.

## 4. Consequence for Phase 6B

Perturbed-graph proxies (inference-time robustness) are computed with exactly the clean computation; differences
between clean and perturbed proxies therefore reflect only the graph change. The float32-feature fallback remains only
for sources that cannot provide float64 features (synthetic fixtures).
