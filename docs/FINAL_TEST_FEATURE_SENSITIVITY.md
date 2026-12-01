# Final Test Feature-Set Sensitivity (RQ6, locked test, descriptive)

**LOCKED TEST — descriptive; not a leakage-inflation estimate** (SAP §8a): dimensionality (21 / 93 / 165), information
content and configuration transfer change together with the address aggregates. TX is not proven leakage-free.

## 1. Seed-paired differences in pooled AP (mean; seeds positive)

| Model | TX − LOCAL | TX − FULL | LOCAL − FULL |
|---|---|---|---|
| RF | −0.269 (0/5) | −0.276 (0/5) | −0.008 (0/5) |
| XGBoost | −0.393 (0/5) | −0.432 (0/5) | −0.040 (0/5) |
| MLP | −0.173 (0/5) | +0.069 (3/5) | +0.242 (5/5) |
| GraphSAGE | −0.162 (0/5) | −0.119 (0/5) | +0.043 (3/5) |
| Dir-SAGE | −0.180 (0/5) | +0.032 (4/5) | +0.212 (5/5) |
| Dir-SAGE-G | −0.086 (2/5) | +0.094 (4/5) | +0.180 (5/5) |
| RA-DirSAGE | −0.104 (1/5) | +0.055 (4/5) | +0.159 (5/5) |

## 2. Rankings and agreement

- TX: RF > Dir-SAGE-G > RA-DirSAGE > MLP > Dir-SAGE > XGBoost > GraphSAGE.
- LOCAL: RF > XGBoost > MLP > Dir-SAGE > Dir-SAGE-G > RA-DirSAGE > GraphSAGE.
- FULL: RF > XGBoost > GraphSAGE > Dir-SAGE-G > RA-DirSAGE > Dir-SAGE > MLP.
- Kendall's τ: TX–LOCAL 0.238, TX–FULL 0.143, LOCAL–FULL 0.143 (validation: −0.048, −0.048, 1.0).

## 3. Description

LOCAL features improve every model over TX (all but three seed comparisons). Adding the address aggregates (FULL)
helps the tree ensembles slightly but **hurts every directional neural model and the MLP relative to LOCAL in all five
seeds**, so that for those models FULL is at or below TX on average. On validation, LOCAL and FULL were nearly
interchangeable (LOCAL–FULL ≈ 0); the divergence appears only on the test period. Bootstrap uncertainty and τ
distributions are FAZ 10.
