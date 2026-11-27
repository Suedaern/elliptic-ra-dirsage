"""Frozen HPO selection policy (HPO_PROTOCOL.md; EXPERIMENT_MATRIX §2; D-90).

* Folds: rolling origin F1 (train 1-16, validation 17-22), F2 (1-22 / 23-28), F3 (1-28 / 29-34); seed 42.
* Fold score: pooled AP over the labelled validation nodes of that fold (unknown excluded; scikit-learn AP).
* Candidate score: **equal-weight mean of the three fold-level pooled APs** (never pooled predictions across
  folds; never a mean over only the successful folds).
* Eligibility: all three fold runs COMPLETED with a finite AP. A FAILED / ABORTED / missing fold run, or an
  undefined AP, makes the candidate INELIGIBLE (reported, never imputed).
* Selection (per model, independently): the highest candidate score. Candidates within 0.002 of the best are
  tied; ties are broken by fewer trainable parameters (tree models: no parameter count, skip), then the lower
  learning rate (tree models without one: skip), then the lowest candidate number.
* No eligible candidate -> SELECTION_FAILED; no automatic extra training (a new run needs user approval).
* Locked-test information is never an input (the inputs are validation results only).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

__all__ = ["FOLDS", "TIE_TOLERANCE", "CandidateResult", "select_configuration"]

FOLDS = ("F1", "F2", "F3")
TIE_TOLERANCE = 0.002


@dataclass(frozen=True)
class CandidateResult:
    model_id: str
    candidate_id: str  # e.g. GNN-C3
    fold: str
    status: str  # ledger status of the fold run
    pooled_ap: float | None
    n_params: int | None = None
    lr: float | None = None


def _number(cid: str) -> int:
    return int(cid.rsplit("C", 1)[1])


def select_configuration(model_id: str, results: list[CandidateResult]) -> dict[str, Any]:
    rows = [r for r in results if r.model_id == model_id]
    if any(r.fold not in FOLDS for r in rows):
        raise ValueError("HPO results may only come from the validation folds F1-F3")
    by_cand: dict[str, dict[str, CandidateResult]] = {}
    for r in rows:
        if r.fold in by_cand.setdefault(r.candidate_id, {}):
            raise ValueError(f"{r.candidate_id}/{r.fold}: duplicate fold result")
        by_cand[r.candidate_id][r.fold] = r
    table = []
    for cid in sorted(by_cand, key=_number):
        folds = by_cand[cid]
        reasons = []
        for f in FOLDS:
            fr = folds.get(f)
            if fr is None:
                reasons.append(f"{f}: missing")
            elif fr.status != "COMPLETED":
                reasons.append(f"{f}: {fr.status}")
            elif fr.pooled_ap is None or not math.isfinite(fr.pooled_ap):
                reasons.append(f"{f}: undefined AP")
        any_row = next(iter(folds.values()))
        entry: dict[str, Any] = {
            "candidate_id": cid,
            "fold_ap": {f: (folds[f].pooled_ap if f in folds else None) for f in FOLDS},
            "n_params": any_row.n_params,
            "lr": any_row.lr,
        }
        if reasons:
            entry |= {"eligible": False, "score": None, "reasons": reasons}
        else:
            entry |= {"eligible": True, "score": sum(folds[f].pooled_ap for f in FOLDS) / 3.0}  # type: ignore[misc]
        table.append(entry)
    eligible = [e for e in table if e["eligible"]]
    if not eligible:
        return {"model_id": model_id, "status": "SELECTION_FAILED", "selected": None, "candidates": table}
    best = max(e["score"] for e in eligible)
    tied = [e for e in eligible if best - e["score"] < TIE_TOLERANCE]

    def key(e: dict[str, Any]) -> tuple[float, float, int]:
        params = e["n_params"] if e["n_params"] is not None else 0
        lr = e["lr"] if e["lr"] is not None else 0.0
        return (params, lr, _number(e["candidate_id"]))

    chosen = min(tied, key=key)
    return {
        "model_id": model_id,
        "status": "SELECTED",
        "selected": chosen["candidate_id"],
        "best_score": best,
        "tied_candidates": [e["candidate_id"] for e in tied],
        "tie_break": "fewer parameters, then lower learning rate, then lower candidate number"
        if len(tied) > 1
        else None,
        "candidates": table,
    }
