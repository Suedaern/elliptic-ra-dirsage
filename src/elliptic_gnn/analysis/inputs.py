"""Manifest-driven, fail-closed loading of the immutable FAZ 10 analysis inputs (amendment v1.0.6).

The only inputs are the write-once FAZ 9B artifacts: the FAZ 10 analysis-input manifest, the final metric and
prediction manifests it binds, the final checkpoint manifest, the final test plan and the canonical prediction
artifacts (each read with its recorded SHA-256). Nothing here opens the test loader, reads test features or
graph tensors, loads a model or writes a node-level value: prediction artifacts are read into memory, aligned
and reduced to the labelled rows; transaction IDs never leave this module.

Rejected (``IntegrityError``): a missing or self-inconsistent manifest, a manifest whose hash differs from the
expected (plan-bound) hash, missing, duplicated or ineligible entries, an incomplete seed set, a feature set,
graph condition or perturbation seed outside the frozen design, a prediction artifact whose hash, metadata,
node or snapshot alignment or labels differ, thresholds not bound to their checkpoint, and test steps other
than 35-49.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from elliptic_gnn.config.hashing import config_hash
from elliptic_gnn.errors import IntegrityError

__all__ = [
    "CLEAN",
    "E2_CONDITION",
    "FEATURE_SETS",
    "FINAL_DIR",
    "INPUT_MANIFEST",
    "MAIN_MODELS",
    "MODEL_SEEDS",
    "PERTURBATION_CONDITIONS",
    "ROBUSTNESS_MODELS",
    "TEST_STEPS",
    "AnalysisInputs",
    "EntryKey",
    "load_inputs",
    "manifest_self_hash_ok",
    "parse_condition",
]

FINAL_DIR = Path("artifacts") / "manifests" / "finaltest"
INPUT_MANIFEST = FINAL_DIR / "faz10_analysis_input_manifest.json"
TEST_STEPS = tuple(range(35, 50))
MODEL_SEEDS = (42, 123, 2026, 3407, 5678)
FEATURE_SETS = ("TX", "LOCAL", "FULL")
CLEAN = "clean"
E2_CONDITION = "p2_max_rewired"
MAIN_MODELS = ("rf", "xgb", "mlp", "sage", "dirsage", "dirsage_g", "ra_dirsage")
CONTROL_MODELS = ("ri_dirsage_g", "sp_dirsage", "dirsage_uniform")
E2_MODELS = ("sage", "dirsage")
ROBUSTNESS_MODELS = ("sage", "dirsage", "dirsage_g", "ra_dirsage", "ri_dirsage_g", "sp_dirsage")
LEVEL_CODES = {"100": 0.10, "250": 0.25, "500": 0.50}
PERTURBATION_SEEDS = (101, 202, 303)
PERTURBATION_CONDITIONS = tuple(
    f"{pt}-{code}-s{ps}" for pt in ("P1", "P2") for code in LEVEL_CODES for ps in PERTURBATION_SEEDS
)
_COND = re.compile(r"^(P1|P2)-(100|250|500)-s(\d+)$")

# : The frozen evaluation design (EXPERIMENT_MATRIX phase9_test_evals): (experiment, model, feature set,
# condition)
DESIGN: tuple[tuple[str, str, str, str], ...] = (
    *(("TEST-CLEAN", m, fs, CLEAN) for fs in FEATURE_SETS for m in MAIN_MODELS),
    *(("TEST-CLEAN", m, "TX", CLEAN) for m in CONTROL_MODELS),
    *(("TEST-CLEAN", m, "TX", E2_CONDITION) for m in E2_MODELS),
    *(("TEST-ROB", m, "TX", c) for m in ROBUSTNESS_MODELS for c in PERTURBATION_CONDITIONS),
)
EXPECTED_ENTRIES = len(DESIGN) * len(MODEL_SEEDS)  # 670

FArr = npt.NDArray[np.float64]


def parse_condition(condition: str) -> tuple[str, float, int] | None:
    """``P2-250-s202`` -> ("P2", 0.25, 202); ``None`` for the clean and E2 conditions."""
    m = _COND.match(condition)
    if not m:
        return None
    return m.group(1), LEVEL_CODES[m.group(2)], int(m.group(3))


@dataclass(frozen=True, order=True)
class EntryKey:
    model: str
    feature_set: str
    condition: str
    seed: int


def manifest_self_hash_ok(body: dict[str, Any]) -> bool:
    return config_hash({k: v for k, v in body.items() if k != "manifest_sha256"}) == body.get(
        "manifest_sha256"
    )


def _read(path: Path, what: str) -> dict[str, Any]:
    if not path.is_file():
        raise IntegrityError(f"{what} missing: {path.as_posix()}")
    try:
        body: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise IntegrityError(f"{what} is not valid JSON ({exc.msg})") from exc
    if not manifest_self_hash_ok(body):
        raise IntegrityError(f"{what} self-hash mismatch (corrupted or edited)")
    return body


@dataclass
class AnalysisInputs:
    """Aligned labelled test rows and per-entry scores. Row order: (snapshot, transaction) ascending."""

    manifest_sha256: str
    labels: npt.NDArray[np.int8]
    step: npt.NDArray[np.int64]  # index 0..14 into ``steps``
    steps: tuple[int, ...]
    scores: dict[EntryKey, FArr]
    entries: dict[EntryKey, dict[str, Any]]
    metric_rows: dict[EntryKey, dict[str, Any]]
    n_unknown_rows: int
    references: dict[str, str]
    recomputation: dict[str, Any] = field(default_factory=dict)

    @property
    def pos_per_step(self) -> npt.NDArray[np.int64]:
        return np.bincount(self.step, weights=(self.labels == 1), minlength=len(self.steps)).astype(np.int64)

    @property
    def neg_per_step(self) -> npt.NDArray[np.int64]:
        return np.bincount(self.step, weights=(self.labels == 0), minlength=len(self.steps)).astype(np.int64)

    def arm(self, model: str, feature_set: str, condition: str) -> dict[int, FArr]:
        out = {
            k.seed: v
            for k, v in self.scores.items()
            if (k.model, k.feature_set, k.condition) == (model, feature_set, condition)
        }
        if sorted(out) != list(MODEL_SEEDS):
            raise IntegrityError(
                f"{model}/{feature_set}/{condition}: seeds {sorted(out)} != {list(MODEL_SEEDS)}"
            )
        return out

    def robustness_arm(self, model: str, ptype: str) -> dict[int, dict[float, list[FArr]]]:
        """``[seed][level]`` -> score vectors (level 0.0: the TX clean slot; others: realisations
        101/202/303).
        """
        clean = self.arm(model, "TX", CLEAN)
        out: dict[int, dict[float, list[FArr]]] = {s: {0.0: [clean[s]]} for s in MODEL_SEEDS}
        for code, lv in LEVEL_CODES.items():
            for ps in PERTURBATION_SEEDS:
                vals = self.arm(model, "TX", f"{ptype}-{code}-s{ps}")
                for s in MODEL_SEEDS:
                    out[s].setdefault(lv, []).append(vals[s])
        return out


def _check_entry(e: dict[str, Any]) -> tuple[str, EntryKey]:
    key = EntryKey(str(e["model_id"]), str(e["feature_set"]), str(e["graph_condition"]), int(e["model_seed"]))
    design = (str(e["experiment_id"]), key.model, key.feature_set, key.condition)
    if design not in DESIGN:
        raise IntegrityError(f"{e['op_id']}: {design} is outside the frozen evaluation design")
    if key.seed not in MODEL_SEEDS:
        raise IntegrityError(f"{e['op_id']}: model seed {key.seed} is not a frozen final seed")
    if e.get("status") != "COMPLETED" or e.get("eligible") is not True:
        raise IntegrityError(f"{e['op_id']}: not an eligible completed operation")
    parsed = parse_condition(key.condition)
    if parsed is not None:
        if e.get("perturbation_seed") != parsed[2] or parsed[2] not in PERTURBATION_SEEDS:
            raise IntegrityError(f"{e['op_id']}: perturbation seed differs from its condition")
        if e.get("condition_status") not in ("ACHIEVED", "PARTIAL", "FAILED_REWIRING"):
            raise IntegrityError(f"{e['op_id']}: perturbation condition status missing")
    elif e.get("perturbation_seed") is not None:
        raise IntegrityError(f"{e['op_id']}: a clean or E2 evaluation has no perturbation seed")
    thr = e.get("threshold_provenance") or {}
    if thr.get("bound_checkpoint_sha256") != e.get("checkpoint_sha256") or not e.get("checkpoint_sha256"):
        raise IntegrityError(f"{e['op_id']}: frozen thresholds are not bound to the evaluated checkpoint")
    if e.get("undefined_snapshots"):
        raise IntegrityError(f"{e['op_id']}: undefined snapshot metrics are not expected for the test period")
    return str(e["op_id"]), key


def load_inputs(
    root: Path,
    *,
    expected_manifest_sha256: str | None,
    manifest_path: Path = INPUT_MANIFEST,
    expected_entries: int | None = EXPECTED_ENTRIES,
    recompute_metrics: bool = True,
) -> AnalysisInputs:
    """Validate every reference and load the 670 canonical prediction artifacts (fail closed)."""
    from elliptic_gnn.evaluation.metrics import evaluate
    from elliptic_gnn.evaluation.predictions import load_predictions

    root = Path(root)
    man = _read(root / manifest_path, "FAZ 10 analysis-input manifest")
    if man.get("schema_id") != "faz10-analysis-input-manifest/v1":
        raise IntegrityError("unexpected analysis-input manifest schema")
    if expected_manifest_sha256 is not None and man["manifest_sha256"] != expected_manifest_sha256:
        raise IntegrityError("analysis-input manifest differs from the plan-bound manifest")
    auth = str(man["authorization_id"])
    metric = _read(root / FINAL_DIR / f"final_metric_manifest_{auth}.json", "final metric manifest")
    predm = _read(root / FINAL_DIR / f"final_prediction_manifest_{auth}.json", "final prediction manifest")
    ckm = _read(root / FINAL_DIR / "final_checkpoint_manifest.json", "final checkpoint manifest")
    plan = _read(root / FINAL_DIR / "final_test_plan.json", "final test plan")
    refs = {
        "final_metric_manifest_sha256": metric["manifest_sha256"],
        "final_prediction_manifest_sha256": predm["manifest_sha256"],
        "final_checkpoint_manifest_sha256": ckm["manifest_sha256"],
        "final_test_plan_sha256": plan["manifest_sha256"],
    }
    for k, v in refs.items():
        if man.get(k) != v:
            raise IntegrityError(f"analysis-input manifest {k} does not match the stored manifest")
    entries = list(man.get("entries") or [])
    if expected_entries is not None and len(entries) != expected_entries:
        raise IntegrityError(f"expected {expected_entries} analysis-input entries, found {len(entries)}")
    ops = Counter(str(e.get("op_id")) for e in entries)
    dup = sorted(k for k, n in ops.items() if n > 1)
    if dup:
        raise IntegrityError(f"duplicate analysis-input records: {dup[:3]}")
    pred_by = {str(x["op_id"]): x for x in predm.get("entries", [])}
    rows_by = {str(r["op_id"]): r for r in metric.get("rows", []) if r.get("operation") == "test_inference"}
    slots = {str(s["slot_id"]): s for s in ckm.get("slots", [])}
    keyed: dict[EntryKey, dict[str, Any]] = {}
    for e in entries:
        op, key = _check_entry(e)
        if key in keyed:
            raise IntegrityError(f"duplicate analysis-input record for {key}")
        pm = pred_by.get(op)
        if pm is None or pm.get("predictions_sha256") != e.get("predictions_sha256"):
            raise IntegrityError(f"{op}: prediction hash differs from the final prediction manifest")
        slot = slots.get(str(e.get("slot_id")))
        if (
            slot is None
            or slot.get("checkpoint_sha256") != e.get("checkpoint_sha256")
            or not slot.get("eligible")
        ):
            raise IntegrityError(f"{op}: checkpoint provenance differs from the final checkpoint manifest")
        if op not in rows_by:
            raise IntegrityError(f"{op}: no final metric record")
        keyed[key] = e
    groups = Counter((k.model, k.feature_set, k.condition) for k in keyed)
    for g, n in groups.items():
        if n != len(MODEL_SEEDS):
            raise IntegrityError(f"{g}: {n} model seeds (missing seed)")
    if set(groups) != {(m, fs, c) for _, m, fs, c in DESIGN}:
        raise IntegrityError("the analysis inputs do not cover the frozen evaluation design")

    ref_key: tuple[npt.NDArray[Any], npt.NDArray[Any], npt.NDArray[Any]] | None = None
    order_ref: npt.NDArray[np.int64] | None = None
    scores: dict[EntryKey, FArr] = {}
    max_diff = 0.0
    checked = 0
    for key in sorted(keyed):
        e = keyed[key]
        pred, meta = load_predictions(
            root / str(e["predictions_file"]),
            expected_sha256=str(e["predictions_sha256"]),
            expected={"model_id": key.model, "model_seed": key.seed, "feature_set": key.feature_set},
        )
        if meta.checkpoint_sha256 != e["checkpoint_sha256"] or meta.synthetic != bool(
            man.get("synthetic", False)
        ):
            raise IntegrityError(
                f"{e['op_id']}: prediction metadata differs from its checkpoint or data origin"
            )
        if tuple(int(t) for t in np.unique(pred.steps)) != TEST_STEPS:
            raise IntegrityError(f"{e['op_id']}: prediction steps are not the locked test steps 35-49")
        order = np.lexsort((pred.node_ids, pred.steps))
        trip = (pred.steps[order], pred.node_ids[order], pred.labels[order])
        if ref_key is None:
            ref_key, order_ref = trip, order
        elif not (np.array_equal(trip[0], ref_key[0]) and np.array_equal(trip[1], ref_key[1])):
            raise IntegrityError(
                f"{e['op_id']}: node or snapshot alignment differs from the reference population"
            )
        elif not np.array_equal(trip[2], ref_key[2]):
            raise IntegrityError(f"{e['op_id']}: labels differ from the reference population")
        if np.any((np.diff(trip[0]) == 0) & (np.diff(trip[1]) == 0)):
            raise IntegrityError(f"{e['op_id']}: duplicated prediction rows")
        scores[key] = pred.scores[order].astype(np.float64)
        if recompute_metrics:
            row = rows_by[str(e["op_id"])]
            thr = e["threshold_provenance"]
            rep = evaluate(
                pred,
                {
                    k: (math.inf if thr[k] is None else float(thr[k]))
                    for k in ("default", "f1_opt", "low_fpr")
                },
            )
            stored = row["metrics"]
            pairs = [
                (rep.pooled_ap, stored["pooled_ap"]),
                (rep.macro_ap, stored["macro_snapshot_ap"]),
                (rep.pooled_roc_auc, stored["roc_auc"]),
            ]
            pairs += [(v, stored["per_snapshot_ap"][str(t)]) for t, v in rep.per_snapshot_ap.items()]
            for name, tm in rep.threshold_metrics.items():
                for mk, mv in tm.items():
                    sv = stored["at_threshold"][name].get(mk)
                    pairs.append((mv, sv))
            for a, b in pairs:
                if a is None or b is None or (isinstance(a, float) and math.isnan(a)):
                    if not (
                        (a is None or (isinstance(a, float) and math.isnan(a)))
                        and (b is None or (isinstance(b, float) and math.isnan(b)))
                    ):
                        raise IntegrityError(
                            f"{e['op_id']}: a stored metric is undefined where the recomputed one is not"
                        )
                    continue
                max_diff = max(max_diff, abs(float(a) - float(b)))
            checked += 1
    assert ref_key is not None
    assert order_ref is not None
    steps_all, _, labels_all = ref_key
    keep = labels_all >= 0
    steps = tuple(int(t) for t in np.unique(steps_all[keep]))
    if steps != TEST_STEPS:
        raise IntegrityError("labelled rows do not cover the locked test steps 35-49")
    step_idx = np.searchsorted(np.array(steps), steps_all[keep]).astype(np.int64)
    scores = {k: v[keep] for k, v in scores.items()}
    if max_diff > 1e-12:
        raise IntegrityError(
            f"recomputed metrics differ from the final metric manifest (max |diff| {max_diff:.3g})"
        )
    return AnalysisInputs(
        manifest_sha256=str(man["manifest_sha256"]),
        labels=labels_all[keep].astype(np.int8),
        step=step_idx,
        steps=steps,
        scores=scores,
        entries=keyed,
        metric_rows={k: rows_by[str(v["op_id"])] for k, v in keyed.items()},
        n_unknown_rows=int((~keep).sum()),
        references=refs | {"analysis_input_manifest_sha256": str(man["manifest_sha256"])},
        recomputation={
            "records_recomputed": checked,
            "max_abs_difference": max_diff,
            "metrics_per_record": "pooled AP, macro AP, ROC-AUC, 15 per-step AP, 3 x 12 threshold metrics",
        },
    )
