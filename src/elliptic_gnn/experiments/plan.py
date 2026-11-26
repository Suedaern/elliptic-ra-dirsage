"""Deterministic research execution plan from the experiment matrix (RESEARCH_EXECUTION_POLICY.md).

Every training fit of the matrix becomes one :class:`Job` with a stable ID; inference-only evaluations become
separate jobs (never counted as training). Configurations are references until Phase 6C freezes them:

* ``pilot:<model>``      provisional pilot configuration (``configs/experiments/pilot_plan_draft.yaml``)
* ``hpo:<model>:<i>``    i-th candidate of the model's HPO list (Phase 6C)
* ``selected:<model>``   the model's own selected configuration (D-18)
* ``inherits:<parent>``  RI/SP inherit RA's selection, the uniform control inherits Dir-SAGE-G's (D-11R, D-69)

Seed-42 final checkpoints of tuned models are **reused** from their HPO F3 seed-42 run of the selected
configuration (``reuse`` jobs, no training). Reuse is allowed only when the provenance matches exactly (model,
feature set, fold, seed, configuration hash, graph variant, dataset and graph hashes). The plan hash is the
SHA-256 of the canonical job list; duplicate training keys are refused.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from elliptic_gnn.config.hashing import config_hash
from elliptic_gnn.config.loader import load_matrix
from elliptic_gnn.config.protocol import ExperimentMatrixDocument
from elliptic_gnn.errors import IntegrityError

__all__ = ["CPU_MODELS", "Job", "ResearchPlan", "build_plan", "load_plan"]

CPU_MODELS = frozenset({"rf", "xgb"})
Operation = Literal["train", "reuse_checkpoint", "inference"]
RequiredAuthorization = Literal["pilot", "hpo", "main_experiment"]

TUNED_INHERIT = {"ri_dirsage_g": "ra_dirsage", "sp_dirsage": "ra_dirsage", "dirsage_uniform": "dirsage_g"}


@dataclass(frozen=True)
class Job:
    job_id: str
    experiment_id: str
    operation: Operation
    stage: Literal["pilot", "hpo", "dev"]
    model_id: str
    feature_set: str
    fold: str
    seed: int
    config_ref: str
    graph_variant: str
    device: Literal["cpu", "cuda"]
    tag: str
    required_authorization: RequiredAuthorization
    depends_on: tuple[str, ...] = ()
    expected_outputs: tuple[str, ...] = ()
    perturbation: tuple[str, float, int] | None = None

    def training_key(self) -> tuple[Any, ...]:
        return (
            self.model_id,
            self.feature_set,
            self.fold,
            self.seed,
            self.config_ref,
            self.graph_variant,
            self.tag,
        )


@dataclass
class ResearchPlan:
    matrix_version: str
    jobs: list[Job]
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def plan_sha256(self) -> str:
        return config_hash({"matrix_version": self.matrix_version, "jobs": [asdict(j) for j in self.jobs]})

    def by_operation(self, op: str) -> list[Job]:
        return [j for j in self.jobs if j.operation == op]

    def job(self, job_id: str) -> Job:
        for j in self.jobs:
            if j.job_id == job_id:
                return j
        raise KeyError(job_id)

    def summary(self) -> dict[str, Any]:
        train = self.by_operation("train")
        return {
            "matrix_version": self.matrix_version,
            "plan_sha256": self.plan_sha256,
            "training_jobs": len(train),
            "reuse_jobs": len(self.by_operation("reuse_checkpoint")),
            "inference_jobs_development": len(self.by_operation("inference")),
            "training_by_stage": dict(Counter(j.stage for j in train)),
            "training_by_experiment": dict(Counter(j.experiment_id for j in train)),
            "training_by_device": dict(Counter(j.device for j in train)),
            **self.counts,
        }


def _device(model: str) -> Literal["cpu", "cuda"]:
    return "cpu" if model in CPU_MODELS else "cuda"


def _outputs(job_id: str) -> tuple[str, ...]:
    return (
        f"{job_id}/checkpoint",
        f"{job_id}/checkpoint.meta.json",
        f"{job_id}/predictions_val.npz",
        f"{job_id}/ledger_record",
    )


def _config_ref(model: str, tag: str, cfg_index: int) -> str:
    if tag in ("pilot", "pilot_repeat"):
        return f"pilot:{model}"
    if tag == "hpo":
        return f"hpo:{model}:{cfg_index}"
    if model in TUNED_INHERIT:
        return f"inherits:{TUNED_INHERIT[model]}"
    return f"selected:{model}"


def build_plan(matrix: ExperimentMatrixDocument) -> ResearchPlan:
    stage_of = {"pilot": "pilot", "pilot_repeat": "pilot", "hpo": "hpo", "final": "dev"}
    auth_of: dict[str, RequiredAuthorization] = {"pilot": "pilot", "hpo": "hpo", "dev": "main_experiment"}
    jobs: list[Job] = []
    for g in matrix.groups:
        for k in g.train_keys:
            for model in k.models:
                for fs in k.feature_sets:
                    for fold in k.folds:
                        for seed in k.seeds:
                            for c in range(k.configs):
                                stage = stage_of[k.tag]
                                ref = _config_ref(model, k.tag, c)
                                ref_id = ref.replace(":", "-")
                                jid = f"{g.id}:{model}:{fs}:{fold}:s{seed}:{ref_id}:{k.graph}:{k.tag}"
                                deps: list[str] = []
                                if ref.startswith("selected:") or ref.startswith("inherits:"):
                                    deps.append(f"selection:{ref.split(':', 1)[1]}")
                                if k.graph != "clean":
                                    deps.append(f"artifact:{k.graph}_graphs (deferred, D-61)")
                                jobs.append(
                                    Job(
                                        job_id=jid,
                                        experiment_id=g.id,
                                        operation="train",
                                        stage=stage,  # type: ignore[arg-type]
                                        model_id=model,
                                        feature_set=fs,
                                        fold=fold,
                                        seed=seed,
                                        config_ref=ref,
                                        graph_variant=k.graph,
                                        device=_device(model),
                                        tag=k.tag,
                                        required_authorization=auth_of[stage],
                                        depends_on=tuple(deps),
                                        expected_outputs=_outputs(jid),
                                    )
                                )
        if g.reused_checkpoints is not None:
            models = sorted({m for k in g.train_keys for m in k.models})
            for model in models:
                jid = f"{g.id}:{model}:TX:F3:s{g.reused_checkpoints.seed}:reuse"
                jobs.append(
                    Job(
                        job_id=jid,
                        experiment_id=g.id,
                        operation="reuse_checkpoint",
                        stage="dev",
                        model_id=model,
                        feature_set="TX",
                        fold="F3",
                        seed=g.reused_checkpoints.seed,
                        config_ref=f"selected:{model}",
                        graph_variant="clean",
                        device=_device(model),
                        tag="final_reuse",
                        required_authorization="main_experiment",
                        depends_on=(f"selection:{model}", f"hpo_checkpoint:{model}:F3:s42:selected"),
                        expected_outputs=(f"{jid}/provenance_match_record",),
                    )
                )
    # inference-only development evaluations (never training)
    rob = next(g for g in matrix.groups if g.id == "E5-ROB")
    rob_models = ["sage", "dirsage", "dirsage_g", "ra_dirsage", "ri_dirsage_g", "sp_dirsage"]
    if rob.eval_factors is None or rob.eval_factors.models != len(
        rob_models
    ):  # pragma: no cover - matrix guard
        raise IntegrityError("E5-ROB model list differs from the matrix")
    for model in rob_models:
        for seed in matrix.conventions.final_seeds:
            for ptype in ("P1", "P2"):
                for level in (0.10, 0.25, 0.50):
                    for base in matrix.perturbations.base_seeds:
                        jid = f"E5-ROB:{model}:TX:F3:s{seed}:{ptype}-{level}-{base}"
                        jobs.append(
                            Job(
                                jid, "E5-ROB", "inference", "dev", model, "TX", "F3", seed,
                                f"checkpoint:{model}:s{seed}", "clean", _device(model), "robustness",
                                "main_experiment", (f"checkpoint:{model}:TX:F3:s{seed}",),
                                (f"{jid}/predictions_val.npz",), (ptype, level, base),
                            )
                        )  # fmt: skip
    cost_models = [
        "rf",
        "xgb",
        "mlp",
        "sage",
        "dirsage",
        "dirsage_g",
        "ra_dirsage",
        "ri_dirsage_g",
        "sp_dirsage",
    ]
    for model in cost_models:
        jid = f"S-COST:{model}:TX:F3:s42:timing"
        jobs.append(
            Job(
                jid, "S-COST", "inference", "dev", model, "TX", "F3", 42, f"checkpoint:{model}:s42", "clean",
                _device(model), "cost", "main_experiment", (f"checkpoint:{model}:TX:F3:s42",),
                (f"{jid}/timing.json",),
            )
        )  # fmt: skip
    plan = ResearchPlan(matrix.version, jobs)
    _validate(plan, matrix)
    plan.counts = {
        "final_eligible_checkpoints": matrix.totals.final_eligible_checkpoints,
        "inference_only_test_phase9_locked": matrix.totals.inference_only_test_phase9,
        "pilot_inference_evals": next(g.inference_evals for g in matrix.groups if g.id == "PIL"),
    }
    return plan


def _validate(plan: ResearchPlan, matrix: ExperimentMatrixDocument) -> None:
    train = plan.by_operation("train")
    if len(train) != matrix.totals.training_runs:
        raise IntegrityError(
            f"plan has {len(train)} training jobs; the matrix says {matrix.totals.training_runs}"
        )
    ids = [j.job_id for j in plan.jobs]
    if len(ids) != len(set(ids)):
        raise IntegrityError("duplicate job IDs in the plan")
    keys = Counter(j.training_key() for j in train)
    dup = [k for k, n in keys.items() if n > 1]
    if dup:
        raise IntegrityError(f"duplicate training jobs: {dup[:3]}")
    dev_inf = sum(g.inference_evals for g in matrix.groups if g.category != "pilot")
    if len(plan.by_operation("inference")) != dev_inf:
        raise IntegrityError("inference jobs differ from the matrix's development inference count")
    reuse = sum(g.reused_checkpoints.count for g in matrix.groups if g.reused_checkpoints)
    if len(plan.by_operation("reuse_checkpoint")) != reuse:
        raise IntegrityError("reuse jobs differ from the matrix's reused-checkpoint count")


def load_plan(root: Path) -> ResearchPlan:
    from elliptic_gnn.config.loader import load_research_config

    cfg = load_research_config(Path(root) / "configs" / "project.yaml")
    return build_plan(load_matrix(Path(root) / cfg.experiment_matrix_file))


def reuse_allowed(source: dict[str, Any], target: dict[str, Any]) -> bool:
    """Checkpoint reuse only on an exact provenance match."""
    fields = ("model_id", "feature_set", "fold", "seed", "config_hash", "graph_variant",
              "dataset_manifest_sha256",
              "graph_artifact_root")  # fmt: skip
    return all(source.get(f) is not None and source.get(f) == target.get(f) for f in fields)
