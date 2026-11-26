"""Pilot plan model (PILOT_EXPERIMENT_PLAN.md). The plan is data; it authorises nothing by itself."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, model_validator

from elliptic_gnn.config.hashing import config_hash
from elliptic_gnn.config.schema import StrictModel
from elliptic_gnn.experiments.plan import ResearchPlan

__all__ = ["PILOT_PLAN_FILE", "PilotPlan", "PilotRun", "load_pilot_plan"]

PILOT_PLAN_FILE = Path("configs") / "experiments" / "pilot_plan_draft.yaml"


class DataScope(StrictModel):
    fold: Literal["F3"]
    feature_set: Literal["TX"]
    train_steps: tuple[int, int]
    validation_steps: tuple[int, int]
    test_access: Literal["none"]


class PilotRun(StrictModel):
    run: int = Field(ge=1)
    model: str
    device: Literal["cpu", "cuda"]
    tag: Literal["pilot", "pilot_repeat"]
    config: dict[str, Any] | None = None
    purpose: str | None = None


class PilotInference(StrictModel):
    eval: int
    model: str
    source_run: int
    perturbation: tuple[Literal["P1", "P2"], float, int]
    purpose: str


class PilotPlan(StrictModel):
    schema_id: Literal["pilot-plan/v1"]
    status: Literal["DRAFT", "APPROVED"]
    phase: Literal["FAZ_6B"]
    matrix_group: Literal["PIL"]
    data_scope: DataScope
    seed: int
    training_budget: int = Field(ge=1)
    inference_budget: int = Field(ge=0)
    provisional_configs_note: str
    neural_defaults: dict[str, float | int]
    runs: list[PilotRun]
    inference: list[PilotInference]
    limits: dict[str, Any]
    measurements: list[str]

    @model_validator(mode="after")
    def _consistent(self) -> PilotPlan:
        if len(self.runs) != self.training_budget or len(self.inference) != self.inference_budget:
            raise ValueError("pilot runs / inference evaluations differ from the declared budgets")
        if self.data_scope.validation_steps[1] >= 35:
            raise ValueError("the pilot may not reach the locked test period")
        for r in self.runs:
            if (r.model in ("rf", "xgb")) != (r.device == "cpu"):
                raise ValueError(f"run {r.run}: tabular models run on CPU, neural models on CUDA")
        if int(self.limits.get("retries", -1)) != 0:
            raise ValueError("pilot runs are never retried automatically")
        return self

    @property
    def plan_sha256(self) -> str:
        return config_hash(self.model_dump(mode="json"))

    def allowed_models(self) -> list[str]:
        return sorted({r.model for r in self.runs})

    def check_against(self, plan: ResearchPlan) -> list[str]:
        """Differences between this pilot plan and the matrix's PIL group (empty = consistent)."""
        jobs = sorted(
            (j.model_id, j.tag, j.fold, j.feature_set, j.seed) for j in plan.jobs if j.experiment_id == "PIL"
        )
        mine = sorted(
            (r.model, r.tag, self.data_scope.fold, self.data_scope.feature_set, self.seed) for r in self.runs
        )
        return [] if jobs == mine else [f"pilot plan {mine} differs from matrix PIL {jobs}"]


def load_pilot_plan(root: Path) -> PilotPlan:
    return PilotPlan.model_validate(
        yaml.safe_load((Path(root) / PILOT_PLAN_FILE).read_text(encoding="utf-8"))
    )
