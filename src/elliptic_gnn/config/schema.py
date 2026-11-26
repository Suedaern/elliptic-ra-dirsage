"""Typed, fail-closed configuration schemas.

All models forbid unknown fields and are immutable. Validation errors are raised as
:class:`pydantic.ValidationError` and wrapped into :class:`elliptic_gnn.errors.ConfigError` by the
loaders in :mod:`elliptic_gnn.config.loader`.

Two kinds of configuration exist:

* the **project configuration** (``configs/project.yaml``, :class:`ResearchConfig`): environment,
  artifact locations, logging, test-access policy and references to the protocol files;
* the **research protocol and experiment matrix** (``configs/protocols/*.yaml`` and
  ``configs/experiments/*.yaml``), validated by :mod:`elliptic_gnn.config.protocol`, from which the
  typed components below (temporal protocol, feature sets, seeds, evaluation, experiments) are built.
"""

from __future__ import annotations

from enum import StrEnum
from itertools import pairwise
from typing import Annotated, Any, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationInfo,
    model_validator,
)

from elliptic_gnn.infrastructure.paths import validate_relative_path

__all__ = [
    "FEATURE_SET_REGISTRY",
    "MODEL_REGISTRY",
    "N_TIME_STEPS",
    "ROBUSTNESS_METRICS",
    "ArtifactConfig",
    "DatasetSpec",
    "EnvironmentConfig",
    "EvaluationConfig",
    "ExperimentSpec",
    "ExperimentSuite",
    "FeatureSetSpec",
    "Fold",
    "Hex64",
    "LoggingConfig",
    "ModelConfig",
    "ProjectInfo",
    "RelPath",
    "ResearchConfig",
    "SeedConfig",
    "SeedValue",
    "Stage",
    "StepRange",
    "StrictModel",
    "TemporalProtocol",
    "TestAccessPolicy",
]

N_TIME_STEPS = 49
MAX_SEED = 2**32 - 1

#: model id -> family. Mandatory and optional ids from docs/MODEL_DESIGN.md.
MODEL_REGISTRY: dict[str, Literal["tabular", "neural", "gnn"]] = {
    "rf": "tabular",
    "xgb": "tabular",
    "lr": "tabular",
    "mlp": "neural",
    "sage": "gnn",
    "gcn": "gnn",
    "dirsage": "gnn",
    "dirsage_g": "gnn",
    "ra_dirsage": "gnn",
    "ri_dirsage_g": "gnn",
    "sp_dirsage": "gnn",
    "dirsage_uniform": "gnn",
    "ra_dirsage_disp": "gnn",
}

#: feature set name -> whether the explicit time-step column is included (D-03).
#: TX = transaction-specific features (Phase 1-R1 primary, D-37); LOCAL/FULL = secondary benchmark sets.
FEATURE_SET_REGISTRY: dict[str, bool] = {
    "TX": False,
    "LOCAL": False,
    "FULL": False,
    "LOCAL_T": True,
    "FULL_T": True,
}

ROBUSTNESS_METRICS = (
    "clean_ap",
    "ap_per_level",
    "mean_perturbed_ap",
    "worst_condition_ap",
    "absolute_degradation",
    "rda",
    "performance_corruption_curve",
)


def _rel_path(value: str) -> str:
    return validate_relative_path(value).as_posix()


def _model_id(value: str) -> str:
    if value not in MODEL_REGISTRY:
        raise ValueError(f"unknown model id {value!r}")
    return value


def _feature_set(value: str) -> str:
    if value not in FEATURE_SET_REGISTRY:
        raise ValueError(f"unrecognised feature set {value!r}; allowed: {sorted(FEATURE_SET_REGISTRY)}")
    return value


Hex64 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
SeedValue = Annotated[int, Field(ge=0, le=MAX_SEED, strict=True)]
Identifier = Annotated[str, StringConstraints(pattern=r"^[A-Za-z][A-Za-z0-9_+\-]{0,63}$")]
RelPath = Annotated[str, AfterValidator(_rel_path)]
ModelId = Annotated[str, AfterValidator(_model_id)]
FeatureSetName = Annotated[str, AfterValidator(_feature_set)]
FoldId = Annotated[str, StringConstraints(pattern=r"^F[0-9]{1,2}$")]
TimeStep = Annotated[int, Field(ge=1, le=N_TIME_STEPS, strict=True)]


class StrictModel(BaseModel):
    """Base model: unknown fields are rejected and instances are immutable."""

    model_config = ConfigDict(extra="forbid", frozen=True, validate_default=True)


class Stage(StrEnum):
    """Run stage. ``test`` is the locked Phase 9 campaign and needs explicit authorisation."""

    PILOT = "pilot"
    HPO = "hpo"
    DEV = "dev"
    TEST = "test"


# ---------------------------------------------------------------- temporal protocol
class StepRange(StrictModel):
    """Inclusive range of time steps ``[start, end]``. Accepts ``[a, b]`` lists from YAML."""

    start: TimeStep
    end: TimeStep

    @model_validator(mode="before")
    @classmethod
    def _from_list(cls, data: Any) -> Any:
        if isinstance(data, list | tuple):
            if len(data) != 2:
                raise ValueError("a step range needs exactly two elements [start, end]")
            return {"start": data[0], "end": data[1]}
        return data

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.start > self.end:
            raise ValueError(f"invalid time-step range: start {self.start} > end {self.end}")
        return self

    def overlaps(self, other: StepRange) -> bool:
        return self.start <= other.end and other.start <= self.end

    def steps(self) -> list[int]:
        return list(range(self.start, self.end + 1))


class Fold(StrictModel):
    """A rolling-origin fold: contiguous training range followed immediately by validation."""

    id: FoldId
    train: StepRange
    val: StepRange
    use: list[Literal["hpo", "final_checkpoints", "early_stopping", "thresholds"]] = Field(min_length=1)

    @model_validator(mode="after")
    def _train_then_val(self) -> Self:
        if self.train.overlaps(self.val):
            raise ValueError(f"{self.id}: training and validation ranges overlap")
        if self.train.end + 1 != self.val.start:
            raise ValueError(f"{self.id}: validation must start immediately after training (no gap)")
        return self


class TemporalProtocol(StrictModel):
    """Chronological splits. The test range is locked and may not overlap any fold."""

    n_time_steps: Literal[49] = 49
    test: StepRange
    folds: list[Fold] = Field(min_length=1)
    final_fold: FoldId

    @model_validator(mode="after")
    def _isolated(self) -> Self:
        ids = [f.id for f in self.folds]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate fold ids: {ids}")
        if self.final_fold not in ids:
            raise ValueError(f"final fold {self.final_fold} is not defined")
        for f in self.folds:
            if f.train.overlaps(self.test) or f.val.overlaps(self.test):
                raise ValueError(f"{f.id}: overlaps the locked test range")
            if f.val.end >= self.test.start:
                raise ValueError(f"{f.id}: validation must end before the test range")
        return self

    def fold(self, fold_id: str) -> Fold:
        for f in self.folds:
            if f.id == fold_id:
                return f
        raise KeyError(fold_id)


# ---------------------------------------------------------------- data, features, seeds
class FeatureSetSpec(StrictModel):
    name: FeatureSetName
    columns: str
    count_expected: int = Field(ge=1, le=166)
    includes_time_step: bool

    @model_validator(mode="after")
    def _time_flag(self) -> Self:
        if self.includes_time_step != FEATURE_SET_REGISTRY[self.name]:
            raise ValueError(f"{self.name}: includes_time_step must be {FEATURE_SET_REGISTRY[self.name]}")
        return self


class LicenseInfo(StrictModel):
    name: str
    evidence: str
    status: str
    redistribution_allowed: Literal[False]


class ExpectedCounts(StrictModel):
    nodes: int = Field(ge=1)
    edges: int = Field(ge=1)
    feature_columns: int = Field(ge=1)
    time_steps: Literal[49]
    licit: int = Field(ge=0)
    illicit: int = Field(ge=0)
    unknown: int = Field(ge=0)
    cross_time_edges: int = Field(ge=0)

    @model_validator(mode="after")
    def _sum(self) -> Self:
        if self.licit + self.illicit + self.unknown != self.nodes:
            raise ValueError("licit + illicit + unknown must equal nodes")
        return self


class DatasetSpec(StrictModel):
    name: str
    source: str
    acquisition: Literal["manual_phase2"]
    downloaded: bool
    license: LicenseInfo
    expected: ExpectedCounts
    entity_identifiers_available: str


class SeedConfig(StrictModel):
    selection_seed: SeedValue
    final_seeds: list[SeedValue] = Field(min_length=1)
    perturbation_base_seeds: list[SeedValue] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique(self) -> Self:
        for name in ("final_seeds", "perturbation_base_seeds"):
            values = getattr(self, name)
            if len(values) != len(set(values)):
                raise ValueError(f"{name} contains duplicates")
        if self.selection_seed not in self.final_seeds:
            raise ValueError("selection seed must be one of the final seeds (checkpoint reuse policy)")
        return self


# ---------------------------------------------------------------- models and experiments
class ModelConfig(StrictModel):
    """Metadata for a model configuration. Hyperparameter values are frozen in Phase 6."""

    model_id: ModelId
    family: Literal["tabular", "neural", "gnn"]
    mandatory: bool
    hyperparameters: dict[str, int | float | str | bool | None] = Field(default_factory=dict)
    inherits_from: ModelId | None = None

    @model_validator(mode="after")
    def _family(self) -> Self:
        if MODEL_REGISTRY[self.model_id] != self.family:
            raise ValueError(f"{self.model_id}: family must be {MODEL_REGISTRY[self.model_id]}")
        if self.inherits_from == self.model_id:
            raise ValueError("a model cannot inherit its own configuration")
        return self


class ExperimentSpec(StrictModel):
    """One experiment group. A ``test``-stage spec validates only inside an authorised context."""

    experiment_id: Identifier
    stage: Stage
    rq: list[str] = Field(min_length=1)
    model_ids: list[ModelId] = Field(min_length=1)
    feature_sets: list[FeatureSetName] = Field(min_length=1)
    folds: list[FoldId] = Field(min_length=1)
    seeds: list[SeedValue] = Field(min_length=1)
    graph_variant: Identifier = "clean"
    campaign_id: Identifier | None = None

    @model_validator(mode="after")
    def _test_stage_authorised(self, info: ValidationInfo) -> Self:
        for name in ("model_ids", "feature_sets", "folds", "seeds"):
            values = getattr(self, name)
            if len(values) != len(set(values)):
                raise ValueError(f"{self.experiment_id}: duplicate entries in {name}")
        context = info.context if isinstance(info.context, dict) else {}
        if self.stage is Stage.TEST:
            if context.get("test_stage_authorized") is not True:
                raise ValueError(
                    f"{self.experiment_id}: unauthorized test-stage configuration "
                    "(test-stage specs validate only inside a granted test-access context)"
                )
            if self.campaign_id is None:
                raise ValueError(f"{self.experiment_id}: test-stage spec requires campaign_id")
        elif self.campaign_id is not None:
            raise ValueError(f"{self.experiment_id}: campaign_id is only allowed for the test stage")
        return self


class ExperimentSuite(StrictModel):
    experiments: list[ExperimentSpec] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        ids = [e.experiment_id for e in self.experiments]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            raise ValueError(f"duplicate experiment ids: {duplicates}")
        return self


# ---------------------------------------------------------------- evaluation
class EvaluationConfig(StrictModel):
    primary_metric: Literal["average_precision_stepwise"]
    seed_aggregation: Literal["mean_over_seeds"]
    ensemble_role: Literal["secondary"]
    bootstrap_resamples: int = Field(ge=1000)
    confidence_level: float = Field(gt=0.5, lt=1.0)
    block_length: int = Field(ge=1)
    robustness_levels: list[float] = Field(min_length=2)
    robustness_metrics: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def _levels(self) -> Self:
        lv = self.robustness_levels
        if lv[0] != 0.0:
            raise ValueError("robustness levels must start with the clean level 0.0")
        if any(b <= a for a, b in pairwise(lv)) or lv[-1] > 1.0:
            raise ValueError("robustness levels must be strictly increasing and <= 1.0")
        unknown = set(self.robustness_metrics) - set(ROBUSTNESS_METRICS)
        if unknown:
            raise ValueError(f"unknown robustness metrics: {sorted(unknown)}")
        return self


# ---------------------------------------------------------------- project configuration
class ProjectInfo(StrictModel):
    name: Identifier
    version: Annotated[str, StringConstraints(pattern=r"^\d+\.\d+\.\d+$")]
    phase: int = Field(ge=0, le=11)


class EnvironmentConfig(StrictModel):
    python_version: Annotated[str, StringConstraints(pattern=r"^3\.12\.\d+$")]
    torch_version: str
    torch_cuda: str | None
    torch_geometric_version: str
    device_preference: Literal["cuda", "cpu"]
    #: No silent fallback: CPU is used only when explicitly configured.
    cpu_fallback: Literal["explicit_only"]


class ArtifactConfig(StrictModel):
    root: RelPath = "artifacts"
    ledger_db: RelPath = "artifacts/manifests/ledger.sqlite"
    ledger_export: RelPath = "artifacts/manifests/ledger.jsonl"


class LoggingConfig(StrictModel):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    json_log: RelPath | None = "logs/elliptic_gnn.jsonl"
    max_bytes: int = Field(default=5_000_000, ge=10_000)
    backup_count: int = Field(default=3, ge=0, le=20)


class TestAccessPolicy(StrictModel):
    __test__ = False  # not a pytest test class

    default_state: Literal["LOCKED"] = "LOCKED"
    required_phase: Literal["phase9_final_test"] = "phase9_final_test"
    campaigns_allowed: Literal[1] = 1
    authorization_file: RelPath = "artifacts/test_access/authorization.json"
    audit_log: RelPath = "artifacts/manifests/test_access_audit.jsonl"
    campaign_registry: RelPath = "artifacts/manifests/test_campaigns.json"
    key_outside_repository: Literal[True] = True


class ResearchConfig(StrictModel):
    """Top-level project configuration (``configs/project.yaml``)."""

    project: ProjectInfo
    environment: EnvironmentConfig
    artifacts: ArtifactConfig
    logging: LoggingConfig
    test_access: TestAccessPolicy
    protocol_file: RelPath
    experiment_matrix_file: RelPath
