"""Strict schemas for the research-protocol and experiment-matrix YAML files.

Every key of the two draft documents is modelled, and unknown keys are rejected at every level.
Sections that the Phase 1 infrastructure consumes are converted into the typed components of
:mod:`elliptic_gnn.config.schema` (temporal protocol, feature sets, seeds, evaluation, experiments).
Purely documentary leaves (e.g. free-text column descriptions) are typed as strings.
"""

from __future__ import annotations

from itertools import pairwise
from typing import Any, Literal, Self

from pydantic import Field, model_validator

from elliptic_gnn.config.schema import (
    FEATURE_SET_REGISTRY,
    MODEL_REGISTRY,
    ROBUSTNESS_METRICS,
    DatasetSpec,
    EvaluationConfig,
    ExperimentSpec,
    ExperimentSuite,
    FeatureSetName,
    FeatureSetSpec,
    Fold,
    FoldId,
    ModelId,
    SeedConfig,
    SeedValue,
    Stage,
    StepRange,
    StrictModel,
    TemporalProtocol,
)

__all__ = ["ExperimentMatrixDocument", "ProtocolDocument", "cross_validate"]

Status = Literal["DRAFT", "PENDING_APPROVAL", "FROZEN"]


# ================================================================ protocol document
class UnknownNodePolicy(StrictModel):
    in_loss: Literal[False]
    in_metrics: Literal[False]
    in_message_passing: bool
    in_proxies: bool
    pseudo_labels: Literal[False]


class TaskSection(StrictModel):
    type: Literal["supervised_binary_node_classification"]
    positive_class: Literal["illicit"]
    negative_class: Literal["licit"]
    unknown_nodes: UnknownNodePolicy
    research_direction: str
    claim_scope: list[str] = Field(min_length=1)
    excluded_claims: list[str]


class IndexRange(StrictModel):
    """Inclusive integer index range ``[start, end]`` (accepts ``[a, b]`` lists)."""

    start: int = Field(ge=0, le=200, strict=True)
    end: int = Field(ge=0, le=200, strict=True)

    @model_validator(mode="before")
    @classmethod
    def _from_list(cls, data: Any) -> Any:
        if isinstance(data, list | tuple):
            if len(data) != 2:
                raise ValueError("an index range needs exactly two elements [start, end]")
            return {"start": data[0], "end": data[1]}
        return data

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.start > self.end:
            raise ValueError("index range start > end")
        return self

    def overlaps(self, other: IndexRange) -> bool:
        return self.start <= other.end and other.start <= self.end


class FeatureSetEntry(StrictModel):
    columns: str
    count_expected: int = Field(ge=1, le=166)


class FeatureSetsSection(StrictModel):
    decision_ref: str
    model_inputs_exclude: list[str]
    primary: dict[FeatureSetName, FeatureSetEntry] = Field(min_length=1)
    secondary: dict[FeatureSetName, FeatureSetEntry] = Field(default_factory=dict)
    optional_sensitivity: dict[FeatureSetName, FeatureSetEntry] = Field(default_factory=dict)
    topology_and_robustness_primary: FeatureSetName
    proxy_source: Literal["active_feature_set"]

    @model_validator(mode="after")
    def _exclusions(self) -> Self:
        for col in ("txId", "time_step"):
            if col not in self.model_inputs_exclude:
                raise ValueError(f"{col} must be excluded from primary model inputs (D-03)")
        groups = (set(self.primary), set(self.secondary), set(self.optional_sensitivity))
        if any(a & b for i, a in enumerate(groups) for b in groups[i + 1 :]):
            raise ValueError("a feature set can be in only one of primary, secondary and optional")
        if any(FEATURE_SET_REGISTRY[n] for n in (*self.primary, *self.secondary)):
            raise ValueError("primary and secondary feature sets must not include the time step (D-03)")
        if self.topology_and_robustness_primary not in self.primary:
            raise ValueError("topology/robustness feature set must be a primary feature set")
        return self

    def all_entries(self) -> dict[str, FeatureSetEntry]:
        return {**self.primary, **self.secondary, **self.optional_sensitivity}


class TxFeatureMapping(StrictModel):
    """Provisional mapping of the TX features (L09 numbering) to CSV columns and array indices.

    Assumed layout of ``elliptic_txs_features.csv`` (no header): zero-based column 0 = txId, column 1 =
    time step (= published Feature 1), column k = published Feature k. To be verified in Phase 2.
    """

    status: Literal["provisional_unverified", "verified"]
    source: str
    verify_in: Literal["phase2"]
    published_numbering: Literal["feature_1_is_time_step"]
    published_feature_numbers: IndexRange
    csv_txid_column: int = Field(ge=0)
    csv_time_step_column: int = Field(ge=0)
    csv_column_minus_published_number: int
    zero_based_csv_columns: IndexRange
    zero_based_after_dropping_txid: IndexRange
    zero_based_after_dropping_txid_and_time: IndexRange
    count_expected: int = Field(ge=1)
    excluded_published_numbers: IndexRange
    leakage_free_claimed: Literal[False]

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        pub = self.published_feature_numbers
        if pub.end - pub.start + 1 != self.count_expected:
            raise ValueError("published feature range does not match count_expected")
        off = self.csv_column_minus_published_number
        if (self.zero_based_csv_columns.start, self.zero_based_csv_columns.end) != (
            pub.start + off,
            pub.end + off,
        ):
            raise ValueError("zero-based CSV columns inconsistent with the published numbers and offset")
        if self.csv_time_step_column != 1 + off or self.csv_txid_column != 0:
            raise ValueError("txId / time-step column positions inconsistent with the offset")
        drop1 = self.zero_based_after_dropping_txid
        drop2 = self.zero_based_after_dropping_txid_and_time
        csv = self.zero_based_csv_columns
        if (drop1.start, drop1.end) != (csv.start - 1, csv.end - 1):
            raise ValueError("indices after dropping txId must be CSV columns minus 1")
        if (drop2.start, drop2.end) != (csv.start - 2, csv.end - 2):
            raise ValueError("indices after dropping txId and time step must be CSV columns minus 2")
        if self.excluded_published_numbers.overlaps(pub):
            raise ValueError("excluded (address-aggregate) features overlap the TX features")
        return self


class FinalPolicy(StrictModel):
    decision_ref: str
    status: str
    train: StepRange
    val: StepRange
    retrain_on_1_34: Literal[False]


class Stratification(StrictModel):
    pre: StepRange
    post: StepRange
    source: str


class SplitsSection(StrictModel):
    test_steps: StepRange
    test_locked: Literal[True]
    folds: list[Fold] = Field(min_length=1)
    final_fold: FoldId
    final_policy: FinalPolicy
    secondary_stratification: Stratification


class TieRule(StrictModel):
    tolerance: float = Field(ge=0.0)
    prefer: list[str]


class ModelSelectionSection(StrictModel):
    selection_seed: SeedValue
    final_seeds: list[SeedValue] = Field(min_length=1)
    objective: str
    tie_rule: TieRule
    reuse_seed42_f3_checkpoint: bool
    hpo_feature_set: FeatureSetName
    secondary_config_policy: Literal["controlled_transfer_from_primary"]
    secondary_optimality_claimed: Literal[False]
    shared_gnn_config_list: bool
    per_architecture_selection: Literal[True]


class TestLockSection(StrictModel):
    __test__ = False

    mechanism: Literal["hmac_signed_authorization_fail_closed"]
    required_phase: Literal["phase9_final_test"]
    authorization_file: str
    audit_log: str
    campaign_registry: str
    key_location: Literal["outside_repository"]
    allowed_before_phase9: list[str]
    forbidden_before_phase9: list[str] = Field(min_length=1)
    campaigns_allowed: Literal[1]


class Scaler(StrictModel):
    type: Literal["standard"]
    fit_scope: str
    clip: bool | None = None


class UndirectedConstruction(StrictModel):
    symmetrize: bool
    deduplicate: bool
    self_loops: bool


class PreprocessingSection(StrictModel):
    feature_scaler: Scaler
    proxy_scaler: Scaler
    class_weight_scope: str
    undirected_construction: UndirectedConstruction


class ProxySection(StrictModel):
    decision_ref: str
    core: list[str] = Field(min_length=1)
    optional: list[str]
    computed_on: Literal["active_feature_set_on_active_graph"]
    cross_feature_set_proxies: Literal[False]
    label_free: Literal[True]
    static_precomputed: bool
    recompute_on_perturbation: bool
    empty_neighborhood_value: float
    cosine_eps: float = Field(gt=0.0)


class PermutationPolicy(StrictModel):
    scope: Literal["within_snapshot"]
    dimensions: Literal["joint_all_four"]
    cross_snapshot: Literal[False]
    label_conditioned: Literal[False]
    seed_derivation: str
    same_permutation_train_and_eval: Literal[True]
    same_permutation_clean_and_perturbed: Literal[True]
    perturbed_graphs: Literal["recompute_proxies_then_permute"]
    manifests: Literal["separate_hashed_manifest"]
    test_driven_selection: Literal[False]


class ShuffledProxyControl(StrictModel):
    decision_ref: str
    model: ModelId
    architecture: Literal["identical_to_ra_dirsage"]
    parameter_difference_vs_ra_dirsage: Literal[0]
    inherits_config_from: ModelId
    optimizer_policy: Literal["identical_to_ra_dirsage"]
    feature_set: FeatureSetName
    seeds: list[SeedValue] = Field(min_length=1)
    permutation: PermutationPolicy
    pure_causal_isolation_claimed: Literal[False]


class EarlyStopping(StrictModel):
    metric: str
    to_be_frozen_in: str


class TrainingSection(StrictModel):
    default_loss: str
    early_stopping: EarlyStopping
    mixed_precision: bool


class ThresholdPoint(StrictModel):
    name: str
    value: float | None = None
    target_fpr: float | None = None


class ThresholdsSection(StrictModel):
    source: str
    ensemble_source_secondary: str
    points: list[ThresholdPoint] = Field(min_length=1)
    retune_per_perturbation: Literal[False]


class RobustnessPrimary(StrictModel):
    name: Literal["RDA"]
    perturbation: Literal["P1", "P2"]


class RdaDefinition(StrictModel):
    levels: list[float] = Field(min_length=2)
    trapezoid_weights_normalised: list[float]
    normalisation: Literal["perturbation_range"]
    robustness_claim_requires: list[str]

    @model_validator(mode="after")
    def _weights_match_levels(self) -> Self:
        lv = self.levels
        if lv[0] != 0.0 or any(b <= a for a, b in pairwise(lv)):
            raise ValueError("RDA levels must start at 0.0 and be strictly increasing")
        if len(self.trapezoid_weights_normalised) != len(lv):
            raise ValueError("one trapezoid weight per level is required")
        span = lv[-1] - lv[0]
        expected = []
        for i in range(len(lv)):
            left = lv[i] - lv[i - 1] if i > 0 else 0.0
            right = lv[i + 1] - lv[i] if i < len(lv) - 1 else 0.0
            expected.append((left + right) / 2 / span)
        if any(abs(a - b) > 1e-9 for a, b in zip(expected, self.trapezoid_weights_normalised, strict=True)):
            raise ValueError(f"trapezoid weights {self.trapezoid_weights_normalised} != derived {expected}")
        return self


class MetricsSection(StrictModel):
    primary: Literal["average_precision_stepwise"]
    robustness_primary: RobustnessPrimary
    robustness_reported: list[str] = Field(min_length=1)
    rda: RdaDefinition
    not_reported: str
    secondary: list[str]
    operational: list[str]
    aggregation: list[Literal["pooled", "timestep_macro", "per_timestep"]]
    undefined_policy: Literal["nan_excluded_and_counted"]

    @model_validator(mode="after")
    def _robustness_set(self) -> Self:
        missing = set(ROBUSTNESS_METRICS) - set(self.robustness_reported)
        unknown = set(self.robustness_reported) - set(ROBUSTNESS_METRICS)
        if missing or unknown:
            raise ValueError(f"robustness metrics: missing {sorted(missing)}, unknown {sorted(unknown)}")
        return self


class BootstrapSpec(StrictModel):
    type: Literal["paired_timestep"]
    B: int = Field(ge=1000)
    ci: float = Field(gt=0.5, lt=1.0)


class SensitivitySpec(StrictModel):
    type: Literal["moving_block"]
    block_length: int = Field(ge=1)


class SeedHandling(StrictModel):
    primary: Literal["per_seed_metrics"]
    aggregation: Literal["mean_over_seeds"]
    pairing: Literal["same_step_draw_for_all_models_and_seeds"]
    seed_variability: Literal["reported_separately"]
    hierarchical_sensitivity: str
    ensemble: Literal["secondary"]


class StatisticsSection(StrictModel):
    resampling_unit: Literal["time_step"]
    bootstrap: BootstrapSpec
    sensitivity: SensitivitySpec
    seed_handling: SeedHandling
    perturbation_realization_handling: str
    multiple_comparison: Literal["holm"]
    primary_family: list[str] = Field(min_length=1)


class InferenceBenchmark(StrictModel):
    warmup: int = Field(ge=0)
    sync: bool
    repetitions: int = Field(ge=1)


class ProfilingSection(StrictModel):
    during_training: list[str]
    inference_benchmark: InferenceBenchmark
    single_model_and_ensemble_costs_separate: Literal[True]


class ProtocolDocument(StrictModel):
    status: Status
    version: str
    date: str
    frozen: bool
    supersedes: str
    task: TaskSection
    dataset: DatasetSpec
    feature_sets: FeatureSetsSection
    splits: SplitsSection
    model_selection: ModelSelectionSection
    test_lock: TestLockSection
    preprocessing: PreprocessingSection
    reliability_proxies: ProxySection
    tx_feature_mapping: TxFeatureMapping
    shuffled_proxy_control: ShuffledProxyControl
    training: TrainingSection
    thresholds: ThresholdsSection
    metrics: MetricsSection
    statistics: StatisticsSection
    profiling: ProfilingSection

    @model_validator(mode="after")
    def _consistency(self) -> Self:
        if self.frozen != (self.status == "FROZEN"):
            raise ValueError("frozen must be true exactly when status is FROZEN")
        # building the typed temporal protocol runs all split-isolation checks
        self.temporal_protocol()
        if self.model_selection.selection_seed not in self.model_selection.final_seeds:
            raise ValueError("selection seed must be a final seed")
        fs = self.feature_sets
        if self.model_selection.hpo_feature_set not in fs.primary:
            raise ValueError("HPO must run on a primary feature set")
        if (
            "TX" in fs.all_entries()
            and fs.all_entries()["TX"].count_expected != self.tx_feature_mapping.count_expected
        ):
            raise ValueError("TX count_expected differs between feature_sets and tx_feature_mapping")
        if self.shuffled_proxy_control.feature_set != fs.topology_and_robustness_primary:
            raise ValueError("the shuffled-proxy control must use the primary feature set")
        return self

    # ---------------------------------------------------------------- typed views
    def temporal_protocol(self) -> TemporalProtocol:
        return TemporalProtocol(
            test=self.splits.test_steps, folds=self.splits.folds, final_fold=self.splits.final_fold
        )

    def feature_set_specs(self) -> list[FeatureSetSpec]:
        entries = self.feature_sets.all_entries()
        return [
            FeatureSetSpec(
                name=name,
                columns=e.columns,
                count_expected=e.count_expected,
                includes_time_step=FEATURE_SET_REGISTRY[name],
            )
            for name, e in entries.items()
        ]

    def seed_config(self, perturbation_base_seeds: list[int] | None = None) -> SeedConfig:
        return SeedConfig(
            selection_seed=self.model_selection.selection_seed,
            final_seeds=self.model_selection.final_seeds,
            perturbation_base_seeds=perturbation_base_seeds or [],
        )

    def evaluation_config(self) -> EvaluationConfig:
        return EvaluationConfig(
            primary_metric=self.metrics.primary,
            seed_aggregation=self.statistics.seed_handling.aggregation,
            ensemble_role=self.statistics.seed_handling.ensemble,
            bootstrap_resamples=self.statistics.bootstrap.B,
            confidence_level=self.statistics.bootstrap.ci,
            block_length=self.statistics.sensitivity.block_length,
            robustness_levels=self.metrics.rda.levels,
            robustness_metrics=self.metrics.robustness_reported,
        )


# ================================================================ experiment matrix document
class Conventions(StrictModel):
    selection_seeds: list[SeedValue]
    final_seeds: list[SeedValue]
    folds_hpo: list[FoldId]
    final_fold: FoldId
    reuse_seed42_from_hpo: bool
    seed_handling: Literal["per_seed_primary_ensemble_secondary"]
    primary_feature_set: FeatureSetName
    secondary_config_policy: Literal["controlled_transfer_from_primary"]


class ModelsSection(StrictModel):
    mandatory: list[ModelId] = Field(min_length=1)
    optional: list[ModelId]
    tuned: list[ModelId]
    inherits_config: dict[ModelId, ModelId]

    @model_validator(mode="after")
    def _sets(self) -> Self:
        if set(self.mandatory) & set(self.optional):
            raise ValueError("a model is both mandatory and optional")
        if not set(self.tuned) <= set(self.mandatory):
            raise ValueError("tuned models must be mandatory")
        for child, parent in self.inherits_config.items():
            if child in self.tuned:
                raise ValueError(f"{child} inherits a configuration and must not be tuned")
            if parent not in self.tuned:
                raise ValueError(f"{child} inherits from {parent}, which is not tuned")
        return self


class PerturbationSpec(StrictModel):
    name: str
    levels: list[float] = Field(min_length=1)
    realizations: int = Field(ge=1)
    primary: bool = False


class PerturbationsSection(StrictModel):
    P1: PerturbationSpec
    P2: PerturbationSpec
    base_seeds: list[SeedValue] = Field(min_length=1)


class TrainKey(StrictModel):
    models: list[ModelId] = Field(min_length=1)
    feature_sets: list[FeatureSetName] = Field(min_length=1)
    folds: list[FoldId] = Field(min_length=1)
    seeds: list[SeedValue] = Field(min_length=1)
    configs: int = Field(ge=1)
    graph: str
    tag: Literal["pilot", "pilot_repeat", "hpo", "final"]

    def fits(self) -> int:
        return len(self.models) * len(self.feature_sets) * len(self.folds) * len(self.seeds) * self.configs


class ReusedCheckpoints(StrictModel):
    from_: list[str] = Field(alias="from")
    seed: SeedValue
    count: int = Field(ge=0)


class EvalFactors(StrictModel):
    models: int = Field(ge=1)
    seeds: int = Field(ge=1)
    perturbation_types: int = Field(ge=1)
    levels: int = Field(ge=1)
    realizations: int = Field(ge=1)

    def product(self) -> int:
        return self.models * self.seeds * self.perturbation_types * self.levels * self.realizations


class Group(StrictModel):
    id: str
    rq: list[str] = Field(min_length=1)
    mandatory: bool
    category: Literal[
        "pilot",
        "baseline_hpo",
        "gnn_hpo",
        "primary_main",
        "secondary_benchmark",
        "ablation",
        "shuffled_proxy_control",
        "reuse",
        "inference_only",
        "analysis",
    ]
    train_keys: list[TrainKey] = Field(default_factory=list)
    reused_checkpoints: ReusedCheckpoints | None = None
    reuses: list[str] = Field(default_factory=list)
    eval_factors: EvalFactors | None = None
    training_fits: int = Field(ge=0)
    inference_evals: int = Field(ge=0)
    pilot_artifacts_isolated: bool | None = None

    @model_validator(mode="after")
    def _arithmetic(self) -> Self:
        calc = sum(k.fits() for k in self.train_keys)
        if calc != self.training_fits:
            raise ValueError(f"{self.id}: training_fits {self.training_fits} != recomputed {calc}")
        if self.eval_factors is not None and self.eval_factors.product() != self.inference_evals:
            raise ValueError(
                f"{self.id}: inference_evals {self.inference_evals} != {self.eval_factors.product()}"
            )
        return self


class OptionalGroup(StrictModel):
    training_fits: int = Field(ge=0)
    inference_evals: int = Field(default=0, ge=0)


class Totals(StrictModel):
    pilot_training: int
    baseline_hpo: int
    gnn_hpo: int
    primary_main_training: int
    secondary_benchmark_training: int
    ablation_training: int
    shuffled_proxy_training: int
    training_runs: int
    final_eligible_checkpoints: int
    inference_only_dev: int
    inference_only_test_phase9: int
    previous_phase0_mvp_training: int
    previous_phase0r1_training: int
    previous_phase1_training: int
    previous_phase1r1_training: int | None = None
    runtime_estimate: Literal["not_available_until_phase6"]


class Phase9Evals(StrictModel):
    clean: int = Field(ge=0)
    perturbed: int = Field(ge=0)


class ExperimentMatrixDocument(StrictModel):
    status: Status
    version: str
    date: str
    frozen: bool
    supersedes: str
    conventions: Conventions
    research_questions: list[str] = Field(min_length=1)
    supporting_analyses: list[str]
    models: ModelsSection
    perturbations: PerturbationsSection
    groups: list[Group] = Field(min_length=1)
    optional_groups: dict[str, OptionalGroup]
    totals: Totals
    phase9_test_evals: Phase9Evals

    @model_validator(mode="after")
    def _consistency(self) -> Self:
        if self.frozen != (self.status == "FROZEN"):
            raise ValueError("frozen must be true exactly when status is FROZEN")
        ids = [g.id for g in self.groups] + list(self.optional_groups)
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate experiment ids: {sorted({i for i in ids if ids.count(i) > 1})}")
        mandatory = set(self.models.mandatory)
        primary_only = {"baseline_hpo", "gnn_hpo", "primary_main", "ablation", "shuffled_proxy_control"}
        for g in self.groups:
            for k in g.train_keys:
                if g.mandatory and not set(k.models) <= mandatory:
                    raise ValueError(f"{g.id}: non-mandatory model in a mandatory group")
                if g.category in primary_only and k.feature_sets != [self.conventions.primary_feature_set]:
                    raise ValueError(f"{g.id}: {g.category} groups must use only the primary feature set")
        by_cat: dict[str, int] = {}
        for g in self.groups:
            by_cat[g.category] = by_cat.get(g.category, 0) + g.training_fits
        t = self.totals
        expected = {
            "pilot": t.pilot_training,
            "baseline_hpo": t.baseline_hpo,
            "gnn_hpo": t.gnn_hpo,
            "primary_main": t.primary_main_training,
            "secondary_benchmark": t.secondary_benchmark_training,
            "ablation": t.ablation_training,
            "shuffled_proxy_control": t.shuffled_proxy_training,
        }
        for cat, value in expected.items():
            if by_cat.get(cat, 0) != value:
                raise ValueError(f"total for {cat}: {value} != recomputed {by_cat.get(cat, 0)}")
        if sum(by_cat.values()) != t.training_runs:
            raise ValueError(f"training_runs {t.training_runs} != recomputed {sum(by_cat.values())}")
        final = sum(
            len(k.models) * len(k.feature_sets) * len(k.seeds)
            for g in self.groups
            for k in g.train_keys
            if k.tag == "final"
        ) + sum(g.reused_checkpoints.count for g in self.groups if g.reused_checkpoints)
        if final != t.final_eligible_checkpoints:
            raise ValueError(
                f"final_eligible_checkpoints {t.final_eligible_checkpoints} != recomputed {final}"
            )
        dev_inf = sum(g.inference_evals for g in self.groups if g.category != "pilot")
        if dev_inf != t.inference_only_dev:
            raise ValueError(f"inference_only_dev {t.inference_only_dev} != recomputed {dev_inf}")
        p9 = self.phase9_test_evals
        if p9.clean != final or p9.clean + p9.perturbed != t.inference_only_test_phase9:
            raise ValueError("phase9 test evaluation counts are inconsistent")
        return self

    def experiment_suite(self) -> ExperimentSuite:
        """Training groups as typed :class:`ExperimentSpec` objects (development stages only)."""
        specs: list[ExperimentSpec] = []
        stage_of = {"pilot": Stage.PILOT, "pilot_repeat": Stage.PILOT, "hpo": Stage.HPO, "final": Stage.DEV}
        for g in self.groups:
            for i, k in enumerate(g.train_keys):
                specs.append(
                    ExperimentSpec(
                        experiment_id=f"{g.id}-{i}" if len(g.train_keys) > 1 else g.id,
                        stage=stage_of[k.tag],
                        rq=g.rq,
                        model_ids=k.models,
                        feature_sets=k.feature_sets,
                        folds=k.folds,
                        seeds=k.seeds,
                        graph_variant=k.graph,
                    )
                )
        return ExperimentSuite(experiments=specs)


def cross_validate(protocol: ProtocolDocument, matrix: ExperimentMatrixDocument) -> list[str]:
    """Consistency checks that span both documents. Returns a list of error messages (empty = OK)."""
    errors: list[str] = []
    fold_ids = {f.id for f in protocol.splits.folds}
    known_fs = set(protocol.feature_sets.all_entries())
    final_seeds = set(protocol.model_selection.final_seeds)
    for g in matrix.groups:
        for k in g.train_keys:
            for f in k.folds:
                if f not in fold_ids:
                    errors.append(f"{g.id}: unknown fold {f}")
            for fs in k.feature_sets:
                if fs not in known_fs:
                    errors.append(f"{g.id}: feature set {fs} not defined in the protocol")
            if k.tag == "final" and not set(k.seeds) <= final_seeds:
                errors.append(f"{g.id}: final seeds {k.seeds} are not all protocol final seeds")
    if set(matrix.conventions.final_seeds) != final_seeds:
        errors.append("matrix and protocol final seeds differ")
    if matrix.conventions.final_fold != protocol.splits.final_fold:
        errors.append("matrix and protocol final fold differ")
    if matrix.research_questions != sorted(
        set(matrix.research_questions), key=matrix.research_questions.index
    ):
        errors.append("duplicate research questions")
    sp = protocol.shuffled_proxy_control
    if sp.model not in matrix.models.mandatory:
        errors.append(f"shuffled-proxy control {sp.model} must be a mandatory model")
    if matrix.models.inherits_config.get(sp.model) != sp.inherits_config_from:
        errors.append(f"shuffled-proxy control {sp.model} must inherit from {sp.inherits_config_from}")
    primary = protocol.feature_sets.topology_and_robustness_primary
    if matrix.conventions.primary_feature_set != primary:
        errors.append(f"matrix primary feature set must be {primary}")
    hpo_fs = {fs for g in matrix.groups for k in g.train_keys if k.tag == "hpo" for fs in k.feature_sets}
    if hpo_fs and hpo_fs != {protocol.model_selection.hpo_feature_set}:
        errors.append(f"HPO feature sets {sorted(hpo_fs)} differ from the protocol HPO feature set")
    unknown_models = (set(matrix.models.mandatory) | set(matrix.models.optional)) - set(MODEL_REGISTRY)
    if unknown_models:  # pragma: no cover - ModelId validation already rejects these
        errors.append(f"unknown models {sorted(unknown_models)}")
    return errors
