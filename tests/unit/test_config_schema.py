from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from elliptic_gnn.config.schema import (
    ArtifactConfig,
    EvaluationConfig,
    ExperimentSpec,
    ExperimentSuite,
    FeatureSetSpec,
    Fold,
    LoggingConfig,
    ModelConfig,
    ResearchConfig,
    SeedConfig,
    Stage,
    StepRange,
    TemporalProtocol,
    TestAccessPolicy,
)

FOLDS = [
    {"id": "F1", "train": [1, 16], "val": [17, 22], "use": ["hpo"]},
    {"id": "F2", "train": [1, 22], "val": [23, 28], "use": ["hpo"]},
    {"id": "F3", "train": [1, 28], "val": [29, 34], "use": ["hpo", "final_checkpoints"]},
]


def spec(**over: Any) -> dict[str, Any]:
    base = {
        "experiment_id": "E1-L",
        "stage": "dev",
        "rq": ["RQ1"],
        "model_ids": ["sage"],
        "feature_sets": ["LOCAL"],
        "folds": ["F3"],
        "seeds": [42],
    }
    return base | over


# ---------------------------------------------------------------- temporal
def test_step_range_from_list_and_dict() -> None:
    assert StepRange.model_validate([3, 5]).steps() == [3, 4, 5]
    assert StepRange.model_validate({"start": 1, "end": 1}).steps() == [1]


@pytest.mark.parametrize("bad", [[5, 3], [0, 3], [1, 50], [1, 2, 3], ["1", "2"], [1.5, 3]])
def test_invalid_step_ranges(bad: list[Any]) -> None:
    with pytest.raises(ValidationError):
        StepRange.model_validate(bad)


def test_fold_rejects_overlap_and_gap() -> None:
    with pytest.raises(ValidationError, match="overlap"):
        Fold.model_validate({"id": "F1", "train": [1, 20], "val": [20, 25], "use": ["hpo"]})
    with pytest.raises(ValidationError, match="no gap"):
        Fold.model_validate({"id": "F1", "train": [1, 16], "val": [18, 22], "use": ["hpo"]})
    with pytest.raises(ValidationError):
        Fold.model_validate({"id": "F1", "train": [1, 16], "val": [17, 22], "use": []})


def test_temporal_protocol_valid() -> None:
    tp = TemporalProtocol.model_validate({"test": [35, 49], "folds": FOLDS, "final_fold": "F3"})
    assert tp.fold("F2").val.end == 28
    with pytest.raises(KeyError):
        tp.fold("F9")


@pytest.mark.parametrize(
    ("folds", "final", "match"),
    [
        ([{"id": "F1", "train": [1, 30], "val": [31, 36], "use": ["hpo"]}], "F1", "overlaps the locked test"),
        ([FOLDS[0], FOLDS[0]], "F1", "duplicate fold"),
        (FOLDS, "F4", "not defined"),
    ],
)
def test_temporal_protocol_rejects(folds: list[Any], final: str, match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        TemporalProtocol.model_validate({"test": [35, 49], "folds": folds, "final_fold": final})


def test_validation_after_test_is_rejected() -> None:
    with pytest.raises(ValidationError):
        TemporalProtocol.model_validate(
            {
                "test": [20, 25],
                "folds": [{"id": "F1", "train": [1, 26], "val": [27, 30], "use": ["hpo"]}],
                "final_fold": "F1",
            }
        )


def test_validation_end_before_test_rule() -> None:
    # train before the test range but validation after it: rejected by the val-end rule
    with pytest.raises(ValidationError, match="before the test range"):
        TemporalProtocol.model_validate(
            {
                "test": [1, 2],
                "folds": [{"id": "F1", "train": [3, 5], "val": [6, 8], "use": ["hpo"]}],
                "final_fold": "F1",
            }
        )


# ---------------------------------------------------------------- features, seeds, models
def test_feature_set_registry() -> None:
    FeatureSetSpec(name="LOCAL", columns="x", count_expected=93, includes_time_step=False)
    with pytest.raises(ValidationError, match="unrecognised feature set"):
        FeatureSetSpec(name="ALL", columns="x", count_expected=1, includes_time_step=False)
    with pytest.raises(ValidationError, match="includes_time_step"):
        FeatureSetSpec(name="LOCAL", columns="x", count_expected=93, includes_time_step=True)


@pytest.mark.parametrize(
    "data",
    [
        {"selection_seed": -1, "final_seeds": [-1]},
        {"selection_seed": 2**32, "final_seeds": [2**32]},
        {"selection_seed": "42", "final_seeds": [42]},
        {"selection_seed": True, "final_seeds": [42]},
        {"selection_seed": 42, "final_seeds": [42, 42]},
        {"selection_seed": 7, "final_seeds": [42]},
        {"selection_seed": 42, "final_seeds": [42], "perturbation_base_seeds": [1, 1]},
    ],
)
def test_invalid_seeds(data: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        SeedConfig.model_validate(data)


def test_valid_seeds() -> None:
    cfg = SeedConfig(selection_seed=42, final_seeds=[42, 123], perturbation_base_seeds=[101])
    assert cfg.final_seeds == [42, 123]


def test_dataset_counts_must_add_up(repo_root: Any) -> None:
    from elliptic_gnn.config.loader import load_yaml
    from elliptic_gnn.config.schema import DatasetSpec

    data = load_yaml(repo_root / "configs/protocols/research_protocol_draft.yaml")["dataset"]
    DatasetSpec.model_validate(data)
    data["expected"]["unknown"] -= 1
    with pytest.raises(ValidationError, match="must equal nodes"):
        DatasetSpec.model_validate(data)


def test_model_config() -> None:
    ModelConfig(model_id="ra_dirsage", family="gnn", mandatory=True, hyperparameters={"hidden": 64})
    with pytest.raises(ValidationError, match="unknown model id"):
        ModelConfig(model_id="gat", family="gnn", mandatory=True)
    with pytest.raises(ValidationError, match="family"):
        ModelConfig(model_id="rf", family="gnn", mandatory=True)
    with pytest.raises(ValidationError, match="inherit its own"):
        ModelConfig(model_id="rf", family="tabular", mandatory=True, inherits_from="rf")


# ---------------------------------------------------------------- experiments
def test_experiment_spec_valid_and_unknowns_rejected() -> None:
    assert ExperimentSpec.model_validate(spec()).stage is Stage.DEV
    with pytest.raises(ValidationError, match="Extra inputs"):
        ExperimentSpec.model_validate(spec(unknown_field=1))
    with pytest.raises(ValidationError, match="unrecognised feature set"):
        ExperimentSpec.model_validate(spec(feature_sets=["EVERYTHING"]))
    with pytest.raises(ValidationError, match="duplicate entries"):
        ExperimentSpec.model_validate(spec(seeds=[42, 42]))
    with pytest.raises(ValidationError, match="Field required"):
        ExperimentSpec.model_validate({k: v for k, v in spec().items() if k != "folds"})


def test_test_stage_rejected_without_authorised_context() -> None:
    with pytest.raises(ValidationError, match="unauthorized test-stage"):
        ExperimentSpec.model_validate(spec(stage="test", campaign_id="C1"))
    with pytest.raises(ValidationError, match="unauthorized test-stage"):
        ExperimentSpec.model_validate(
            spec(stage="test", campaign_id="C1"), context={"test_stage_authorized": "yes"}
        )
    with pytest.raises(ValidationError, match="requires campaign_id"):
        ExperimentSpec.model_validate(spec(stage="test"), context={"test_stage_authorized": True})
    ok = ExperimentSpec.model_validate(
        spec(stage="test", campaign_id="C1"), context={"test_stage_authorized": True}
    )
    assert ok.stage is Stage.TEST
    with pytest.raises(ValidationError, match="only allowed for the test stage"):
        ExperimentSpec.model_validate(spec(campaign_id="C1"))


def test_duplicate_experiment_ids() -> None:
    with pytest.raises(ValidationError, match="duplicate experiment ids"):
        ExperimentSuite.model_validate({"experiments": [spec(), spec()]})
    assert (
        len(ExperimentSuite.model_validate({"experiments": [spec(), spec(experiment_id="E2")]}).experiments)
        == 2
    )


# ---------------------------------------------------------------- evaluation / project config
def eval_cfg(**over: Any) -> dict[str, Any]:
    base = {
        "primary_metric": "average_precision_stepwise",
        "seed_aggregation": "mean_over_seeds",
        "ensemble_role": "secondary",
        "bootstrap_resamples": 10000,
        "confidence_level": 0.95,
        "block_length": 3,
        "robustness_levels": [0.0, 0.1, 0.25, 0.5],
        "robustness_metrics": ["rda", "clean_ap"],
    }
    return base | over


@pytest.mark.parametrize(
    "over",
    [
        {"robustness_levels": [0.1, 0.25]},
        {"robustness_levels": [0.0, 0.5, 0.25]},
        {"robustness_levels": [0.0, 1.5]},
        {"robustness_metrics": ["rda", "made_up"]},
        {"ensemble_role": "primary"},
        {"bootstrap_resamples": 10},
    ],
)
def test_evaluation_config_rejects(over: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        EvaluationConfig.model_validate(eval_cfg(**over))


def test_evaluation_config_ok() -> None:
    assert EvaluationConfig.model_validate(eval_cfg()).robustness_levels[0] == 0.0


@pytest.mark.parametrize("bad", ["/abs/path", "../outside", "C:/x", "a\\b"])
def test_invalid_artifact_paths(bad: str) -> None:
    with pytest.raises(ValidationError):
        ArtifactConfig(root=bad)


def test_defaults_are_safe() -> None:
    policy = TestAccessPolicy()
    assert policy.default_state == "LOCKED"
    assert policy.campaigns_allowed == 1
    with pytest.raises(ValidationError):
        TestAccessPolicy(default_state="UNLOCKED")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        TestAccessPolicy(campaigns_allowed=2)  # type: ignore[arg-type]
    assert LoggingConfig().level == "INFO"


def test_research_config_rejects_unknown_and_missing(repo_root: Any) -> None:
    from elliptic_gnn.config.loader import load_yaml

    data = load_yaml(repo_root / "configs/project.yaml")
    ResearchConfig.model_validate(data)
    with pytest.raises(ValidationError, match="Extra inputs"):
        ResearchConfig.model_validate(data | {"surprise": 1})
    missing = {k: v for k, v in data.items() if k != "test_access"}
    with pytest.raises(ValidationError, match="Field required"):
        ResearchConfig.model_validate(missing)
    bad_env = data | {"environment": data["environment"] | {"cpu_fallback": "silent"}}
    with pytest.raises(ValidationError):
        ResearchConfig.model_validate(bad_env)
