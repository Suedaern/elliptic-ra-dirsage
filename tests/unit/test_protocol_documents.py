"""Typed validation of the real protocol/matrix drafts and of in-memory mutations of them."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from elliptic_gnn.config.loader import load_matrix, load_protocol, load_yaml
from elliptic_gnn.config.protocol import ExperimentMatrixDocument, ProtocolDocument, cross_validate

PROTO = Path("configs/protocols/research_protocol_draft.yaml")
MATRIX = Path("configs/experiments/experiment_matrix_draft.yaml")


@pytest.fixture
def proto_data(repo_root: Path) -> dict[str, Any]:
    return load_yaml(repo_root / PROTO)


@pytest.fixture
def matrix_data(repo_root: Path) -> dict[str, Any]:
    return load_yaml(repo_root / MATRIX)


def test_real_documents_validate(repo_root: Path) -> None:
    proto = load_protocol(repo_root / PROTO)
    matrix = load_matrix(repo_root / MATRIX)
    assert cross_validate(proto, matrix) == []
    assert proto.frozen is False
    assert matrix.totals.training_runs == 265  # Phase 6A: D-69 (+5 uniform-fusion runs)
    assert matrix.totals.final_eligible_checkpoints == 130
    tp = proto.temporal_protocol()
    assert tp.test.start == 35
    assert {f.name for f in proto.feature_set_specs()} == {"TX", "LOCAL", "FULL", "LOCAL_T", "FULL_T"}
    assert proto.seed_config([101, 202, 303]).perturbation_base_seeds == [101, 202, 303]
    ev = proto.evaluation_config()
    assert ev.seed_aggregation == "mean_over_seeds"
    assert ev.ensemble_role == "secondary"
    suite = matrix.experiment_suite()
    assert len({e.experiment_id for e in suite.experiments}) == len(suite.experiments)


def mutate(data: dict[str, Any], path: list[Any], value: Any) -> dict[str, Any]:
    out = copy.deepcopy(data)
    node = out
    for key in path[:-1]:
        node = node[key]
    if value is DELETE:
        del node[path[-1]]
    else:
        node[path[-1]] = value
    return out


DELETE = object()


@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        (["unexpected_section"], {}, "Extra inputs"),
        (["splits", "folds", 2, "val"], [29, 36], "overlaps the locked test"),
        (["splits", "folds", 0, "val"], [16, 22], "overlap"),
        (["splits", "test_locked"], False, "Input should be True"),
        (["feature_sets", "model_inputs_exclude"], ["txId"], "time_step must be excluded"),
        (["feature_sets", "primary", "LOCAL_T"], {"columns": "x", "count_expected": 94}, "only one of"),
        (["model_selection", "selection_seed"], 7, "selection seed"),
        (["metrics", "rda", "trapezoid_weights_normalised"], [0.25, 0.25, 0.25, 0.25], "trapezoid weights"),
        (["metrics", "robustness_reported"], ["rda"], "robustness metrics"),
        (["statistics", "seed_handling", "primary"], "probability_average_ensemble", "Input should be"),
        (["test_lock", "campaigns_allowed"], 2, "Input should be 1"),
        (["frozen"], True, "frozen must be true exactly"),
        (["splits", "final_policy", "retrain_on_1_34"], True, "Input should be False"),
        (["dataset", "license", "redistribution_allowed"], True, "Input should be False"),
        (["task", "unknown_nodes", "in_loss"], True, "Input should be False"),
        (["splits", "folds"], DELETE, "Field required"),
    ],
)
def test_protocol_mutations_rejected(
    proto_data: dict[str, Any], path: list[Any], value: Any, match: str
) -> None:
    with pytest.raises(ValidationError, match=match):
        ProtocolDocument.model_validate(mutate(proto_data, path, value))


def test_primary_feature_set_with_time_rejected(proto_data: dict[str, Any]) -> None:
    bad = copy.deepcopy(proto_data)
    entry = bad["feature_sets"]["optional_sensitivity"].pop("LOCAL_T")
    bad["feature_sets"]["primary"]["LOCAL_T"] = entry
    with pytest.raises(ValidationError, match="must not include the time step"):
        ProtocolDocument.model_validate(bad)
    bad = mutate(proto_data, ["feature_sets", "topology_and_robustness_primary"], "LOCAL_T")
    with pytest.raises(ValidationError, match="must be a primary feature set"):
        ProtocolDocument.model_validate(bad)


def test_rda_levels_must_be_increasing(proto_data: dict[str, Any]) -> None:
    bad = mutate(proto_data, ["metrics", "rda", "levels"], [0.0, 0.5, 0.25, 0.75])
    with pytest.raises(ValidationError, match="strictly increasing"):
        ProtocolDocument.model_validate(bad)
    bad = mutate(proto_data, ["metrics", "rda", "trapezoid_weights_normalised"], [0.5, 0.5])
    with pytest.raises(ValidationError, match="one trapezoid weight"):
        ProtocolDocument.model_validate(bad)


def group_index(matrix_data: dict[str, Any], gid: str) -> int:
    return next(i for i, g in enumerate(matrix_data["groups"]) if g["id"] == gid)


def test_matrix_mutations_rejected(matrix_data: dict[str, Any]) -> None:
    e4 = group_index(matrix_data, "E4-REL")
    cases = [
        (mutate(matrix_data, ["groups", e4, "training_fits"], 6), "training_fits"),
        (mutate(matrix_data, ["totals", "training_runs"], 225), "training_runs"),
        (mutate(matrix_data, ["totals", "final_eligible_checkpoints"], 85), "final_eligible_checkpoints"),
        (mutate(matrix_data, ["totals", "inference_only_dev"], 1), "inference_only_dev"),
        (mutate(matrix_data, ["totals", "ablation_training"], 25), "ablation"),  # 20 is correct since D-69
        (mutate(matrix_data, ["phase9_test_evals", "clean"], 85), "phase9"),
        (
            mutate(matrix_data, ["optional_groups", "E4-REL"], {"training_fits": 0}),
            "duplicate experiment ids",
        ),
        (mutate(matrix_data, ["models", "optional"], ["lr", "sage"]), "both mandatory and optional"),
        (mutate(matrix_data, ["models", "tuned"], ["rf", "lr"]), "tuned models must be mandatory"),
        (
            mutate(matrix_data, ["models", "inherits_config"], {"ri_dirsage_g": "mlp", "mlp": "rf"}),
            "inherits",
        ),
        (mutate(matrix_data, ["models", "inherits_config"], {"ri_dirsage_g": "ri_dirsage_g"}), "not tuned"),
        (mutate(matrix_data, ["groups", e4, "train_keys", 0, "models"], ["gcn"]), "non-mandatory model"),
        (mutate(matrix_data, ["groups", e4, "train_keys", 0, "feature_sets"], ["ALL"]), "unrecognised"),
        (mutate(matrix_data, ["frozen"], True), "frozen must be true exactly"),
    ]
    rob = group_index(matrix_data, "E5-ROB")
    cases.append((mutate(matrix_data, ["groups", rob, "inference_evals"], 449), "inference_evals"))
    for data, match in cases:
        with pytest.raises(ValidationError, match=match):
            ExperimentMatrixDocument.model_validate(data)


def test_cross_validation_errors(
    repo_root: Path, matrix_data: dict[str, Any], proto_data: dict[str, Any]
) -> None:
    proto = ProtocolDocument.model_validate(proto_data)
    m = copy.deepcopy(matrix_data)
    e1 = group_index(m, "E7-FS")
    m["groups"][e1]["train_keys"][0]["seeds"] = [42, 123, 2026, 3407, 9999]
    m["groups"][e1]["train_keys"][0]["folds"] = ["F7"]
    m["conventions"]["final_fold"] = "F2"
    m["conventions"]["final_seeds"] = [42]
    m["research_questions"] = ["RQ1", "RQ1"]
    m["models"]["inherits_config"] = {"ri_dirsage_g": "ra_dirsage", "sp_dirsage": "dirsage_g"}
    errors = cross_validate(proto, ExperimentMatrixDocument.model_validate(m))
    joined = " | ".join(errors)
    for expected in (
        "unknown fold F7",
        "final seeds",
        "final fold differ",
        "final seeds differ",
        "duplicate research questions",
        "must inherit from ra_dirsage",
    ):
        assert expected in joined, joined


def test_cross_validation_feature_set_and_pm(matrix_data: dict[str, Any], proto_data: dict[str, Any]) -> None:
    p = copy.deepcopy(proto_data)
    del p["feature_sets"]["optional_sensitivity"]["FULL_T"]
    m = copy.deepcopy(matrix_data)
    m["groups"][group_index(m, "E7-FS")]["train_keys"][0]["feature_sets"] = ["LOCAL", "FULL_T"]
    m["models"]["mandatory"] = [x for x in m["models"]["mandatory"] if x != "sp_dirsage"]
    m["models"]["optional"] = [*m["models"]["optional"], "sp_dirsage"]
    m["groups"] = [g for g in m["groups"] if g["id"] != "E4-SP"]
    pil = m["groups"][group_index(m, "PIL")]
    pil["train_keys"][0]["models"] = [x for x in pil["train_keys"][0]["models"] if x != "sp_dirsage"]
    pil["train_keys"][1]["models"] = ["ra_dirsage", "sage"]
    m["totals"]["shuffled_proxy_training"] = 0
    m["totals"]["training_runs"] = 260  # 265 - 5 (Phase 6A totals, D-69)
    m["totals"]["final_eligible_checkpoints"] = 125
    m["phase9_test_evals"]["clean"] = 125
    m["totals"]["inference_only_test_phase9"] = 665
    m["conventions"]["primary_feature_set"] = "LOCAL"
    primary_only = {"baseline_hpo", "gnn_hpo", "primary_main", "ablation", "shuffled_proxy_control"}
    for g in m["groups"]:
        if g["category"] in primary_only:
            for k in g["train_keys"]:
                k["feature_sets"] = ["LOCAL"]
    errors = cross_validate(ProtocolDocument.model_validate(p), ExperimentMatrixDocument.model_validate(m))
    joined = " | ".join(errors)
    assert "FULL_T not defined" in joined
    assert "must be a mandatory model" in joined
    assert "matrix primary feature set must be TX" in joined
    assert "HPO feature sets" in joined
