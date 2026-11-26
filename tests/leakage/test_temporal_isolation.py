"""Infrastructure-level leakage guards (no data). Real data-level sentinels follow in Phases 2-3."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from elliptic_gnn.config.loader import load_matrix, load_protocol
from elliptic_gnn.config.schema import ExperimentSpec
from elliptic_gnn.errors import TestAccessDenied
from elliptic_gnn.infrastructure.artifacts import PredictionMetadata
from elliptic_gnn.infrastructure.test_access import assert_test_access


def test_no_fold_touches_the_test_period(repo_root: Path) -> None:
    proto = load_protocol(repo_root / "configs/protocols/research_protocol_draft.yaml")
    tp = proto.temporal_protocol()
    test_steps = set(tp.test.steps())
    for fold in tp.folds:
        assert not (set(fold.train.steps()) | set(fold.val.steps())) & test_steps
        assert max(fold.train.steps()) < min(fold.val.steps())
    assert test_steps == set(range(35, 50))


def test_matrix_contains_no_test_stage(repo_root: Path) -> None:
    matrix = load_matrix(repo_root / "configs/experiments/experiment_matrix_draft.yaml")
    assert all(spec.stage.value != "test" for spec in matrix.experiment_suite().experiments)


def test_primary_feature_sets_exclude_time_and_ids(repo_root: Path) -> None:
    proto = load_protocol(repo_root / "configs/protocols/research_protocol_draft.yaml")
    assert {"txId", "time_step"} <= set(proto.feature_sets.model_inputs_exclude)
    primary = [s for s in proto.feature_set_specs() if s.name in proto.feature_sets.primary]
    assert primary and not any(s.includes_time_step for s in primary)


def test_test_stage_spec_is_rejected_by_default() -> None:
    with pytest.raises(ValidationError, match="unauthorized test-stage"):
        ExperimentSpec.model_validate(
            {
                "experiment_id": "P9",
                "stage": "test",
                "rq": ["RQ1"],
                "model_ids": ["sage"],
                "feature_sets": ["LOCAL"],
                "folds": ["F3"],
                "seeds": [42],
                "campaign_id": "C1",
            }
        )


def test_test_predictions_need_campaign_and_scoring_needs_grant() -> None:
    with pytest.raises(ValidationError):
        PredictionMetadata(model_id="sage", seed=42, split="test", time_steps=[35], n_nodes=1)
    with pytest.raises(TestAccessDenied):
        assert_test_access(None)


def test_proxies_and_scalers_are_fold_scoped(repo_root: Path) -> None:
    proto = load_protocol(repo_root / "configs/protocols/research_protocol_draft.yaml")
    assert proto.preprocessing.feature_scaler.fit_scope.startswith("fold_train")
    assert proto.preprocessing.proxy_scaler.fit_scope.startswith("fold_train")
    assert proto.reliability_proxies.label_free is True
    forbidden = set(proto.test_lock.forbidden_before_phase9)
    assert {"scaler_fit", "proxy_scaler_fit", "threshold_selection", "model_scoring"} <= forbidden
