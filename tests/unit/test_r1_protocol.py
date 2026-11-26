"""Phase 1-R1: TX-primary configuration fields, SP-DirSAGE policy, RDA arithmetic and M1 equivalence.

All tests use synthetic data or in-memory mutations of the draft YAML files. No dataset is read.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from elliptic_gnn.config.loader import load_yaml
from elliptic_gnn.config.protocol import ExperimentMatrixDocument, ProtocolDocument, TxFeatureMapping
from elliptic_gnn.config.schema import FEATURE_SET_REGISTRY, MODEL_REGISTRY, FeatureSetSpec

PROTO = Path("configs/protocols/research_protocol_draft.yaml")
MATRIX = Path("configs/experiments/experiment_matrix_draft.yaml")


@pytest.fixture
def proto(repo_root: Path) -> dict[str, Any]:
    return load_yaml(repo_root / PROTO)


@pytest.fixture
def matrix(repo_root: Path) -> dict[str, Any]:
    return load_yaml(repo_root / MATRIX)


def with_change(data: dict[str, Any], path: list[Any], value: Any) -> dict[str, Any]:
    out = copy.deepcopy(data)
    node = out
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return out


# ---------------------------------------------------------------- TX feature set
def test_tx_registered_and_primary(proto: dict[str, Any]) -> None:
    assert FEATURE_SET_REGISTRY["TX"] is False
    assert "sp_dirsage" in MODEL_REGISTRY and "dirsage_g_pm" not in MODEL_REGISTRY
    doc = ProtocolDocument.model_validate(proto)
    assert list(doc.feature_sets.primary) == ["TX"]
    assert set(doc.feature_sets.secondary) == {"LOCAL", "FULL"}
    assert doc.feature_sets.topology_and_robustness_primary == "TX"
    assert doc.model_selection.hpo_feature_set == "TX"
    tx = next(s for s in doc.feature_set_specs() if s.name == "TX")
    assert tx.count_expected == 21 and tx.includes_time_step is False
    with pytest.raises(ValidationError, match="includes_time_step"):
        FeatureSetSpec(name="TX", columns="x", count_expected=21, includes_time_step=True)


@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        (["feature_sets", "secondary", "LOCAL_T"], {"columns": "x", "count_expected": 94}, "only one of"),
        (["feature_sets", "proxy_source"], "union_of_feature_sets", "Input should be 'active_feature_set'"),
        (["feature_sets", "topology_and_robustness_primary"], "LOCAL", "must be a primary feature set"),
        (["model_selection", "hpo_feature_set"], "LOCAL", "primary feature set"),
        (["model_selection", "secondary_optimality_claimed"], True, "Input should be False"),
        (["model_selection", "secondary_config_policy"], "separate_tuning", "Input should be"),
        (["reliability_proxies", "cross_feature_set_proxies"], True, "Input should be False"),
        (["reliability_proxies", "computed_on"], "full_feature_set", "Input should be"),
        (["feature_sets", "primary", "TX", "count_expected"], 20, "TX count_expected differs"),
    ],
)
def test_tx_policy_rejections(proto: dict[str, Any], path: list[Any], value: Any, match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        ProtocolDocument.model_validate(with_change(proto, path, value))


def test_secondary_set_with_time_rejected(proto: dict[str, Any]) -> None:
    bad = copy.deepcopy(proto)
    bad["feature_sets"]["secondary"]["LOCAL_T"] = bad["feature_sets"]["optional_sensitivity"].pop("LOCAL_T")
    with pytest.raises(ValidationError, match="must not include the time step"):
        ProtocolDocument.model_validate(bad)


# ---------------------------------------------------------------- TX index mapping
def test_tx_mapping_documents_every_index_space(proto: dict[str, Any]) -> None:
    m = TxFeatureMapping.model_validate(proto["tx_feature_mapping"])
    assert m.status == "verified"  # verified in Phase 2 (D-47)
    assert (m.published_feature_numbers.start, m.published_feature_numbers.end) == (2, 22)
    assert (m.zero_based_csv_columns.start, m.zero_based_csv_columns.end) == (2, 22)
    assert (m.zero_based_after_dropping_txid.start, m.zero_based_after_dropping_txid.end) == (1, 21)
    assert (
        m.zero_based_after_dropping_txid_and_time.start,
        m.zero_based_after_dropping_txid_and_time.end,
    ) == (0, 20)
    assert m.csv_txid_column == 0 and m.csv_time_step_column == 1


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("count_expected", 22, "does not match count_expected"),
        ("zero_based_csv_columns", [3, 23], "inconsistent with the published numbers"),
        ("csv_time_step_column", 2, "column positions inconsistent"),
        ("csv_txid_column", 1, "column positions inconsistent"),
        ("zero_based_after_dropping_txid", [2, 22], "minus 1"),
        ("zero_based_after_dropping_txid_and_time", [1, 21], "minus 2"),
        ("excluded_published_numbers", [20, 94], "overlap the TX features"),
        ("leakage_free_claimed", True, "Input should be False"),
        ("status", "assumed_correct", "Input should be"),
        ("published_feature_numbers", [22, 2], "start > end"),
        ("published_feature_numbers", [2, 3, 4], "exactly two elements"),
        ("verify_in", "never", "Input should be 'phase2'"),
    ],
)
def test_tx_mapping_rejections(proto: dict[str, Any], key: str, value: Any, match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        TxFeatureMapping.model_validate(proto["tx_feature_mapping"] | {key: value})


def test_tx_mapping_offset_variant_is_consistent(proto: dict[str, Any]) -> None:
    """If Phase 2 finds the CSV shifted by one column, a consistent corrected mapping still validates."""
    shifted = proto["tx_feature_mapping"] | {
        "csv_column_minus_published_number": 1,
        "csv_time_step_column": 2,
        "zero_based_csv_columns": [3, 23],
        "zero_based_after_dropping_txid": [2, 22],
        "zero_based_after_dropping_txid_and_time": [1, 21],
    }
    TxFeatureMapping.model_validate(shifted)


# ---------------------------------------------------------------- SP-DirSAGE policy
@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        (["shuffled_proxy_control", "permutation", "cross_snapshot"], True, "Input should be False"),
        (["shuffled_proxy_control", "permutation", "label_conditioned"], True, "Input should be False"),
        (
            ["shuffled_proxy_control", "permutation", "dimensions"],
            "independent_per_dimension",
            "joint_all_four",
        ),
        (["shuffled_proxy_control", "permutation", "scope"], "global", "within_snapshot"),
        (["shuffled_proxy_control", "permutation", "perturbed_graphs"], "permute_clean_proxies", "recompute"),
        (["shuffled_proxy_control", "permutation", "test_driven_selection"], True, "Input should be False"),
        (
            ["shuffled_proxy_control", "permutation", "same_permutation_clean_and_perturbed"],
            False,
            "Input should be True",
        ),
        (["shuffled_proxy_control", "parameter_difference_vs_ra_dirsage"], 12, "Input should be 0"),
        (["shuffled_proxy_control", "architecture"], "widened_dirsage_g", "identical_to_ra_dirsage"),
        (["shuffled_proxy_control", "pure_causal_isolation_claimed"], True, "Input should be False"),
        (["shuffled_proxy_control", "feature_set"], "LOCAL", "must use the primary feature set"),
        (["shuffled_proxy_control", "model"], "dirsage_g_pm", "unknown model id"),
    ],
)
def test_sp_policy_rejections(proto: dict[str, Any], path: list[Any], value: Any, match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        ProtocolDocument.model_validate(with_change(proto, path, value))


def test_primary_family_has_eight_contrasts(proto: dict[str, Any]) -> None:
    doc = ProtocolDocument.model_validate(proto)
    assert doc.statistics.primary_family == [f"PF{i}" for i in range(1, 9)]


# ---------------------------------------------------------------- matrix: TX-only primary groups, budget
def test_matrix_budget_categories(matrix: dict[str, Any]) -> None:
    doc = ExperimentMatrixDocument.model_validate(matrix)
    t = doc.totals
    assert (t.pilot_training, t.baseline_hpo, t.gnn_hpo) == (10, 60, 72)
    assert (t.primary_main_training, t.secondary_benchmark_training) == (28, 70)
    # Phase 6A (D-69): +5 uniform-fusion runs (ablation), +5 final checkpoints and clean test evaluations
    assert (t.ablation_training, t.shuffled_proxy_training, t.training_runs) == (20, 5, 265)
    assert 250 <= t.training_runs <= 300
    assert (t.final_eligible_checkpoints, t.inference_only_dev, t.inference_only_test_phase9) == (
        130,
        549,
        670,
    )
    assert doc.research_questions == ["RQ1", "RQ2", "RQ3", "RQ4", "RQ5", "RQ6"]


@pytest.mark.parametrize("gid", ["HPO-B", "HPO-G", "E1-TX", "E2-TOPO", "E4-REL", "E4-SP"])
def test_primary_groups_reject_secondary_feature_sets(matrix: dict[str, Any], gid: str) -> None:
    bad = copy.deepcopy(matrix)
    g = next(g for g in bad["groups"] if g["id"] == gid)
    g["train_keys"][0]["feature_sets"] = ["LOCAL"]
    with pytest.raises(ValidationError, match="only the primary feature set"):
        ExperimentMatrixDocument.model_validate(bad)


def test_secondary_totals_mismatch(matrix: dict[str, Any]) -> None:
    for key, value in (
        ("secondary_benchmark_training", 35),
        ("shuffled_proxy_training", 0),
        ("primary_main_training", 35),
    ):
        with pytest.raises(ValidationError, match="total for"):
            ExperimentMatrixDocument.model_validate(with_change(matrix, ["totals", key], value))


def test_secondary_scope_is_narrow(matrix: dict[str, Any]) -> None:
    doc = ExperimentMatrixDocument.model_validate(matrix)
    secondary = [g for g in doc.groups if g.category == "secondary_benchmark"]
    assert [g.id for g in secondary] == ["E7-FS"]
    models = {m for g in secondary for k in g.train_keys for m in k.models}
    assert not models & {"ri_dirsage_g", "sp_dirsage"}
    assert all(k.tag == "final" for g in secondary for k in g.train_keys)


# ---------------------------------------------------------------- RDA arithmetic (D-30)
LEVELS = np.array([0.0, 0.10, 0.25, 0.50])
WEIGHTS = np.array([0.10, 0.25, 0.40, 0.25])


def rda_simplified(ap: np.ndarray) -> float:
    d = ap[0] - ap
    return float(0.25 * d[1] + 0.40 * d[2] + 0.25 * d[3])


def test_rda_forms_agree_with_trapezoid() -> None:
    rng = np.random.default_rng(0)
    for _ in range(200):
        ap = rng.uniform(0.05, 0.95, size=4)
        delta = ap[0] - ap
        integral = float(np.trapezoid(delta, LEVELS) / 0.5)
        assert integral == pytest.approx(rda_simplified(ap), abs=1e-12)
        assert integral == pytest.approx(float(ap[0] - WEIGHTS @ ap), abs=1e-12)
    assert WEIGHTS.sum() == pytest.approx(1.0)
    assert WEIGHTS[1:].sum() == pytest.approx(0.90)


def test_rda_known_values_and_sign() -> None:
    assert rda_simplified(np.array([0.8, 0.7, 0.6, 0.5])) == pytest.approx(0.025 + 0.08 + 0.075)
    assert rda_simplified(np.array([0.5, 0.6, 0.6, 0.6])) < 0  # perturbation helped: negative RDA
    assert rda_simplified(np.array([0.4, 0.4, 0.4, 0.4])) == 0.0


def test_low_clean_ap_can_give_low_rda() -> None:
    """Documents why a lower RDA alone is not evidence of superiority (interpretation rule)."""
    strong = np.array([0.80, 0.75, 0.70, 0.65])
    weak = np.array([0.30, 0.30, 0.29, 0.29])
    assert rda_simplified(weak) < rda_simplified(strong)
    assert weak[1:].mean() < strong[1:].mean()  # but its mean perturbed AP is far lower


# ---------------------------------------------------------------- M1: global z-score then fold z-score
def zscore(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    mu, sd = ref.mean(axis=0), ref.std(axis=0)
    out = np.zeros_like(x, dtype=float)
    ok = sd > 0
    out[:, ok] = (x[:, ok] - mu[ok]) / sd[ok]  # constant features (sd = 0) map to 0 explicitly
    return out


@pytest.fixture
def raw() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    x = np.column_stack(
        [rng.lognormal(0, 1, 500), rng.normal(5, 3, 500), rng.integers(0, 50, 500).astype(float)]
    )
    train = np.arange(500) < 300  # "fold-train" rows
    return x, train


def test_global_then_fold_equals_direct_fold(raw: tuple[np.ndarray, np.ndarray]) -> None:
    x, train = raw
    released = zscore(x, x)  # dataset-wide z-score (M1)
    via_release = zscore(released, released[train])
    direct = zscore(x, x[train])
    np.testing.assert_allclose(via_release, direct, atol=1e-10)


def test_any_positive_affine_release_cancels(raw: tuple[np.ndarray, np.ndarray]) -> None:
    x, train = raw
    released = 7.5 * x - 3.0
    np.testing.assert_allclose(zscore(released, released[train]), zscore(x, x[train]), atol=1e-10)
    flipped = -2.0 * x + 1.0  # a < 0: only the sign flips
    np.testing.assert_allclose(zscore(flipped, flipped[train]), -zscore(x, x[train]), atol=1e-10)


def test_equivalence_breaks_with_clipping_or_rounding(raw: tuple[np.ndarray, np.ndarray]) -> None:
    x, train = raw
    direct = zscore(x, x[train])
    clipped = np.clip(zscore(x, x), -1.0, 1.0)  # violates A2
    assert not np.allclose(zscore(clipped, clipped[train]), direct, atol=1e-6)
    rounded = np.round(zscore(x, x), 0)  # violates A3
    assert not np.allclose(zscore(rounded, rounded[train]), direct, atol=1e-6)


def test_constant_training_feature_handled_explicitly() -> None:
    x = np.column_stack([np.r_[np.ones(10), np.arange(5.0)], np.arange(15.0)])
    train = np.arange(15) < 10  # feature 0 is constant in the training fold
    out = zscore(x, x[train])
    assert np.all(out[:, 0] == 0.0)
    assert np.isfinite(out).all()


def test_index_range_accepts_mapping_form() -> None:
    from elliptic_gnn.config.protocol import IndexRange

    r = IndexRange.model_validate({"start": 0, "end": 20})
    assert (r.start, r.end) == (0, 20)
    assert not r.overlaps(IndexRange.model_validate([21, 92]))
