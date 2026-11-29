"""Registry of executable campaign kinds (amendment v1.0.3; CAMPAIGN_EXECUTION_GUIDE.md,
MAIN_CAMPAIGN_EXECUTION_GUIDE.md).

A campaign kind describes, without executing anything, what one class of campaign is: the phase it belongs
to, the
plan stage and experiments it covers, its authorisation scope and schema, where job configurations come
from, which
dependencies its jobs carry, which operations it may perform and whether it has historical checkpoint reuse.
The
shared engine (``campaign_runner``: provenance, preflight, ledger, job body, process launcher, numerical
validation)
is the same for every kind; a new kind is added here with its spec builder instead of a new runner.

Only kinds with ``active=True`` can be built into executable specs. Amendment v1.0.4 registers FAZ_8
(E2-TOPO graph
construction, controlled training, E5-ROB and S-COST inference; ``operations-campaign-authorization/v1``).
FAZ 9
is registered by v1.0.5 (final test: test graph construction and inference under the single-campaign lock
and a
``final-test-campaign-authorization/v1`` record; FINAL_TEST_EXECUTION_GUIDE.md).
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["CAMPAIGN_KINDS", "CampaignKind", "spec_builders"]


@dataclass(frozen=True)
class CampaignKind:
    phase: str
    stage: str  # plan stage of the training jobs
    scope: str  # required authorisation of the plan jobs
    authorization_schema: str
    spec_builder: str  # "module:function" taking (root, campaign_id)
    config_source: str  # "hpo_candidates" | "selection_manifest"
    operations: tuple[str, ...]
    experiments: tuple[str, ...] = ()
    dependency_kinds: tuple[str, ...] = ()
    selection_campaign: str | None = None
    checkpoint_campaign: str | None = None  # campaign whose immutable checkpoint manifests the kind consumes
    reuse: bool = False
    active: bool = True


CAMPAIGN_KINDS: dict[str, CampaignKind] = {
    "FAZ_7A": CampaignKind(
        phase="FAZ_7A",
        stage="hpo",
        scope="hpo",
        authorization_schema="campaign-authorization/v2",
        spec_builder="elliptic_gnn.experiments.hpo_campaign:hpo_specs",
        config_source="hpo_candidates",
        operations=("train",),
        experiments=("HPO-B", "HPO-G"),
    ),
    "FAZ_7B": CampaignKind(
        phase="FAZ_7B",
        stage="dev",
        scope="main_experiment",
        authorization_schema="main-campaign-authorization/v1",
        spec_builder="elliptic_gnn.experiments.main_campaign:main_specs",
        config_source="selection_manifest",
        operations=(
            "train",
            "reuse_checkpoint",
            "clean_validation_inference",
            "validation_threshold_selection",
        ),
        experiments=("E1-TX", "E7-FS"),
        dependency_kinds=("selection", "hpo_checkpoint"),
        selection_campaign="FAZ7A-HPO",
        reuse=True,
    ),
    "FAZ_8": CampaignKind(
        phase="FAZ_8",
        stage="dev",
        scope="main_experiment",
        authorization_schema="operations-campaign-authorization/v1",
        spec_builder="elliptic_gnn.experiments.phase8_campaign:phase8_specs",
        config_source="selection_manifest_inheritance",
        operations=("graph_build", "train", "inference"),
        experiments=("E2-TOPO", "E4-REL", "E4-SP", "E-UNI", "E5-ROB", "S-COST"),
        dependency_kinds=("selection", "e2_topo_graphs", "checkpoint"),
        selection_campaign="FAZ7A-HPO",
        checkpoint_campaign="FAZ7B-MAIN",
    ),
    "FAZ_9": CampaignKind(
        phase="FAZ_9",
        stage="test",
        scope="final_test",
        authorization_schema="final-test-campaign-authorization/v1",
        spec_builder="elliptic_gnn.finaltest.plan:final_specs",
        config_source="final_checkpoint_manifest",
        operations=("test_graph_build", "test_inference"),
        experiments=("TEST-GRAPH", "TEST-CLEAN", "TEST-ROB"),
        dependency_kinds=("test_graph", "slot"),
        checkpoint_campaign="FAZ7B-MAIN",
    ),
}


def spec_builders() -> dict[str, str]:
    """Phase -> spec builder of every active kind."""
    return {k: v.spec_builder for k, v in CAMPAIGN_KINDS.items() if v.active}
