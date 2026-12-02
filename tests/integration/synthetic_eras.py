"""Synthetic freeze-record eras for multi-version tests (amendments v1.0.2 to v1.0.6).

A synthetic repository is frozen several times, once per era, with the freeze constants of that era: the
record
name, the record it supersedes directly, the amendment key of that version and the superseded records that
existed
then (a record never supersedes itself or a later one), and the research artifacts bound in that version
(v1.0.4
also binds the FAZ 7B manifests). The last era must be the current one, because child processes started by
the CLI
see the real constants.
"""

from __future__ import annotations

import pytest

import elliptic_gnn.config.freeze as fz

ALL_SUPERSEDED = dict(fz.SUPERSEDED_MANIFESTS)
ALL_BOUND_ARTIFACTS = dict(fz.BOUND_ARTIFACTS)
ORDER = [
    "protocol_freeze_v1.0.0.json",
    "protocol_freeze_v1.0.0_r2.json",
    "protocol_freeze_v1.0.1.json",
    "protocol_freeze_v1.0.2.json",
    "protocol_freeze_v1.0.3.json",
    "protocol_freeze_v1.0.4.json",
    "protocol_freeze_v1.0.5.json",
]
ERAS = {
    "1.0.1": ("protocol_freeze_v1.0.1.json", "protocol_freeze_v1.0.0_r2.json", "implementation_amendment"),
    "1.0.2": ("protocol_freeze_v1.0.2.json", "protocol_freeze_v1.0.1.json", "numerical_validation_amendment"),
    "1.0.3": ("protocol_freeze_v1.0.3.json", "protocol_freeze_v1.0.2.json", "main_campaign_amendment"),
    "1.0.4": ("protocol_freeze_v1.0.4.json", "protocol_freeze_v1.0.3.json", "phase8_amendment"),
    "1.0.5": ("protocol_freeze_v1.0.5.json", "protocol_freeze_v1.0.4.json", "final_test_amendment"),
    "1.0.6": ("protocol_freeze_v1.0.6.json", "protocol_freeze_v1.0.5.json", "final_analysis_amendment"),
}
assert fz.FREEZE_MANIFEST.name == ERAS["1.0.6"][0], "the last synthetic era must be the current version"
#: Research artifacts bound per version (v1.0.4 binds the FAZ 7B manifests; v1.0.5 also the final test plan).
FINAL_KEYS = ("final_checkpoint_manifest", "final_test_plan")
#: v1.0.6 additionally binds the final test outputs and the FAZ 10 analysis plan.
ANALYSIS_KEYS = (
    "final_metric_manifest",
    "final_prediction_manifest",
    "faz10_analysis_input_manifest",
    "final_analysis_plan",
)


def era(monkeypatch: pytest.MonkeyPatch, version: str) -> None:
    name, previous, key = ERAS[version]
    keep = ORDER[: ORDER.index(previous) + 1]
    monkeypatch.setattr(fz, "FREEZE_MANIFEST", fz.FREEZE_DIR / name)
    monkeypatch.setattr(fz, "PROTOCOL_VERSION", version)
    monkeypatch.setattr(fz, "PREVIOUS_MANIFEST", previous)
    monkeypatch.setattr(fz, "CURRENT_AMENDMENT_KEY", key)
    monkeypatch.setattr(fz, "SUPERSEDED_MANIFESTS", {k: v for k, v in ALL_SUPERSEDED.items() if k in keep})
    if version >= "1.0.6":
        bound = ALL_BOUND_ARTIFACTS
    elif version >= "1.0.5":
        bound = {k: v for k, v in ALL_BOUND_ARTIFACTS.items() if k not in ANALYSIS_KEYS}
    elif version >= "1.0.4":
        bound = {k: v for k, v in ALL_BOUND_ARTIFACTS.items() if k not in FINAL_KEYS + ANALYSIS_KEYS}
    else:
        bound = {"hpo_selection_manifest": ALL_BOUND_ARTIFACTS["hpo_selection_manifest"]}
    monkeypatch.setattr(fz, "BOUND_ARTIFACTS", bound)
