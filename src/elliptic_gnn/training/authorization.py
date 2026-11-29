"""Training/evaluation authorisation guard (Phase 4: real-data requests are denied).

Allowed in Phase 4: synthetic unit/integration tests only. Denied: real-data fit or inference, HPO, pilot,
main experiments and final-test evaluation. The policy is a module constant that later phases change only
through a recorded decision. As with the test lock, this is an application-level control: code that bypasses
the research entry points (e.g. calling a library model directly) is not prevented, and the documentation says
so.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Literal

from elliptic_gnn.errors import EllipticGNNError
from elliptic_gnn.models.data import FoldData

__all__ = [
    "AUTHORIZED_REQUESTS",
    "TrainingNotAuthorizedError",
    "active_grant",
    "assert_authorized",
    "assert_fold_allowed",
    "assert_grant_covers",
]

Request = Literal[
    "synthetic_test",
    "adapter_validation",
    "real_fit",
    "real_inference",
    "hpo",
    "pilot",
    "main_experiment",
    "final_test",
]

#: Phase 6A policy: synthetic tests and development-artifact adapter validation (artifact loading, hashing,
#: shape and alignment checks, CPU tensors, device transfer for memory measurement). Adapter validation grants
#: no model forward,
#: backward, fit or prediction: a development FoldData is still refused by ``assert_fold_allowed``.
AUTHORIZED_REQUESTS: frozenset[str] = frozenset({"synthetic_test", "adapter_validation"})


class TrainingNotAuthorizedError(EllipticGNNError, PermissionError):
    def __init__(self, request: str, reason: str) -> None:
        super().__init__(f"{request}: {reason}")
        self.request = request


def assert_authorized(request: Request) -> None:
    if request not in AUTHORIZED_REQUESTS:
        raise TrainingNotAuthorizedError(
            request,
            "not authorised in the current phase (Phase 6A: synthetic tests and adapter validation only)",
        )


_ACTIVE_GRANT: ContextVar[Any] = ContextVar("pilot_grant", default=None)


@contextmanager
def active_grant(grant: Any) -> Iterator[None]:
    """Run a block under one job grant (Phase 6B pilot only; ``PilotGuard.authorize_job`` issues it)."""
    token = _ACTIVE_GRANT.set(grant)
    try:
        yield
    finally:
        _ACTIVE_GRANT.reset(token)


def assert_grant_covers(
    fold: str, feature_set: str, dataset_hash: str | None, graph_root: str | None
) -> None:
    """Phase 6B: development artifacts may be loaded for model use only inside a matching job grant."""
    grant = _ACTIVE_GRANT.get()
    if grant is None or not grant.allows_fold(fold, feature_set, dataset_hash, graph_root):
        raise TrainingNotAuthorizedError(
            "pilot", "no active pilot grant for this fold, feature set, dataset manifest and graph root"
        )


def assert_fold_allowed(fold: FoldData, *, inference: bool = False) -> None:
    """Every fit/predict call checks its data: non-synthetic folds need real-data authorisation.

    A development fold is accepted only inside :func:`active_grant` with a grant for exactly this fold,
    feature set, dataset manifest and graph artifact root. Adapter validation never issues such a grant.
    """
    if fold.synthetic:
        assert_authorized("synthetic_test")
        return
    grant = _ACTIVE_GRANT.get()
    if grant is not None and grant.allows_fold(
        fold.fold, fold.feature_set, fold.dataset_manifest_sha256, fold.graph_artifact_root
    ):
        if inference and grant.operation not in ("train", "inference"):
            raise TrainingNotAuthorizedError("real_inference", "grant does not cover inference")
        if not inference and grant.operation != "train":  # v1.0.5: no fit under an inference-only grant
            raise TrainingNotAuthorizedError("real_fit", "grant covers inference only; training refused")
        return
    assert_authorized("real_inference" if inference else "real_fit")
