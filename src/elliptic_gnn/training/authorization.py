"""Training/evaluation authorisation guard (Phase 4: real-data requests are denied).

Allowed in Phase 4: synthetic unit/integration tests only. Denied: real-data fit or inference, HPO, pilot,
main
experiments and final-test evaluation. The policy is a module constant that later phases change only through a
recorded decision. As with the test lock, this is an application-level control: code that bypasses the
research
entry points (e.g. calling a library model directly) is not prevented, and the documentation says so.
"""

from __future__ import annotations

from typing import Literal

from elliptic_gnn.errors import EllipticGNNError
from elliptic_gnn.models.data import FoldData

__all__ = ["AUTHORIZED_REQUESTS", "TrainingNotAuthorizedError", "assert_authorized", "assert_fold_allowed"]

Request = Literal[
    "synthetic_test", "real_fit", "real_inference", "hpo", "pilot", "main_experiment", "final_test"
]

#: Phase 4 policy: only synthetic tests are authorised.
AUTHORIZED_REQUESTS: frozenset[str] = frozenset({"synthetic_test"})


class TrainingNotAuthorizedError(EllipticGNNError, PermissionError):
    def __init__(self, request: str, reason: str) -> None:
        super().__init__(f"{request}: {reason}")
        self.request = request


def assert_authorized(request: Request) -> None:
    if request not in AUTHORIZED_REQUESTS:
        raise TrainingNotAuthorizedError(
            request, "not authorised in the current phase (Phase 4: synthetic tests only)"
        )


def assert_fold_allowed(fold: FoldData, *, inference: bool = False) -> None:
    """Every fit/predict call checks its data: non-synthetic folds need real-data authorisation."""
    if fold.synthetic:
        assert_authorized("synthetic_test")
        return
    assert_authorized("real_inference" if inference else "real_fit")
