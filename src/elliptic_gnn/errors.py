"""Exception hierarchy for the research infrastructure.

Every error raised deliberately by this package derives from :class:`EllipticGNNError`, so callers
(and the CLI) can distinguish expected, fail-closed refusals from programming errors.
"""

from __future__ import annotations


class EllipticGNNError(Exception):
    """Base class for all deliberate errors of this package."""


class ConfigError(EllipticGNNError):
    """A configuration file is missing, unreadable or fails validation."""


class HashingError(EllipticGNNError, TypeError):
    """An object cannot be canonically serialised for hashing."""


class PathSecurityError(EllipticGNNError, ValueError):
    """A path is absolute, escapes its root, or contains forbidden segments."""


class ArtifactError(EllipticGNNError):
    """Base class for artifact-management errors."""


class ArtifactExistsError(ArtifactError, FileExistsError):
    """Refusal to overwrite an existing artifact or run directory."""


class IntegrityError(ArtifactError):
    """An artifact does not match its recorded hash or size."""


class LedgerError(EllipticGNNError):
    """Base class for experiment-ledger errors."""


class DuplicateRunError(LedgerError):
    """A run with the same identity is already active or completed."""


class LedgerTransitionError(LedgerError):
    """An illegal run-status transition was requested."""


class UnknownAttemptError(LedgerError, KeyError):
    """The requested attempt does not exist."""


class TestAccessDenied(EllipticGNNError, PermissionError):  # noqa: N818 - name used in the protocol docs
    """Access to the locked test period was refused (fail closed)."""

    __test__ = False  # not a pytest test class

    def __init__(self, reason_code: str, message: str) -> None:
        super().__init__(f"{reason_code}: {message}")
        self.reason_code = reason_code


class NotImplementedInPhaseError(EllipticGNNError, NotImplementedError):
    """A command or feature that belongs to a later, not yet authorised phase."""
