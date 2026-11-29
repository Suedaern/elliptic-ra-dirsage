"""Locked-test access guard (application-level research-discipline control).

What it is
----------
A fail-closed check that every code path reading the locked test period (steps 35-49) must pass in
Phase 9. The default state is ``LOCKED``. A :class:`TestAccessGrant` is issued only if **all** of the
following hold:

1. the requested phase is the approved phase (``phase9_final_test``);
2. a signed authorisation file exists and parses;
3. its HMAC-SHA256 signature verifies with a key file that lives **outside** the repository;
4. the authorisation has not expired and carries the required explicit statement;
5. the SHA-256 of the frozen experiment manifest equals the authorised hash;
6. the manifest's frozen configuration hashes equal the authorised set, and every requested
   configuration hash is in that set;
7. the campaign has not been executed before and the campaign limit (1) is not exhausted.

Lock lifecycle (amendment v1.0.5; FINAL_TEST_LOCK_LIFECYCLE.md): the first grant **opens** the single campaign
(registry state ``OPEN``, campaign identity and manifest hash immutable). Further processes of the same
campaign obtain
process grants with ``mode="continue"``: the signed authorisation is verified again and must name the open
campaign and
the same manifest; nothing is added to the registry. :meth:`TestAccessGuard.close_campaign` closes the
campaign
permanently (``CLOSED``); a closed or consumed campaign can never be continued and no second campaign can
open.

An environment variable or a CLI flag alone can never unlock the test period: a valid signature
over the exact manifest hash and configuration hashes is required. Every request, granted or
denied, is appended to an audit log (never including the key or the signature).

What it is not
--------------
It is **not** a security boundary. Anyone with file-system access can read the test data directly
or edit this code. The guard makes accidental or undisciplined test access impossible through the
project's own code paths and leaves an audit trail; it does not defend against a determined user.
Real dataset integration and test isolation are verified in Phases 2-3.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, ValidationError

from elliptic_gnn.config.hashing import canonical_json
from elliptic_gnn.config.schema import Hex64, Identifier, StrictModel
from elliptic_gnn.errors import TestAccessDenied
from elliptic_gnn.infrastructure.atomic import atomic_write_json

__all__ = [
    "AUTHORIZATION_STATEMENT",
    "REQUIRED_PHASE",
    "AccessRequest",
    "TestAccessAuthorization",
    "TestAccessGrant",
    "TestAccessGuard",
    "assert_test_access",
    "generate_key_file",
    "load_key",
    "sign_authorization",
]

REQUIRED_PHASE = "phase9_final_test"
AUTHORIZATION_STATEMENT = (
    "I explicitly authorise one locked-test evaluation campaign for the frozen manifest named here."
)
MIN_KEY_BYTES = 32

_ISSUED_GRANTS: set[str] = set()
_GRANT_LOCK = threading.Lock()


class TestAccessAuthorization(StrictModel):
    """Content of the signed authorisation file (git-ignored)."""

    __test__ = False

    schema_id: Literal["test-authorization/v1"] = "test-authorization/v1"
    campaign_id: Identifier
    approved_phase: Literal["phase9_final_test"]
    experiment_manifest_sha256: Hex64
    frozen_config_hashes: list[Hex64] = Field(min_length=1)
    authorized_by: str = Field(min_length=1)
    authorized_at: datetime
    expires_at: datetime
    statement: str
    signature: Hex64

    def signed_payload(self) -> bytes:
        body = self.model_dump(mode="json", exclude={"signature"})
        body["frozen_config_hashes"] = sorted(body["frozen_config_hashes"])
        return canonical_json(body).encode("utf-8")


@dataclass(frozen=True)
class AccessRequest:
    phase: str
    experiment_manifest_path: Path
    config_hashes: tuple[str, ...]
    authorization_path: Path
    key_path: Path
    mode: Literal["open", "continue"] = "open"


@dataclass(frozen=True)
class TestAccessGrant:
    """Proof that access was granted by the guard in this process. Do not construct directly."""

    __test__ = False

    grant_id: str
    campaign_id: str
    manifest_sha256: str
    config_hashes: tuple[str, ...]
    issued_at: str


def _utc_now() -> datetime:
    return datetime.now(tz=UTC)


def load_key(key_path: Path, repo_root: Path) -> bytes:
    """Load a hex-encoded HMAC key. The key file must be outside the repository."""
    key_path = Path(key_path)
    if key_path.resolve().is_relative_to(Path(repo_root).resolve()):
        raise TestAccessDenied(
            "KEY_INSIDE_REPOSITORY", "the authorisation key must be stored outside the repository"
        )
    try:
        key = bytes.fromhex(key_path.read_text(encoding="ascii").strip())
    except FileNotFoundError as exc:
        raise TestAccessDenied("KEY_UNAVAILABLE", "authorisation key file not found") from exc
    except (ValueError, UnicodeDecodeError) as exc:
        raise TestAccessDenied("KEY_UNAVAILABLE", "authorisation key file is not valid hex") from exc
    if len(key) < MIN_KEY_BYTES:
        raise TestAccessDenied(
            "KEY_UNAVAILABLE", f"authorisation key must have at least {MIN_KEY_BYTES} bytes"
        )
    return key


def generate_key_file(key_path: Path, repo_root: Path) -> None:
    """Create a new random key file outside the repository (refuses to overwrite)."""
    key_path = Path(key_path)
    if key_path.resolve().is_relative_to(Path(repo_root).resolve()):
        raise TestAccessDenied(
            "KEY_INSIDE_REPOSITORY", "the authorisation key must be stored outside the repository"
        )
    key_path.parent.mkdir(parents=True, exist_ok=True)
    with key_path.open("x", encoding="ascii") as fh:
        fh.write(secrets.token_hex(MIN_KEY_BYTES) + "\n")


def sign_authorization(unsigned: dict[str, Any], key: bytes) -> dict[str, Any]:
    """Return ``unsigned`` plus its HMAC-SHA256 signature (used by the Phase 9 authorisation tool)."""
    draft = TestAccessAuthorization.model_validate({**unsigned, "signature": "0" * 64})
    sig = hmac.new(key, draft.signed_payload(), hashlib.sha256).hexdigest()
    return {**draft.model_dump(mode="json"), "signature": sig}


class TestAccessGuard:
    """Evaluates test-access requests; default state LOCKED."""

    __test__ = False

    def __init__(
        self,
        repo_root: Path,
        audit_log: Path,
        campaign_registry: Path,
        *,
        campaigns_allowed: int = 1,
        clock: Any = _utc_now,
    ) -> None:
        self.repo_root = Path(repo_root)
        self.audit_log = Path(audit_log)
        self.campaign_registry = Path(campaign_registry)
        self.campaigns_allowed = campaigns_allowed
        self._clock = clock

    # ---------------------------------------------------------------- state
    def _consumed(self) -> list[dict[str, Any]]:
        if not self.campaign_registry.is_file():
            return []
        data = json.loads(self.campaign_registry.read_text(encoding="utf-8"))
        campaigns = data.get("campaigns", [])
        if not isinstance(campaigns, list):
            raise TestAccessDenied("REGISTRY_CORRUPT", "campaign registry is malformed")
        return campaigns

    def status(self) -> dict[str, Any]:
        consumed = self._consumed()
        open_ = [c for c in consumed if c.get("state") == "OPEN"]
        if open_:
            state = "OPEN"
        else:
            state = "LOCKED" if len(consumed) < self.campaigns_allowed else "LOCKED_CAMPAIGN_LIMIT_REACHED"
        return {
            "state": state,
            "open_campaign": open_[0].get("campaign_id") if open_ else None,
            "campaign_states": {c.get("campaign_id"): c.get("state", "CONSUMED") for c in consumed},
            "required_phase": REQUIRED_PHASE,
            "campaigns_allowed": self.campaigns_allowed,
            "campaigns_executed": len(consumed),
            "campaign_ids": [c.get("campaign_id") for c in consumed],
            "audit_log": str(self.audit_log),
            "audit_entries": self._audit_count(),
        }

    def _audit_count(self) -> int:
        if not self.audit_log.is_file():
            return 0
        with self.audit_log.open(encoding="utf-8") as fh:
            return sum(1 for line in fh if line.strip())

    def _audit(self, outcome: str, reason_code: str, request: AccessRequest, **fields: Any) -> None:
        self.audit_log.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "ts": self._clock().astimezone(UTC).isoformat(timespec="seconds"),
            "event": "test_access_request",
            "outcome": outcome,
            "reason_code": reason_code,
            "requested_phase": request.phase,
            "n_config_hashes": len(request.config_hashes),
            **fields,
        }
        with self.audit_log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, sort_keys=True) + "\n")

    # ---------------------------------------------------------------- request
    def request_access(self, request: AccessRequest) -> TestAccessGrant:
        """Return a grant or raise :class:`TestAccessDenied`. Every outcome is audited."""
        context: dict[str, Any] = {}
        try:
            grant = self._evaluate(request, context)
        except TestAccessDenied as exc:
            self._audit("denied", exc.reason_code, request, **context)
            raise
        self._audit("granted", "GRANTED", request, **context)
        return grant

    def _evaluate(self, request: AccessRequest, context: dict[str, Any]) -> TestAccessGrant:
        if request.phase != REQUIRED_PHASE:
            raise TestAccessDenied("WRONG_PHASE", f"test access is only possible in {REQUIRED_PHASE}")
        if not request.config_hashes:
            raise TestAccessDenied("NO_CONFIGURATIONS", "no configuration hashes requested")
        if not Path(request.authorization_path).is_file():
            raise TestAccessDenied("MISSING_AUTHORIZATION", "authorisation file not found")
        try:
            auth = TestAccessAuthorization.model_validate(
                json.loads(Path(request.authorization_path).read_text(encoding="utf-8"))
            )
        except (json.JSONDecodeError, ValidationError, UnicodeDecodeError) as exc:
            raise TestAccessDenied("MALFORMED_AUTHORIZATION", "authorisation file does not validate") from exc
        context["campaign_id"] = auth.campaign_id
        key = load_key(request.key_path, self.repo_root)
        expected = hmac.new(key, auth.signed_payload(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected, auth.signature):
            raise TestAccessDenied("INVALID_SIGNATURE", "authorisation signature does not verify")
        if auth.statement != AUTHORIZATION_STATEMENT:
            raise TestAccessDenied("STATEMENT_MISSING", "explicit authorisation statement missing or altered")
        now = self._clock()
        if not auth.authorized_at <= now < auth.expires_at:
            raise TestAccessDenied("AUTHORIZATION_EXPIRED", "authorisation is not valid at this time")
        try:
            manifest_bytes = Path(request.experiment_manifest_path).read_bytes()
            manifest = json.loads(manifest_bytes)
        except (OSError, json.JSONDecodeError) as exc:
            raise TestAccessDenied(
                "MANIFEST_UNREADABLE", "frozen experiment manifest cannot be read"
            ) from exc
        manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
        context["manifest_sha256"] = manifest_sha
        if not hmac.compare_digest(manifest_sha, auth.experiment_manifest_sha256):
            raise TestAccessDenied("MANIFEST_MISMATCH", "experiment manifest differs from the authorised one")
        frozen = manifest.get("frozen_config_hashes") if isinstance(manifest, dict) else None
        if not isinstance(frozen, list) or sorted(frozen) != sorted(auth.frozen_config_hashes):
            raise TestAccessDenied(
                "CONFIG_SET_MISMATCH", "manifest configuration hashes differ from authorisation"
            )
        not_frozen = sorted(set(request.config_hashes) - set(auth.frozen_config_hashes))
        if not_frozen:
            raise TestAccessDenied(
                "CONFIG_HASH_NOT_FROZEN", f"{len(not_frozen)} requested configuration(s) not frozen"
            )
        consumed = self._consumed()
        context["mode"] = request.mode
        if request.mode == "continue":
            # v1.0.5: a further process of the open campaign (same identity, same manifest);
            # the registry is unchanged
            mine = [c for c in consumed if c.get("campaign_id") == auth.campaign_id]
            if not mine:
                raise TestAccessDenied("CAMPAIGN_NOT_OPEN", f"campaign {auth.campaign_id} was never opened")
            if mine[-1].get("state") != "OPEN":
                raise TestAccessDenied(
                    "CAMPAIGN_CLOSED", f"campaign {auth.campaign_id} is {mine[-1].get('state', 'CONSUMED')}"
                )
            if mine[-1].get("manifest_sha256") != manifest_sha:
                raise TestAccessDenied(
                    "MANIFEST_MISMATCH", "the open campaign was opened for another manifest"
                )
            return self._issue(auth.campaign_id, manifest_sha, request, now)
        if request.mode != "open":
            raise TestAccessDenied("WRONG_MODE", f"unknown access mode {request.mode!r}")
        if any(c.get("campaign_id") == auth.campaign_id for c in consumed):
            raise TestAccessDenied(
                "CAMPAIGN_ALREADY_EXECUTED", f"campaign {auth.campaign_id} was already executed"
            )
        if len(consumed) >= self.campaigns_allowed:
            raise TestAccessDenied(
                "CAMPAIGN_LIMIT_REACHED", "the single allowed test campaign was already used"
            )
        grant = self._issue(auth.campaign_id, manifest_sha, request, now)
        record = {
            "campaign_id": auth.campaign_id,
            "manifest_sha256": manifest_sha,
            "issued_at": grant.issued_at,
            "state": "OPEN",
            "opened_at": grant.issued_at,
        }
        self.campaign_registry.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(self.campaign_registry, {"campaigns": [*consumed, record]}, overwrite=True)
        return grant

    def _issue(
        self, campaign_id: str, manifest_sha: str, request: AccessRequest, now: datetime
    ) -> TestAccessGrant:
        grant = TestAccessGrant(
            grant_id=secrets.token_hex(16),
            campaign_id=campaign_id,
            manifest_sha256=manifest_sha,
            config_hashes=tuple(sorted(request.config_hashes)),
            issued_at=now.astimezone(UTC).isoformat(timespec="seconds"),
        )
        with _GRANT_LOCK:
            _ISSUED_GRANTS.add(grant.grant_id)
        return grant

    def close_campaign(self, campaign_id: str, reason: str) -> dict[str, Any]:
        """Close the open campaign permanently (v1.0.5); a closed campaign cannot be continued or reopened."""
        consumed = self._consumed()
        mine = [c for c in consumed if c.get("campaign_id") == campaign_id]
        if not mine or mine[-1].get("state") != "OPEN":
            raise TestAccessDenied("CAMPAIGN_NOT_OPEN", f"campaign {campaign_id} is not open")
        ts = self._clock().astimezone(UTC).isoformat(timespec="seconds")
        updated = [
            (c | {"state": "CLOSED", "closed_at": ts, "close_reason": reason}) if c is mine[-1] else c
            for c in consumed
        ]
        atomic_write_json(self.campaign_registry, {"campaigns": updated}, overwrite=True)
        self.audit_log.parent.mkdir(parents=True, exist_ok=True)
        with self.audit_log.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {"ts": ts, "event": "test_campaign_closed", "campaign_id": campaign_id, "reason": reason},
                    sort_keys=True,
                )
                + "\n"
            )
        return self.status()


def assert_test_access(grant: TestAccessGrant | None, config_hash: str | None = None) -> None:
    """Gate for any future code path that reads test-period data. Raises unless a live grant is given."""
    if grant is None:
        raise TestAccessDenied("UNAUTHORIZED_EVALUATION", "no test-access grant supplied")
    with _GRANT_LOCK:
        known = grant.grant_id in _ISSUED_GRANTS
    if not isinstance(grant, TestAccessGrant) or not known:
        raise TestAccessDenied("UNAUTHORIZED_EVALUATION", "grant was not issued by the guard in this process")
    if config_hash is not None and config_hash not in grant.config_hashes:
        raise TestAccessDenied("CONFIG_HASH_NOT_GRANTED", "configuration is not covered by the grant")
