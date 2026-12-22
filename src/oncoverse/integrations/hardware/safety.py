from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import logging
import math
import secrets
import threading
import time
from types import MappingProxyType
from typing import Any, Callable, Mapping

from .contracts import HardwareDevice, Timestamp
from .errors import (
    CommandDeniedError, CommandError, EmergencyStopError, HardwareConfigurationError,
)


logger = logging.getLogger(__name__)


def _non_empty(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise HardwareConfigurationError(f"{name} must be a non-empty string")
    return value.strip()


def _timeout(value: Any, name: str, maximum: float = 300.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0 or value > maximum:
        raise HardwareConfigurationError(f"{name} must be a positive finite number not exceeding {maximum:g}")
    return float(value)


def _validate_json_value(value: Any, path: str = "parameters") -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise HardwareConfigurationError(f"{path} must not contain non-finite numbers")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise HardwareConfigurationError(f"{path} mapping keys must be strings")
            _validate_json_value(item, f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _validate_json_value(item, f"{path}[{index}]")
        return
    raise HardwareConfigurationError(f"{path} must contain only JSON-compatible values")


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


@dataclass(frozen=True)
class CommandRequest:
    request_id: str
    device_id: str
    operation: str
    parameters: Mapping[str, Any]
    requested_by: str
    timeout: float
    created_at: Timestamp = field(default_factory=Timestamp.now)

    def __post_init__(self) -> None:
        object.__setattr__(self, "request_id", _non_empty(self.request_id, "request_id"))
        object.__setattr__(self, "device_id", _non_empty(self.device_id, "device_id"))
        object.__setattr__(self, "operation", _non_empty(self.operation, "operation"))
        object.__setattr__(self, "requested_by", _non_empty(self.requested_by, "requested_by"))
        object.__setattr__(self, "timeout", _timeout(self.timeout, "command timeout"))
        if not isinstance(self.parameters, Mapping):
            raise HardwareConfigurationError("command parameters must be a mapping")
        parameters = deepcopy(dict(self.parameters))
        _validate_json_value(parameters)
        object.__setattr__(self, "parameters", MappingProxyType(parameters))

    @property
    def fingerprint(self) -> str:
        payload = {
            "device_id": self.device_id,
            "operation": self.operation,
            "parameters": dict(self.parameters),
            "requested_by": self.requested_by,
            "timeout": self.timeout,
        }
        return hashlib.sha256(_canonical(payload)).hexdigest()


@dataclass(frozen=True)
class ConfirmationToken:
    token: str = field(repr=False)
    request_id: str
    fingerprint: str
    confirmed_by: str
    expires_at: datetime


@dataclass(frozen=True)
class CommandResult:
    request_id: str
    operation: str
    acknowledged: bool
    message: str
    started_at: Timestamp
    finished_at: Timestamp
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "operation": self.operation,
            "acknowledged": self.acknowledged,
            "message": self.message,
            "started_at": self.started_at.to_dict(),
            "finished_at": self.finished_at.to_dict(),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class CommandAuditRecord:
    timestamp: Timestamp
    request_id: str | None
    device_id: str | None
    operation: str | None
    event: str
    actor: str | None
    detail: str
    parameter_keys: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp.to_dict(),
            "request_id": self.request_id,
            "device_id": self.device_id,
            "operation": self.operation,
            "event": self.event,
            "actor": self.actor,
            "detail": self.detail,
            "parameter_keys": list(self.parameter_keys),
        }


class RateLimiter:
    def __init__(self, max_calls: int = 1, period_seconds: float = 1.0):
        if isinstance(max_calls, bool) or not isinstance(max_calls, int) or max_calls < 1:
            raise HardwareConfigurationError("max_calls must be a positive integer")
        self.max_calls = max_calls
        self.period_seconds = _timeout(period_seconds, "rate-limit period", maximum=3600.0)
        self._calls: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self) -> float:
        now = time.monotonic()
        with self._lock:
            while self._calls and now - self._calls[0] >= self.period_seconds:
                self._calls.popleft()
            if len(self._calls) >= self.max_calls:
                raise CommandDeniedError(
                    f"Command rate limit exceeded; retry after {self._calls[0] + self.period_seconds - now:.3f}s"
                )
            self._calls.append(now)
            return 0.0


CommandValidator = Callable[[CommandRequest], Mapping[str, Any]]
CommandExecutor = Callable[[CommandRequest, threading.Event], Any]
SafetyHook = Callable[[str], Any]


class CommandInterface:
    """Separate, disabled-by-default guard around an explicitly supplied command executor.

    The executor must observe ``cancel_event`` cooperatively. A timeout triggers safe-state
    and emergency-stop hooks; Python cannot forcibly terminate a non-cooperative thread.
    """

    def __init__(
        self,
        device: HardwareDevice,
        executor: CommandExecutor,
        *,
        validator: CommandValidator | None = None,
        enter_safe_state: SafetyHook | None = None,
        emergency_stop: SafetyHook | None = None,
        enabled: bool = False,
        default_timeout: float = 5.0,
        confirmation_ttl: float = 30.0,
        confirmation_phrase: str | None = None,
        rate_limiter: RateLimiter | None = None,
        hook_timeout: float = 2.0,
        audit_limit: int = 1000,
    ):
        if not isinstance(device, HardwareDevice):
            raise HardwareConfigurationError("device must implement HardwareDevice")
        if not callable(executor):
            raise HardwareConfigurationError("executor must be callable")
        if validator is not None and not callable(validator):
            raise HardwareConfigurationError("validator must be callable")
        if not isinstance(enabled, bool):
            raise HardwareConfigurationError("enabled must be a boolean")
        if confirmation_phrase is not None and not isinstance(confirmation_phrase, str):
            raise HardwareConfigurationError("confirmation_phrase must be a string or None")
        if isinstance(audit_limit, bool) or not isinstance(audit_limit, int) or audit_limit < 1:
            raise HardwareConfigurationError("audit_limit must be a positive integer")
        self.device = device
        self.executor = executor
        self.validator = validator
        self.enter_safe_state = enter_safe_state
        self.emergency_stop = emergency_stop
        self.default_timeout = _timeout(default_timeout, "default command timeout")
        self.confirmation_ttl = _timeout(confirmation_ttl, "confirmation TTL")
        self.confirmation_phrase = confirmation_phrase
        self.rate_limiter = rate_limiter or RateLimiter()
        if not isinstance(self.rate_limiter, RateLimiter):
            raise HardwareConfigurationError("rate_limiter must be a RateLimiter")
        self.hook_timeout = _timeout(hook_timeout, "hook timeout", maximum=30.0)
        self._enabled = False
        self._emergency_stopped = False
        self._lock = threading.RLock()
        self._confirmations: dict[str, ConfirmationToken] = {}
        self._audit: deque[CommandAuditRecord] = deque(maxlen=audit_limit)
        if enabled:
            raise HardwareConfigurationError(
                "enabled=True is not accepted; call enable() with explicit user confirmation"
            )
        self._log("interface_created", detail="Command interface disabled by default")

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def emergency_stopped(self) -> bool:
        return self._emergency_stopped

    @property
    def audit_records(self) -> tuple[CommandAuditRecord, ...]:
        with self._lock:
            return tuple(self._audit)

    def _log(
        self,
        event: str,
        *,
        request: CommandRequest | None = None,
        actor: str | None = None,
        detail: str = "",
    ) -> None:
        record = CommandAuditRecord(
            timestamp=Timestamp.now(),
            request_id=request.request_id if request else None,
            device_id=request.device_id if request else self.device.device_id,
            operation=request.operation if request else None,
            event=event,
            actor=actor or (request.requested_by if request else None),
            detail=detail,
            parameter_keys=tuple(sorted(request.parameters)) if request else (),
        )
        with self._lock:
            self._audit.append(record)
        logger.info("hardware command audit: %s", json.dumps(record.to_dict(), sort_keys=True))

    def _require_enabled(self) -> None:
        if not self._enabled:
            raise CommandDeniedError("Command interface is disabled; explicitly enable it after user confirmation")
        if self._emergency_stopped:
            raise CommandDeniedError("Emergency stop is active; commands are blocked")

    def enable(self, *, user_confirmed: bool, confirmed_by: str) -> None:
        actor = _non_empty(confirmed_by, "confirmed_by")
        if user_confirmed is not True:
            raise CommandDeniedError("Explicit user confirmation is required to enable commands")
        capabilities = self.device.capabilities
        if not capabilities.supports_commands or not capabilities.command_operations:
            raise CommandDeniedError("Device does not declare command capabilities")
        if not callable(self.enter_safe_state) or not callable(self.emergency_stop):
            raise HardwareConfigurationError("Safe-state and emergency-stop hooks are required to enable commands")
        with self._lock:
            self._enabled = True
        self._log("interface_enabled", actor=actor, detail="Explicit command interface enablement")

    def disable(self, *, confirmed_by: str) -> None:
        actor = _non_empty(confirmed_by, "confirmed_by")
        with self._lock:
            self._enabled = False
            self._confirmations.clear()
        self._log("interface_disabled", actor=actor)

    def _validate_request(self, request: CommandRequest) -> CommandRequest:
        self._require_enabled()
        if not isinstance(request, CommandRequest):
            raise CommandDeniedError("A CommandRequest is required")
        if request.device_id != self.device.device_id:
            raise CommandDeniedError("Command target does not match this device")
        if not self.device.status.connected:
            raise CommandDeniedError("Device must be connected and ready before commanding it")
        capabilities = self.device.capabilities
        if not capabilities.supports_commands or request.operation not in capabilities.command_operations:
            raise CommandDeniedError(
                f"Operation {request.operation!r} is not in the device's explicit command capability list"
            )
        _timeout(request.timeout, "command timeout")
        parameters = request.parameters
        if self.validator is not None:
            try:
                parameters = self.validator(request)
            except CommandError:
                raise
            except Exception as exc:
                raise CommandDeniedError(f"Command validation failed: {type(exc).__name__}: {exc}") from exc
        if not isinstance(parameters, Mapping):
            raise CommandDeniedError("Command validator must return a parameter mapping")
        validated = deepcopy(dict(parameters))
        _validate_json_value(validated)
        return replace(request, parameters=validated)

    def prepare(
        self,
        operation: str,
        parameters: Mapping[str, Any],
        *,
        requested_by: str,
        timeout: float | None = None,
    ) -> CommandRequest:
        request = CommandRequest(
            request_id=secrets.token_urlsafe(18),
            device_id=self.device.device_id,
            operation=operation,
            parameters=parameters,
            requested_by=requested_by,
            timeout=self.default_timeout if timeout is None else timeout,
        )
        validated = self._validate_request(request)
        self._log("command_prepared", request=validated)
        return validated

    def issue_confirmation(
        self,
        request: CommandRequest,
        *,
        user_confirmed: bool,
        confirmed_by: str,
        confirmation_phrase: str | None = None,
    ) -> ConfirmationToken:
        actor = _non_empty(confirmed_by, "confirmed_by")
        if user_confirmed is not True:
            raise CommandDeniedError("Explicit user confirmation is required to issue a command token")
        if self.confirmation_phrase is not None and confirmation_phrase != self.confirmation_phrase:
            raise CommandDeniedError("Confirmation phrase does not match")
        validated = self._validate_request(request)
        raw_token = secrets.token_urlsafe(32)
        digest = hashlib.sha256(raw_token.encode("ascii")).hexdigest()
        token = ConfirmationToken(
            token=raw_token,
            request_id=validated.request_id,
            fingerprint=validated.fingerprint,
            confirmed_by=actor,
            expires_at=datetime.now(timezone.utc) + timedelta(seconds=self.confirmation_ttl),
        )
        with self._lock:
            self._confirmations[digest] = token
        self._log("confirmation_issued", request=validated, actor=actor)
        return token

    def _consume_confirmation(self, request: CommandRequest, token: ConfirmationToken) -> None:
        if not isinstance(token, ConfirmationToken):
            raise CommandDeniedError("A valid confirmation token is required")
        if token.request_id != request.request_id or token.fingerprint != request.fingerprint:
            raise CommandDeniedError("Confirmation token is not bound to this exact command")
        if token.expires_at <= datetime.now(timezone.utc):
            raise CommandDeniedError("Confirmation token has expired")
        digest = hashlib.sha256(token.token.encode("ascii")).hexdigest()
        with self._lock:
            stored = self._confirmations.pop(digest, None)
        if stored is None or not hmac.compare_digest(stored.fingerprint, request.fingerprint):
            raise CommandDeniedError("Confirmation token is invalid, already used, or revoked")

    def _invoke_hook(self, hook: SafetyHook, reason: str) -> BaseException | None:
        outcome: dict[str, Any] = {}
        done = threading.Event()

        def run() -> None:
            try:
                hook(reason)
            except BaseException as exc:
                outcome["error"] = exc
            finally:
                done.set()

        thread = threading.Thread(target=run, name="oncoverse-safety-hook", daemon=True)
        thread.start()
        if not done.wait(self.hook_timeout):
            return TimeoutError(f"{getattr(hook, '__name__', type(hook).__name__)} hook timed out")
        return outcome.get("error")

    def _safe_state(self, request: CommandRequest, reason: str, *, emergency: bool) -> None:
        safe_state_failed = False
        if callable(self.enter_safe_state):
            error = self._invoke_hook(self.enter_safe_state, reason)
            if error is not None:
                safe_state_failed = True
                self._log("safe_state_failed", request=request, detail=f"{type(error).__name__}: {error}")
            else:
                self._log("safe_state_entered", request=request, detail=reason)
        if (emergency or safe_state_failed) and callable(self.emergency_stop):
            error = self._invoke_hook(self.emergency_stop, reason)
            if error is not None:
                self._log("emergency_stop_failed", request=request, detail=f"{type(error).__name__}: {error}")
            else:
                self._log("emergency_stop_invoked", request=request, detail=reason)

    def execute(
        self,
        request: CommandRequest,
        confirmation_token: ConfirmationToken,
        *,
        user_confirmed: bool,
    ) -> CommandResult:
        self._require_enabled()
        if user_confirmed is not True:
            raise CommandDeniedError("Explicit user confirmation is required for every command")
        validated = self._validate_request(request)
        self._consume_confirmation(validated, confirmation_token)
        try:
            self.rate_limiter.acquire()
        except CommandDeniedError as exc:
            self._log("command_rate_limited", request=validated, detail=str(exc))
            raise
        started_at = Timestamp.now()
        self._log("command_started", request=validated, detail=f"Timeout {validated.timeout:g}s")
        cancel_event = threading.Event()
        done = threading.Event()
        outcome: dict[str, Any] = {}

        def run() -> None:
            try:
                outcome["value"] = self.executor(validated, cancel_event)
            except BaseException as exc:
                outcome["error"] = exc
            finally:
                done.set()

        worker = threading.Thread(target=run, name="oncoverse-command", daemon=True)
        worker.start()
        if not done.wait(validated.timeout):
            cancel_event.set()
            reason = f"Command {validated.operation!r} timed out after {validated.timeout:g}s"
            self._log("command_timeout", request=validated, detail=reason)
            self._safe_state(validated, reason, emergency=True)
            if done.wait(min(0.25, self.hook_timeout)):
                self._log("command_cancelled_after_timeout", request=validated)
            else:
                self._log("command_outcome_unknown", request=validated, detail="Executor did not stop promptly")
            raise EmergencyStopError(f"{reason}; safe-state and emergency-stop hooks were invoked")
        error = outcome.get("error")
        if error is not None:
            reason = f"Command executor failed: {type(error).__name__}: {error}"
            self._log("command_failed", request=validated, detail=reason)
            self._safe_state(validated, reason, emergency=False)
            raise CommandError(reason) from error
        value = outcome.get("value")
        if isinstance(value, Mapping) and value.get("success") is False:
            reason = f"Command executor reported failure: {value.get('message', 'no detail')}"
            self._log("command_failed", request=validated, detail=reason)
            self._safe_state(validated, reason, emergency=False)
            raise CommandError(reason)
        finished_at = Timestamp.now()
        metadata = dict(value) if isinstance(value, Mapping) else {"executor_return": value is not None}
        self._log("command_acknowledged", request=validated, detail="Executor returned; physical outcome is device-defined")
        return CommandResult(
            request_id=validated.request_id,
            operation=validated.operation,
            acknowledged=True,
            message="Command executor acknowledged the request",
            started_at=started_at,
            finished_at=finished_at,
            metadata=metadata,
        )

    def trigger_emergency_stop(self, reason: str, *, initiated_by: str) -> None:
        actor = _non_empty(initiated_by, "initiated_by")
        safe_reason = _non_empty(reason, "reason")
        with self._lock:
            self._emergency_stopped = True
        self._log("emergency_stop_requested", actor=actor, detail=safe_reason)
        if not callable(self.emergency_stop):
            raise EmergencyStopError("Emergency-stop hook is not configured")
        error = self._invoke_hook(self.emergency_stop, safe_reason)
        if error is not None:
            self._log("emergency_stop_failed", actor=actor, detail=f"{type(error).__name__}: {error}")
            raise EmergencyStopError(f"Emergency-stop hook failed: {type(error).__name__}: {error}") from error

    def reset_emergency_stop(self, *, user_confirmed: bool, confirmed_by: str) -> None:
        actor = _non_empty(confirmed_by, "confirmed_by")
        if user_confirmed is not True:
            raise CommandDeniedError("Explicit user confirmation is required to reset emergency stop")
        with self._lock:
            self._emergency_stopped = False
        self._log("emergency_stop_reset", actor=actor, detail="Software latch reset; device safe-state remains device-defined")


__all__ = [
    "CommandAuditRecord", "CommandInterface", "CommandRequest", "CommandResult",
    "ConfirmationToken", "RateLimiter",
]
