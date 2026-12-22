from __future__ import annotations

from ...core.exceptions import ConfigurationError, DataValidationError, OncoVerseError


class IntegrationError(OncoVerseError):
    """Base error for bot, webhook, and notification integrations."""


class AdapterConfigurationError(ConfigurationError):
    """An adapter is disabled or its environment-backed configuration is invalid."""


class AuthenticationError(AdapterConfigurationError):
    """A required environment credential is missing or unusable."""


class AdapterConnectionError(IntegrationError):
    """An adapter could not establish or close its connection."""


class DeliveryError(IntegrationError):
    """A message could not be delivered to a configured destination."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        retry_after: float | None = None,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = bool(retryable)
        self.retry_after = retry_after
        self.status_code = status_code


class RateLimitError(DeliveryError):
    """A local or remote rate limit prevented delivery."""


class SensitiveDataError(DataValidationError):
    """A payload contains records or arrays that require explicit opt-in."""


class WebhookValidationError(DataValidationError):
    """An incoming webhook failed authentication or payload validation."""


__all__ = [
    "AdapterConfigurationError", "AdapterConnectionError", "AuthenticationError",
    "DeliveryError", "IntegrationError", "RateLimitError", "SensitiveDataError",
    "WebhookValidationError",
]
