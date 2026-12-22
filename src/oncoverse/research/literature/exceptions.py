from __future__ import annotations

from ...core.exceptions import OncoVerseError


class LiteratureError(OncoVerseError):
    """Base exception for literature and knowledge-management operations."""


class LiteratureSourceError(LiteratureError):
    """A public literature source could not fulfill a request."""

    def __init__(
        self,
        message: str,
        *,
        source: str | None = None,
        source_url: str | None = None,
        status_code: int | None = None,
        details: Any = None,
    ) -> None:
        self.source = source
        self.source_url = source_url
        self.status_code = status_code
        self.details = details
        prefix = f"{source}: " if source else ""
        if status_code is not None:
            prefix += f"HTTP {status_code}: "
        super().__init__(f"{prefix}{message}")


class LiteratureNotFoundError(LiteratureSourceError):
    """The source returned no record for an exact lookup."""


class RateLimitError(LiteratureSourceError):
    """The source asked the client to reduce its request rate."""


class MalformedMetadataError(LiteratureSourceError):
    """A source response could not be interpreted without inventing data."""


__all__ = [
    "LiteratureError",
    "LiteratureNotFoundError",
    "LiteratureSourceError",
    "MalformedMetadataError",
    "RateLimitError",
]
