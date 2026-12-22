from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import time
from threading import Lock
from typing import Any, Mapping, Sequence

import httpx

from ....core.exceptions import ConfigurationError, DataValidationError
from ..exceptions import (
    LiteratureNotFoundError,
    LiteratureSourceError,
    MalformedMetadataError,
    RateLimitError,
)
from ..records import default_paper, utc_now, validate_paper


class RateLimiter:
    """Small process-local minimum-interval limiter; it never retries requests."""

    def __init__(self, minimum_interval: float) -> None:
        if isinstance(minimum_interval, bool) or not isinstance(minimum_interval, (int, float)) or minimum_interval < 0:
            raise ConfigurationError("rate_limit_seconds must be a non-negative number")
        self.minimum_interval = float(minimum_interval)
        self._last_request: float | None = None
        self._lock = Lock()

    def wait(self) -> None:
        if self.minimum_interval == 0:
            return
        with self._lock:
            now = time.monotonic()
            if self._last_request is not None:
                remaining = self.minimum_interval - (now - self._last_request)
                if remaining > 0:
                    time.sleep(remaining)
            self._last_request = time.monotonic()


@dataclass(frozen=True)
class SourceResponse:
    payload: Any
    api_url: str
    source_id: str | None = None


class LiteratureSourceAdapter(ABC):
    """Common public-source interface.

    Implementations perform only documented HTTP API/feed requests. ``lookup``
    accepts exactly one selector and always returns normalized paper dictionaries;
    source payloads and request URLs remain attached under ``provenance``.
    """

    name = "literature_source"
    base_url = ""
    default_rate_limit_seconds = 0.1
    capabilities = ("doi", "title", "query")

    def __init__(
        self,
        *,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
        timeout: float = 20.0,
        rate_limit_seconds: float | None = None,
        user_agent: str = "OncoVerse-Literature/0.1",
        headers: Mapping[str, str] | None = None,
    ) -> None:
        if client is not None and transport is not None:
            raise ConfigurationError("Pass either client or transport, not both")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ConfigurationError("timeout must be a positive number of seconds")
        self.timeout = float(timeout)
        self._owns_client = client is None
        self._headers = {"User-Agent": user_agent, "Accept": "application/json"}
        if headers:
            self._headers.update({str(key): str(value) for key, value in headers.items()})
        self._limiter = RateLimiter(
            self.default_rate_limit_seconds if rate_limit_seconds is None else rate_limit_seconds
        )
        if client is not None:
            if not isinstance(client, httpx.Client):
                raise ConfigurationError("client must be an httpx.Client")
            self.client = client
        else:
            self.client = httpx.Client(
                transport=transport,
                timeout=self.timeout,
                headers=self._headers,
                follow_redirects=False,
            )

    @property
    def rate_limit_seconds(self) -> float:
        return self._limiter.minimum_interval

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def __enter__(self) -> LiteratureSourceAdapter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def _request(
        self,
        method: str,
        url: str,
        *,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> httpx.Response:
        request_headers = dict(self._headers)
        if headers:
            request_headers.update({str(key): str(value) for key, value in headers.items()})
        self._limiter.wait()
        try:
            response = self.client.request(
                method,
                url,
                params=params,
                headers=request_headers,
                timeout=self.timeout,
                follow_redirects=False,
            )
        except httpx.TimeoutException as exc:
            raise LiteratureSourceError(
                f"network request timed out after {self.timeout:g} seconds",
                source=self.name,
                source_url=url,
                details=str(exc),
            ) from exc
        except httpx.RequestError as exc:
            raise LiteratureSourceError(
                f"network request failed ({type(exc).__name__}); check connectivity and the public API URL",
                source=self.name,
                source_url=url,
                details=str(exc),
            ) from exc

        response_url = str(response.url)
        if response.is_success:
            return response
        details: Any = None
        try:
            body = response.json()
            if isinstance(body, Mapping):
                details = body.get("message") or body.get("error") or body.get("detail")
        except ValueError:
            details = response.text[:500]
        message = "public API request failed"
        if response.status_code == 404:
            raise LiteratureNotFoundError(
                "no source record was found at the requested public API endpoint",
                source=self.name,
                source_url=response_url,
                status_code=response.status_code,
                details=details,
            )
        if response.status_code in {401, 403}:
            message = "access denied; no authentication or access-control bypass was attempted"
        elif response.status_code == 429:
            retry_after = response.headers.get("retry-after")
            raise RateLimitError(
                "source rate limit reached" + (f"; Retry-After={retry_after}" if retry_after else ""),
                source=self.name,
                source_url=response_url,
                status_code=response.status_code,
                details=details,
            )
        elif response.status_code >= 500:
            message = "public API is temporarily unavailable"
        elif response.status_code >= 400:
            message = "public API rejected the request; check lookup syntax and parameters"
        elif response.status_code >= 300:
            message = "public API returned an unsupported redirect"
        raise LiteratureSourceError(
            message,
            source=self.name,
            source_url=response_url,
            status_code=response.status_code,
            details=details,
        )

    def _decode_json(self, response: httpx.Response) -> Any:
        try:
            return response.json()
        except ValueError as exc:
            raise MalformedMetadataError(
                "source returned malformed JSON",
                source=self.name,
                source_url=str(response.url),
                details=response.text[:500],
            ) from exc

    @abstractmethod
    def _fetch(self, kind: str, value: str, limit: int) -> list[SourceResponse]:
        """Return untouched source payloads and their exact public API URLs."""

    @abstractmethod
    def normalize(
        self,
        payload: Any,
        *,
        api_url: str,
        source_id: str | None = None,
        lookup_kind: str = "query",
        lookup_value: str | None = None,
        limit: int = 5,
        retrieved_at: str | None = None,
    ) -> list[dict[str, Any]]:
        """Normalize one source response into zero or more paper records."""

    def _paper(
        self,
        payload: Any,
        *,
        api_url: str,
        source_id: str | None,
        lookup_kind: str,
        lookup_value: str | None,
        limit: int,
        retrieved_at: str | None,
        title: Any,
        authors: Any = None,
        year: Any = None,
        venue: Any = None,
        doi: Any = None,
        url: Any = None,
        abstract: Any = None,
        keywords: Any = None,
        record_url: str | None = None,
        source_metadata: Mapping[str, Any] | None = None,
        warnings: Sequence[str] = (),
        **fields: Any,
    ) -> dict[str, Any]:
        if not isinstance(title, str) or not title.strip():
            raise MalformedMetadataError(
                "source record has no usable title; no title was invented",
                source=self.name,
                source_url=api_url,
                details=payload,
            )
        retrieved = retrieved_at or utc_now()
        record = default_paper(
            title,
            authors=authors,
            year=year,
            venue=venue,
            doi=doi,
            url=url,
            abstract=abstract,
            keywords=keywords,
            source=self.name,
            source_id=source_id,
            provenance={
                "source": self.name,
                "source_id": source_id,
                "api_url": api_url,
                "record_url": record_url,
                "retrieved_at": retrieved,
                "lookup": {"kind": lookup_kind, "value": lookup_value, "limit": limit},
                "source_payload": payload,
                "normalization": "direct_fields_only",
            },
            metadata_warnings=list(warnings),
            metadata_quality={"normalization": "direct_fields_only"},
            **fields,
        )
        if source_metadata:
            record["source_metadata"] = dict(source_metadata)
        record["source_url"] = api_url
        record["retrieved_at"] = retrieved
        return validate_paper(record, strict_doi=False, strict_url=False, source=self.name)

    def lookup_doi(self, doi: str, *, limit: int = 5) -> list[dict[str, Any]]:
        return self.lookup(doi=doi, limit=limit)

    def lookup_title(self, title: str, *, limit: int = 5) -> list[dict[str, Any]]:
        return self.lookup(title=title, limit=limit)

    def search(self, query: str, *, limit: int = 5) -> list[dict[str, Any]]:
        return self.lookup(query=query, limit=limit)

    def lookup(
        self,
        *,
        doi: str | None = None,
        title: str | None = None,
        query: str | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        supplied = [(kind, value) for kind, value in (("doi", doi), ("title", title), ("query", query)) if value is not None]
        if len(supplied) != 1:
            raise DataValidationError("Supply exactly one of doi, title, or query")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
            raise DataValidationError("limit must be an integer between 1 and 100")
        kind, raw_value = supplied[0]
        if not isinstance(raw_value, str) or not raw_value.strip():
            raise DataValidationError(f"{kind} lookup requires a non-empty string")
        value = raw_value.strip()
        if kind == "doi":
            from ..records import normalize_doi

            normalized = normalize_doi(value, strict=False)
            if normalized is None or not normalized:
                raise DataValidationError("doi lookup requires a non-empty DOI")
            value = normalized
        responses = self._fetch(kind, value, limit)
        retrieved_at = utc_now()
        papers: list[dict[str, Any]] = []
        for response in responses:
            try:
                normalized = self.normalize(
                    response.payload,
                    api_url=response.api_url,
                    source_id=response.source_id,
                    lookup_kind=kind,
                    lookup_value=value,
                    limit=limit,
                    retrieved_at=retrieved_at,
                )
            except LiteratureSourceError:
                raise
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                raise MalformedMetadataError(
                    f"source response could not be normalized ({type(exc).__name__}): {exc}",
                    source=self.name,
                    source_url=response.api_url,
                    details=response.payload,
                ) from exc
            if not isinstance(normalized, list):
                raise MalformedMetadataError(
                    "adapter normalization must return a list",
                    source=self.name,
                    source_url=response.api_url,
                )
            papers.extend(normalized)
        return papers[:limit]


__all__ = ["LiteratureSourceAdapter", "RateLimiter", "SourceResponse"]
