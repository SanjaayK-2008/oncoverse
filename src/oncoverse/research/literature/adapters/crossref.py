from __future__ import annotations

from typing import Any
from urllib.parse import quote

from ....core.exceptions import ConfigurationError
from ._util import html_to_text, nested
from .base import LiteratureSourceAdapter, SourceResponse


class CrossrefAdapter(LiteratureSourceAdapter):
    """Crossref public Works API; an optional ``mailto`` adds polite-pool contact metadata."""

    name = "crossref"
    base_url = "https://api.crossref.org"
    default_rate_limit_seconds = 0.05

    def __init__(self, *, mailto: str | None = None, **kwargs: Any) -> None:
        if mailto is not None and (not isinstance(mailto, str) or "@" not in mailto):
            raise ConfigurationError("Crossref mailto must be an email address")
        self.mailto = mailto.strip() if isinstance(mailto, str) else None
        headers = dict(kwargs.pop("headers", {}) or {})
        headers.setdefault("Accept", "application/json")
        super().__init__(headers=headers, **kwargs)

    def _params(self) -> dict[str, str]:
        return {"mailto": self.mailto} if self.mailto else {}

    def _fetch(self, kind: str, value: str, limit: int) -> list[SourceResponse]:
        if kind == "doi":
            url = f"{self.base_url}/works/{quote(value, safe='')}"
            params: dict[str, Any] | None = self._params()
            response = self._request("GET", url, params=params)
            payload = self._decode_json(response)
            message = nested(payload, "message")
            if not isinstance(message, dict):
                return []
            return [SourceResponse(message, str(response.url), value)]
        params = {"rows": limit, **self._params()}
        if kind == "title":
            params["query.title"] = value
        else:
            params["query"] = value
        response = self._request("GET", f"{self.base_url}/works", params=params)
        payload = self._decode_json(response)
        items = nested(payload, "message", "items", default=[])
        if not isinstance(items, list):
            return []
        return [SourceResponse(item, str(response.url), item.get("DOI") if isinstance(item, dict) else None) for item in items if isinstance(item, dict)]

    @staticmethod
    def _year(message: dict[str, Any]) -> Any:
        for key in ("published-print", "published-online", "issued"):
            parts = nested(message, key, "date-parts", default=[])
            if isinstance(parts, list) and parts and isinstance(parts[0], list) and parts[0]:
                return parts[0][0]
        return None

    @staticmethod
    def _authors(message: dict[str, Any]) -> list[str]:
        authors: list[str] = []
        for author in message.get("author") or []:
            if not isinstance(author, dict):
                continue
            family = author.get("family")
            given = author.get("given")
            name = author.get("name")
            if isinstance(name, str) and name.strip():
                authors.append(name.strip())
            elif isinstance(family, str):
                authors.append(f"{family.strip()}, {given.strip()}" if isinstance(given, str) and given.strip() else family.strip())
            elif isinstance(given, str):
                authors.append(given.strip())
        return authors

    @staticmethod
    def _venue(message: dict[str, Any]) -> Any:
        for key in ("container-title", "short-container-title"):
            values = message.get(key)
            if isinstance(values, list) and values and isinstance(values[0], str) and values[0].strip():
                return values[0]
        return None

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
        if not isinstance(payload, dict):
            raise ValueError("Crossref message must be an object")
        title_values = payload.get("title")
        title = title_values[0] if isinstance(title_values, list) and title_values else title_values
        keywords = payload.get("keyword")
        warnings: list[str] = []
        abstract = html_to_text(payload.get("abstract"))
        if payload.get("abstract") is not None and abstract is None:
            warnings.append("Abstract markup contained no readable text")
        metadata = {
            "publisher": payload.get("publisher"),
            "publication_type": payload.get("type"),
            "subjects": payload.get("subjects"),
            "language": payload.get("language"),
            "reference_count": payload.get("reference-count"),
            "is_referenced_by_count": payload.get("is-referenced-by-count"),
        }
        return [self._paper(
            payload,
            api_url=api_url,
            source_id=source_id or payload.get("DOI"),
            lookup_kind=lookup_kind,
            lookup_value=lookup_value,
            limit=limit,
            retrieved_at=retrieved_at,
            title=title,
            authors=self._authors(payload),
            year=self._year(payload),
            venue=self._venue(payload),
            doi=payload.get("DOI"),
            url=payload.get("URL"),
            abstract=abstract,
            keywords=keywords,
            record_url=payload.get("URL"),
            source_metadata=metadata,
            warnings=warnings,
        )]


__all__ = ["CrossrefAdapter", "CrossrefLiteratureAdapter"]

CrossrefLiteratureAdapter = CrossrefAdapter
