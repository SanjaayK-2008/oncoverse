from __future__ import annotations

from typing import Any
from urllib.parse import quote

from ....core.exceptions import ConfigurationError
from ._util import nested
from .base import LiteratureSourceAdapter, SourceResponse


class SemanticScholarAdapter(LiteratureSourceAdapter):
    """Semantic Scholar Graph API; public requests work without an API key."""

    name = "semantic_scholar"
    base_url = "https://api.semanticscholar.org/graph/v1"
    default_rate_limit_seconds = 1.0
    paper_fields = (
        "paperId,title,authors,year,venue,externalIds,url,abstract,fieldsOfStudy,"
        "publicationTypes,publicationVenue,openAccessPdf"
    )

    def __init__(self, *, api_key: str | None = None, **kwargs: Any) -> None:
        if api_key is not None and (not isinstance(api_key, str) or not api_key.strip()):
            raise ConfigurationError("Semantic Scholar api_key must be a non-empty string")
        self.api_key = api_key.strip() if isinstance(api_key, str) else None
        headers = dict(kwargs.pop("headers", {}) or {})
        headers.setdefault("Accept", "application/json")
        if self.api_key:
            headers.setdefault("x-api-key", self.api_key)
        super().__init__(headers=headers, **kwargs)

    def _fetch(self, kind: str, value: str, limit: int) -> list[SourceResponse]:
        if kind == "doi":
            url = f"{self.base_url}/paper/DOI:{quote(value, safe='')}"
            response = self._request("GET", url, params={"fields": self.paper_fields})
            payload = self._decode_json(response)
            if not isinstance(payload, dict):
                return []
            return [SourceResponse(payload, str(response.url), payload.get("paperId"))]
        params = {"query": value, "limit": limit, "fields": self.paper_fields}
        response = self._request("GET", f"{self.base_url}/paper/search", params=params)
        payload = self._decode_json(response)
        data = nested(payload, "data", default=[])
        if not isinstance(data, list):
            return []
        return [SourceResponse(item, str(response.url), item.get("paperId") if isinstance(item, dict) else None) for item in data if isinstance(item, dict)]

    @staticmethod
    def _authors(paper: dict[str, Any]) -> list[str]:
        authors: list[str] = []
        for author in paper.get("authors") or []:
            if isinstance(author, dict):
                name = author.get("name")
            else:
                name = author
            if isinstance(name, str) and name.strip():
                authors.append(name.strip())
        return authors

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
            raise ValueError("Semantic Scholar paper must be an object")
        external_ids = payload.get("externalIds") if isinstance(payload.get("externalIds"), dict) else {}
        venue = payload.get("venue") or nested(payload, "publicationVenue", "name")
        url = payload.get("url")
        metadata = {
            "fields_of_study": payload.get("fieldsOfStudy"),
            "publication_types": payload.get("publicationTypes"),
            "publication_venue": payload.get("publicationVenue"),
            "external_ids": external_ids,
            "open_access_pdf": payload.get("openAccessPdf"),
        }
        return [self._paper(
            payload,
            api_url=api_url,
            source_id=source_id or payload.get("paperId"),
            lookup_kind=lookup_kind,
            lookup_value=lookup_value,
            limit=limit,
            retrieved_at=retrieved_at,
            title=payload.get("title"),
            authors=self._authors(payload),
            year=payload.get("year"),
            venue=venue,
            doi=external_ids.get("DOI"),
            url=url,
            abstract=payload.get("abstract"),
            keywords=[],
            record_url=url,
            source_metadata=metadata,
        )]


__all__ = ["SemanticScholarAdapter", "SemanticScholarLiteratureAdapter"]

SemanticScholarLiteratureAdapter = SemanticScholarAdapter
