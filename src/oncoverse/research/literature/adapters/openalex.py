from __future__ import annotations

from typing import Any

from ....core.exceptions import ConfigurationError
from ._util import inverted_index_to_text, nested
from .base import LiteratureSourceAdapter, SourceResponse


class OpenAlexAdapter(LiteratureSourceAdapter):
    """OpenAlex public Works API; ``mailto`` is optional polite-pool metadata."""

    name = "openalex"
    base_url = "https://api.openalex.org"
    default_rate_limit_seconds = 0.1

    def __init__(self, *, mailto: str | None = None, **kwargs: Any) -> None:
        if mailto is not None and (not isinstance(mailto, str) or "@" not in mailto):
            raise ConfigurationError("OpenAlex mailto must be an email address")
        self.mailto = mailto.strip() if isinstance(mailto, str) else None
        super().__init__(**kwargs)

    def _fetch(self, kind: str, value: str, limit: int) -> list[SourceResponse]:
        if kind == "doi":
            filter_value = f"doi:{value}"
        elif kind == "title":
            filter_value = f"title.search:{value}"
        else:
            filter_value = f"search:{value}"
        params: dict[str, Any] = {"filter": filter_value, "per-page": limit}
        if self.mailto:
            params["mailto"] = self.mailto
        response = self._request("GET", f"{self.base_url}/works", params=params)
        payload = self._decode_json(response)
        results = nested(payload, "results", default=[])
        if not isinstance(results, list):
            return []
        return [SourceResponse(item, str(response.url), item.get("id") if isinstance(item, dict) else None) for item in results if isinstance(item, dict)]

    @staticmethod
    def _authors(work: dict[str, Any]) -> list[str]:
        names: list[str] = []
        for authorship in work.get("authorships") or []:
            if not isinstance(authorship, dict):
                continue
            name = nested(authorship, "author", "display_name")
            if isinstance(name, str) and name.strip():
                names.append(name.strip())
        return names

    @staticmethod
    def _location(work: dict[str, Any]) -> tuple[Any, Any]:
        primary = work.get("primary_location")
        locations = [primary] if isinstance(primary, dict) else []
        if isinstance(work.get("locations"), list):
            locations.extend(location for location in work["locations"] if isinstance(location, dict))
        for location in locations:
            venue = nested(location, "source", "display_name")
            url = location.get("landing_page_url")
            if venue or url:
                return venue, url
        oa_url = nested(work, "open_access", "oa_url")
        return None, oa_url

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
            raise ValueError("OpenAlex work must be an object")
        abstract, warnings = inverted_index_to_text(payload.get("abstract_inverted_index"))
        venue, url = self._location(payload)
        keywords: list[str] = []
        for keyword in payload.get("keywords") or []:
            if isinstance(keyword, dict):
                value = keyword.get("display_name")
            else:
                value = keyword
            if isinstance(value, str) and value.strip():
                keywords.append(value.strip())
        metadata = {
            "publication_type": payload.get("publication_type"),
            "type": payload.get("type"),
            "topics": payload.get("topics"),
            "concepts": payload.get("concepts"),
            "open_access": payload.get("open_access"),
            "cited_by_count": payload.get("cited_by_count"),
        }
        return [self._paper(
            payload,
            api_url=api_url,
            source_id=source_id or payload.get("id"),
            lookup_kind=lookup_kind,
            lookup_value=lookup_value,
            limit=limit,
            retrieved_at=retrieved_at,
            title=payload.get("title") or payload.get("display_name"),
            authors=self._authors(payload),
            year=payload.get("publication_year"),
            venue=venue,
            doi=payload.get("doi"),
            url=url,
            abstract=abstract,
            keywords=keywords,
            record_url=url,
            source_metadata=metadata,
            warnings=warnings,
        )]


__all__ = ["OpenAlexAdapter", "OpenAlexLiteratureAdapter"]

OpenAlexLiteratureAdapter = OpenAlexAdapter
