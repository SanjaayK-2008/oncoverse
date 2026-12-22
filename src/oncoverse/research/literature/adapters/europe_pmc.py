from __future__ import annotations

from typing import Any

from ..exceptions import MalformedMetadataError
from ._util import html_to_text, nested, quote_search_value
from .base import LiteratureSourceAdapter, SourceResponse


class EuropePMCAdapter(LiteratureSourceAdapter):
    """Europe PMC public REST search API using core metadata records."""

    name = "europepmc"
    base_url = "https://www.ebi.ac.uk/europepmc/webservices/rest"
    default_rate_limit_seconds = 0.1

    def _fetch(self, kind: str, value: str, limit: int) -> list[SourceResponse]:
        if kind == "doi":
            query = f"DOI:{quote_search_value(value)}"
        elif kind == "title":
            query = f"TITLE:{quote_search_value(value)}"
        else:
            query = value
        params = {"query": query, "format": "json", "resultType": "core", "pageSize": limit}
        response = self._request("GET", f"{self.base_url}/search", params=params)
        payload = self._decode_json(response)
        results = nested(payload, "resultList", "result")
        if not isinstance(results, list):
            raise MalformedMetadataError(
                "Europe PMC response has no resultList.result array",
                source=self.name,
                source_url=str(response.url),
                details=payload,
            )
        return [SourceResponse(item, str(response.url), item.get("id") if isinstance(item, dict) else None) for item in results if isinstance(item, dict)]

    @staticmethod
    def _authors(result: dict[str, Any]) -> list[str]:
        author_list = result.get("authorList")
        if isinstance(author_list, dict):
            author_list = author_list.get("author")
        if isinstance(author_list, list):
            names: list[str] = []
            for author in author_list:
                value = author.get("fullName") if isinstance(author, dict) else author
                if isinstance(value, str) and value.strip():
                    names.append(value.strip())
            if names:
                return names
        author_string = result.get("authorString")
        return [author_string.strip()] if isinstance(author_string, str) and author_string.strip() else []

    @staticmethod
    def _keywords(result: dict[str, Any]) -> list[str]:
        keyword_list = result.get("keywordList")
        if isinstance(keyword_list, dict):
            keyword_list = keyword_list.get("keyword")
        if not isinstance(keyword_list, list):
            return []
        keywords: list[str] = []
        for keyword in keyword_list:
            value = keyword.get("name") or keyword.get("keyword") if isinstance(keyword, dict) else keyword
            if isinstance(value, str) and value.strip():
                keywords.append(value.strip())
        return keywords

    @staticmethod
    def _record_url(result: dict[str, Any]) -> str | None:
        urls = nested(result, "fullTextUrlList", "fullTextUrl", default=[])
        if isinstance(urls, dict):
            urls = [urls]
        if isinstance(urls, list):
            for item in urls:
                if isinstance(item, dict) and item.get("documentStyle") == "html" and isinstance(item.get("url"), str):
                    return item["url"]
            for item in urls:
                if isinstance(item, dict) and isinstance(item.get("url"), str):
                    return item["url"]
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
            raise ValueError("Europe PMC result must be an object")
        url = self._record_url(payload)
        metadata = {
            "source": payload.get("source"),
            "pmid": payload.get("pmid"),
            "pmcid": payload.get("pmcid"),
            "author_string": payload.get("authorString"),
            "journal_info": payload.get("journalInfo"),
            "publication_types": payload.get("pubTypeList"),
            "mesh_terms": payload.get("meshHeadingList"),
            "full_text_urls": payload.get("fullTextUrlList"),
            "is_open_access": payload.get("isOpenAccess"),
            "cited_by_count": payload.get("citedByCount"),
        }
        return [self._paper(
            payload,
            api_url=api_url,
            source_id=source_id or payload.get("id"),
            lookup_kind=lookup_kind,
            lookup_value=lookup_value,
            limit=limit,
            retrieved_at=retrieved_at,
            title=payload.get("title"),
            authors=self._authors(payload),
            year=payload.get("pubYear"),
            venue=nested(payload, "journalInfo", "journal", "title") or payload.get("journalTitle"),
            doi=payload.get("doi"),
            url=url,
            abstract=html_to_text(payload.get("abstractText")),
            keywords=self._keywords(payload),
            record_url=url,
            source_metadata=metadata,
        )]


__all__ = ["EuropePMCAdapter", "EuropePmcAdapter", "EuropePMCLiteratureAdapter"]

EuropePmcAdapter = EuropePMCAdapter
EuropePMCLiteratureAdapter = EuropePMCAdapter
