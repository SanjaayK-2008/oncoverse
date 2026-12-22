from __future__ import annotations

import re
from typing import Any
from xml.etree import ElementTree as ET

from ..exceptions import MalformedMetadataError
from ..records import clean_text
from ._util import quote_search_value
from .base import LiteratureSourceAdapter, SourceResponse


def _tag(element: ET.Element) -> str:
    return element.tag.rsplit("}", 1)[-1]


def _find(element: ET.Element | None, name: str) -> ET.Element | None:
    if element is None:
        return None
    return next((child for child in element if _tag(child) == name), None)


def _text(element: ET.Element | None) -> str | None:
    if element is None:
        return None
    value = clean_text("".join(element.itertext()))
    return value or None


class ArxivAdapter(LiteratureSourceAdapter):
    """arXiv public Atom API. The default three-second interval follows its guidance."""

    name = "arxiv"
    base_url = "https://export.arxiv.org/api/query"
    default_rate_limit_seconds = 3.0

    def __init__(self, **kwargs: Any) -> None:
        headers = dict(kwargs.pop("headers", {}) or {})
        headers.setdefault("Accept", "application/atom+xml")
        super().__init__(headers=headers, **kwargs)

    def _fetch(self, kind: str, value: str, limit: int) -> list[SourceResponse]:
        if kind == "doi":
            prefix = "all"
        elif kind == "title":
            prefix = "ti"
        else:
            prefix = "all"
        params = {"search_query": f"{prefix}:{quote_search_value(value)}", "start": 0, "max_results": limit}
        response = self._request("GET", self.base_url, params=params, headers={"Accept": "application/atom+xml"})
        return [SourceResponse(response.text, str(response.url))]

    @staticmethod
    def _authors(entry: ET.Element) -> list[str]:
        names: list[str] = []
        for author in entry:
            if _tag(author) == "author":
                name = _text(_find(author, "name"))
                if name:
                    names.append(name)
        return names

    @staticmethod
    def _doi(entry: ET.Element) -> str | None:
        for link in entry:
            if _tag(link) == "link" and link.attrib.get("title", "").lower() == "doi":
                href = link.attrib.get("href")
                if href:
                    return href
        return None

    @staticmethod
    def _url(entry: ET.Element) -> tuple[str | None, str | None]:
        identifier = _text(_find(entry, "id"))
        alternate = None
        for link in entry:
            if _tag(link) == "link" and link.attrib.get("rel") == "alternate":
                alternate = link.attrib.get("href")
                if alternate:
                    break
        return alternate or identifier, identifier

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
        if not isinstance(payload, str):
            raise ValueError("arXiv payload must be Atom XML text")
        try:
            root = ET.fromstring(payload)
        except ET.ParseError as exc:
            raise MalformedMetadataError(
                "arXiv returned malformed Atom XML",
                source=self.name,
                source_url=api_url,
                details=payload[:1000],
            ) from exc
        papers: list[dict[str, Any]] = []
        for entry in root.iter():
            if _tag(entry) != "entry":
                continue
            published = _text(_find(entry, "published")) or _text(_find(entry, "updated"))
            year_match = re.match(r"^(\d{4})", published or "")
            url, identifier = self._url(entry)
            categories = [item.attrib["term"] for item in entry if _tag(item) == "category" and item.attrib.get("term")]
            primary_category = next((
                item.attrib.get("term") for item in entry
                if _tag(item) == "category"
                and any(key.rsplit("}", 1)[-1] == "primary_category" and value.lower() == "yes" for key, value in item.attrib.items())
            ), None)
            papers.append(self._paper(
                payload,
                api_url=api_url,
                source_id=source_id or identifier,
                lookup_kind=lookup_kind,
                lookup_value=lookup_value,
                limit=limit,
                retrieved_at=retrieved_at,
                title=_text(_find(entry, "title")),
                authors=self._authors(entry),
                year=year_match.group(1) if year_match else None,
                venue=_text(_find(entry, "journal_ref")),
                doi=self._doi(entry),
                url=url,
                abstract=_text(_find(entry, "summary")),
                keywords=[],
                record_url=identifier,
                source_metadata={
                    "categories": categories,
                    "primary_category": primary_category,
                    "journal_ref": _text(_find(entry, "journal_ref")),
                    "comment": _text(_find(entry, "comment")),
                    "published": published,
                    "updated": _text(_find(entry, "updated")),
                },
            ))
        return papers[:limit]


__all__ = ["ArxivAdapter", "ArXivAdapter", "ArxivLiteratureAdapter"]

ArXivAdapter = ArxivAdapter
ArxivLiteratureAdapter = ArxivAdapter
