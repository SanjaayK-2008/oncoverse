from __future__ import annotations

import re
from typing import Any, Mapping
from xml.etree import ElementTree as ET

from ....core.exceptions import ConfigurationError
from ..exceptions import LiteratureSourceError, MalformedMetadataError
from ..records import clean_text
from ._util import nested, quote_search_value
from .base import LiteratureSourceAdapter, SourceResponse


def _tag(element: ET.Element) -> str:
    return element.tag.rsplit("}", 1)[-1]


def _find(element: ET.Element, path: str) -> ET.Element | None:
    current = element
    for name in path.split("/"):
        current = next((child for child in current if _tag(child) == name), None)  # type: ignore[assignment]
        if current is None:
            return None
    return current


def _node_text(element: ET.Element | None) -> str | None:
    if element is None:
        return None
    text = clean_text("".join(element.itertext()))
    return text or None


class PubMedAdapter(LiteratureSourceAdapter):
    """NCBI PubMed E-utilities (public search followed by XML efetch)."""

    name = "pubmed"
    base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    default_rate_limit_seconds = 0.34

    def __init__(self, *, tool_name: str = "OncoVerse", email: str | None = None, **kwargs: Any) -> None:
        if not isinstance(tool_name, str) or not tool_name.strip() or "\n" in tool_name or "\r" in tool_name:
            raise ConfigurationError("PubMed tool_name must be a non-empty single-line string")
        if email is not None and (not isinstance(email, str) or "@" not in email):
            raise ConfigurationError("PubMed email must be an email address")
        self.tool_name = tool_name.strip()
        self.email = email.strip() if isinstance(email, str) else None
        headers = dict(kwargs.pop("headers", {}) or {})
        headers.setdefault("Accept", "application/xml")
        super().__init__(headers=headers, **kwargs)

    def _params(self) -> dict[str, str]:
        params = {"tool": self.tool_name}
        if self.email:
            params["email"] = self.email
        return params

    def _fetch(self, kind: str, value: str, limit: int) -> list[SourceResponse]:
        if kind == "doi":
            term = f"{quote_search_value(value)}[doi]"
        elif kind == "title":
            term = f"{quote_search_value(value)}[Title]"
        else:
            term = value
        params = {"db": "pubmed", "term": term, "retmode": "json", "retmax": limit, **self._params()}
        search_response = self._request("GET", f"{self.base_url}/esearch.fcgi", params=params)
        search_payload = self._decode_json(search_response)
        result = nested(search_payload, "esearchresult")
        if not isinstance(result, dict):
            raise MalformedMetadataError(
                "PubMed search response has no esearchresult object",
                source=self.name,
                source_url=str(search_response.url),
                details=search_payload,
            )
        if result.get("errorlist"):
            raise LiteratureSourceError(
                "PubMed rejected the search query",
                source=self.name,
                source_url=str(search_response.url),
                details=result.get("errorlist"),
            )
        ids = result.get("idlist", [])
        if not isinstance(ids, list) or any(not isinstance(item, str) for item in ids):
            raise MalformedMetadataError(
                "PubMed search returned malformed identifiers",
                source=self.name,
                source_url=str(search_response.url),
                details=search_payload,
            )
        if not ids:
            return []
        fetch_params = {"db": "pubmed", "id": ",".join(ids), "retmode": "xml", **self._params()}
        fetch_response = self._request("GET", f"{self.base_url}/efetch.fcgi", params=fetch_params)
        payload = {
            "raw_xml": fetch_response.text,
            "search_url": str(search_response.url),
            "search_payload": search_payload,
        }
        return [SourceResponse(payload, str(fetch_response.url))]

    @staticmethod
    def _authors(article: ET.Element) -> list[str]:
        author_list = _find(article, "MedlineCitation/Article/AuthorList")
        if author_list is None:
            return []
        authors: list[str] = []
        for author in author_list:
            if _tag(author) != "Author":
                continue
            collective = _node_text(_find(author, "CollectiveName"))
            if collective:
                authors.append(collective)
                continue
            last = _node_text(_find(author, "LastName"))
            initials = _node_text(_find(author, "Initials"))
            fore = _node_text(_find(author, "ForeName"))
            if last:
                authors.append(f"{last}, {initials or fore}" if initials or fore else last)
            elif fore:
                authors.append(fore)
        return authors

    @staticmethod
    def _year(article: ET.Element) -> Any:
        pub_date = _find(article, "MedlineCitation/Article/Journal/JournalIssue/PubDate")
        if pub_date is not None:
            year = _node_text(next((child for child in pub_date if _tag(child) == "Year"), None))
            if year:
                return year
            medline = _node_text(next((child for child in pub_date if _tag(child) == "MedlineDate"), None))
            if medline:
                match = re.match(r"^(\d{4})", medline)
                if match:
                    return match.group(1)
        article_date = _find(article, "MedlineCitation/Article/ArticleDate")
        return _node_text(_find(article_date, "Year")) if article_date is not None else None

    @staticmethod
    def _doi(article: ET.Element) -> str | None:
        for location in _find(article, "PubmedData/ArticleIdList"), _find(article, "MedlineCitation/Article/ELocationID"):
            if location is None:
                continue
            for item in location:
                id_type = item.attrib.get("IdType", item.attrib.get("EIdType", ""))
                if id_type.lower() == "doi":
                    value = _node_text(item)
                    if value:
                        return value
        return None

    @staticmethod
    def _abstract(article: ET.Element) -> str | None:
        abstract = _find(article, "MedlineCitation/Article/Abstract")
        if abstract is None:
            return None
        sections: list[str] = []
        for item in abstract:
            if _tag(item) != "AbstractText":
                continue
            text = _node_text(item)
            if not text:
                continue
            label = item.attrib.get("Label")
            sections.append(f"{label}: {text}" if label else text)
        return clean_text(" ".join(sections)) or None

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
        if not isinstance(payload, Mapping) or not isinstance(payload.get("raw_xml"), str):
            raise ValueError("PubMed payload must contain raw_xml")
        try:
            root = ET.fromstring(payload["raw_xml"])
        except ET.ParseError as exc:
            raise MalformedMetadataError(
                "PubMed returned malformed XML",
                source=self.name,
                source_url=api_url,
                details=payload,
            ) from exc
        papers: list[dict[str, Any]] = []
        for article in root.iter():
            if _tag(article) != "PubmedArticle":
                continue
            citation = _find(article, "MedlineCitation")
            if citation is None:
                continue
            pmid = _node_text(_find(citation, "PMID"))
            medline = citation
            article_node = _find(medline, "Article") if medline is not None else None
            if article_node is None:
                continue
            title = _node_text(_find(article_node, "ArticleTitle"))
            journal = _find(article_node, "Journal")
            venue = _node_text(_find(journal, "Title")) or _node_text(_find(journal, "ISOAbbreviation"))
            keywords = [
                text for text in (_node_text(item) for item in _find(medline, "KeywordList") or []) if text
            ]
            mesh_headings = _find(medline, "MeshHeadingList")
            mesh_terms = [
                text for text in (
                    _node_text(item) for item in (mesh_headings.iter() if mesh_headings is not None else [])
                    if _tag(item) == "DescriptorName"
                ) if text
            ]
            publication_types = [
                text for text in (_node_text(item) for item in _find(article_node, "PublicationTypeList") or []) if text
            ]
            record_url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else None
            paper = self._paper(
                payload,
                api_url=api_url,
                source_id=pmid,
                lookup_kind=lookup_kind,
                lookup_value=lookup_value,
                limit=limit,
                retrieved_at=retrieved_at,
                title=title,
                authors=self._authors(article),
                year=self._year(article),
                venue=venue,
                doi=self._doi(article),
                url=record_url,
                abstract=self._abstract(article),
                keywords=keywords,
                record_url=record_url,
                source_metadata={
                    "pmid": pmid,
                    "mesh_terms": mesh_terms,
                    "publication_types": publication_types,
                    "journal_iso_abbreviation": _node_text(_find(journal, "ISOAbbreviation")),
                    "search_url": payload.get("search_url"),
                    "source_record_xml": ET.tostring(article, encoding="unicode"),
                },
            )
            paper["provenance"]["search_url"] = payload.get("search_url")
            papers.append(paper)
        return papers[:limit]


__all__ = ["PubMedAdapter", "PubmedAdapter", "PubMedLiteratureAdapter"]

PubmedAdapter = PubMedAdapter
PubMedLiteratureAdapter = PubMedAdapter
