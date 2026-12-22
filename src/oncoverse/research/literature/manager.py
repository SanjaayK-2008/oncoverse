from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

from ...core.exceptions import DataValidationError, RegistryError
from ..store import ResearchStore
from .adapters.base import LiteratureSourceAdapter
from .comparison import DIMENSION_FIELDS, compare_papers
from .records import normalize_doi, validate_finding, validate_paper

PAPER_COLLECTION = "papers"
FINDING_COLLECTION = "literature_findings"
TARGET_TYPES = {
    "research_question": "research_question",
    "research_questions": "research_question",
    "rq": "research_question",
    "hypothesis": "hypothesis",
    "hypotheses": "hypothesis",
    "method": "method",
    "methods": "method",
    "protocol": "method",
    "experiment": "experiment",
    "experiments": "experiment",
    "result": "result",
    "results": "result",
}
PROTECTED_PAPER_FIELDS = {
    "id", "record_type", "version", "history", "created_at", "updated_at", "provenance",
    "source", "source_id", "findings", "links",
}
PROTECTED_FINDING_FIELDS = {
    "id", "record_type", "paper_id", "version", "history", "created_at", "updated_at", "links",
}


def _positive_limit(limit: int | None) -> int | None:
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise DataValidationError("limit must be a positive integer")
    return limit


def _target(target_type: str, target_id: str) -> dict[str, str]:
    if not isinstance(target_type, str):
        raise DataValidationError("Link target type must be a string")
    normalized = target_type.strip().lower().replace("-", "_").replace(" ", "_")
    if normalized not in TARGET_TYPES:
        raise DataValidationError("Link target type must be research_question, hypothesis, method, experiment, or result")
    if not isinstance(target_id, str) or not target_id.strip():
        raise DataValidationError("Link target ID must be a non-empty string")
    return {"type": TARGET_TYPES[normalized], "id": target_id.strip()}


def _matches_filter(value: Any, expected: str, *, substring: bool = True) -> bool:
    if isinstance(value, list):
        return any(_matches_filter(item, expected, substring=substring) for item in value)
    if isinstance(value, Mapping):
        return any(_matches_filter(item, expected, substring=substring) for item in value.values())
    if value is None:
        return False
    actual = str(value).casefold()
    query = expected.casefold()
    return query in actual if substring else actual == query


class LiteratureManager:
    """Versioned paper records, findings, source imports, and literature links."""

    def __init__(self, root_or_store: str | Path | ResearchStore) -> None:
        if isinstance(root_or_store, ResearchStore):
            self.store = root_or_store
        else:
            self.store = ResearchStore(root_or_store)

    def add_manual(self, paper: Mapping[str, Any], *, identifier: str | None = None) -> dict[str, Any]:
        if not isinstance(paper, Mapping):
            raise DataValidationError("Manual paper record must be a mapping")
        record = deepcopy(dict(paper))
        record["source"] = "manual"
        supplied_provenance = record.get("provenance", {})
        if supplied_provenance is None:
            supplied_provenance = {}
        if not isinstance(supplied_provenance, Mapping):
            raise DataValidationError("paper.provenance must be a mapping")
        provenance = deepcopy(dict(supplied_provenance))
        provenance["source"] = "manual"
        provenance.setdefault("recorded_at", record.get("recorded_at"))
        if provenance.get("recorded_at") is None:
            provenance.pop("recorded_at", None)
        record["provenance"] = provenance
        record["metadata_quality"] = {**(record.get("metadata_quality") or {}), "normalization": "manual_fields_only"}
        normalized = validate_paper(record, strict_doi=True, strict_url=True, source="manual")
        return self.store.create(PAPER_COLLECTION, normalized, identifier=identifier)

    add_paper = add_manual
    create_paper = add_manual

    def import_external(self, paper: Mapping[str, Any], *, identifier: str | None = None) -> dict[str, Any]:
        if not isinstance(paper, Mapping):
            raise DataValidationError("External paper record must be a mapping")
        record = deepcopy(dict(paper))
        provenance = record.get("provenance")
        if not isinstance(provenance, Mapping):
            raise DataValidationError("External paper records require provenance")
        if "source_payload" not in provenance:
            raise DataValidationError("External paper records require the untouched source payload in provenance")
        if not isinstance(record.get("source"), str) or not record["source"].strip():
            raise DataValidationError("External paper records require a source name")
        if not isinstance(provenance.get("api_url"), str) or not provenance["api_url"].strip():
            raise DataValidationError("External paper records require the source API URL in provenance")
        normalized = validate_paper(record, strict_doi=False, strict_url=False)
        return self.store.create(PAPER_COLLECTION, normalized, identifier=identifier)

    import_paper = import_external

    def search_source(self, adapter: LiteratureSourceAdapter, **lookup: Any) -> list[dict[str, Any]]:
        if not isinstance(adapter, LiteratureSourceAdapter):
            raise DataValidationError("adapter must implement LiteratureSourceAdapter")
        return adapter.lookup(**lookup)

    def get_paper(self, paper_id: str) -> dict[str, Any]:
        return self.store.get(PAPER_COLLECTION, paper_id)

    get = get_paper

    def get_history(self, paper_id: str) -> list[dict[str, Any]]:
        return deepcopy(self.get_paper(paper_id).get("history", []))

    def update_paper(
        self,
        paper_id: str,
        changes: Mapping[str, Any],
        *,
        expected_version: int | None = None,
        message: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(changes, Mapping):
            raise DataValidationError("Paper changes must be a mapping")
        protected = PROTECTED_PAPER_FIELDS.intersection(changes)
        if protected:
            raise DataValidationError("Paper fields managed by the literature subsystem cannot be replaced: " + ", ".join(sorted(protected)))
        current = self.get_paper(paper_id)
        merged = deepcopy(dict(current))
        merged.update(deepcopy(dict(changes)))
        normalized = validate_paper(
            merged,
            strict_doi=current.get("source") == "manual",
            strict_url=current.get("source") == "manual",
        )
        changes_only = {key: value for key, value in normalized.items() if key not in {"id", "version", "created_at", "updated_at", "history"}}
        return self.store.update(
            PAPER_COLLECTION,
            paper_id,
            changes_only,
            expected_version=expected_version,
            message=message or "Updated paper",
        )

    def list_papers(
        self,
        *,
        project_id: str | None = None,
        status: str | None = None,
        tags: list[str] | None = None,
        source: str | None = None,
        year: int | tuple[int, int] | None = None,
        year_min: int | None = None,
        year_max: int | None = None,
        author: str | None = None,
        venue: str | None = None,
        doi: str | None = None,
        keyword: str | None = None,
        dataset: str | None = None,
        methodology: str | None = None,
        architecture: str | None = None,
        research_task: str | None = None,
        relevance: str | None = None,
        has_findings: bool | None = None,
        limit: int | None = None,
        include_history: bool = True,
    ) -> list[dict[str, Any]]:
        _positive_limit(limit)
        if year is not None:
            if isinstance(year, tuple) and len(year) == 2:
                year_min, year_max = year
            elif isinstance(year, int) and not isinstance(year, bool):
                year_min = year_max = year
            else:
                raise DataValidationError("year must be an integer or an inclusive (min, max) tuple")
        for label, value in (("year_min", year_min), ("year_max", year_max)):
            if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
                raise DataValidationError(f"{label} must be an integer")
        if year_min is not None and year_max is not None and year_min > year_max:
            raise DataValidationError("year_min cannot exceed year_max")
        filters = {
            "author": ("authors", author),
            "venue": ("venue", venue),
            "keyword": ("keywords", keyword),
            "dataset": ("dataset", dataset),
            "methodology": ("methodology", methodology),
            "architecture": ("architecture", architecture),
            "research_task": ("research_task", research_task),
            "relevance": ("relevance", relevance),
        }
        for label, (_, value) in filters.items():
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise DataValidationError(f"{label} filter must be a non-empty string")
        canonical_doi = normalize_doi(doi) if doi is not None else None
        records = self.store.list(PAPER_COLLECTION, project_id=project_id, status=status, tags=tags)
        result: list[dict[str, Any]] = []
        for record in records:
            if source is not None and str(record.get("source", "")).casefold() != source.casefold():
                continue
            record_year = record.get("year")
            if year_min is not None and (record_year is None or record_year < year_min):
                continue
            if year_max is not None and (record_year is None or record_year > year_max):
                continue
            if canonical_doi is not None and record.get("doi") != canonical_doi:
                continue
            if has_findings is not None and bool(record.get("findings")) != has_findings:
                continue
            if any(not _matches_filter(record.get(field), value) for field, value in filters.values() if value is not None):
                continue
            if not include_history:
                record = {key: value for key, value in record.items() if key != "history"}
            result.append(record)
        return result[:limit] if limit is not None else result

    filter_papers = list_papers

    def search(
        self,
        query: str,
        *,
        project_id: str | None = None,
        status: str | None = None,
        tags: list[str] | None = None,
        limit: int | None = 20,
    ) -> list[dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            raise DataValidationError("Search query must be a non-empty string")
        _positive_limit(limit)
        terms = query.casefold().split()
        fields = (
            "title", "authors", "year", "venue", "doi", "url", "abstract", "keywords",
            "research_task", "dataset", "methodology", "architecture", "baseline", "metrics",
            "results", "limitations", "notes", "relevance", "modality", "training", "evaluation",
            "reproducibility", "research_gap",
        )
        scored: list[tuple[int, int, str, dict[str, Any]]] = []
        for paper in self.list_papers(project_id=project_id, status=status, tags=tags, include_history=False):
            values = {field: paper.get(field) for field in fields}
            blob_parts = [str(value).casefold() for value in values.values() if value is not None]
            blob = " ".join(blob_parts)
            if not all(term in blob for term in terms):
                continue
            score = 0
            title = str(values["title"]).casefold()
            for term in terms:
                score += blob.count(term)
                if term in title:
                    score += 5
            if query.casefold() in title:
                score += 10
            scored.append((-score, -int(paper.get("year") or 0), title, paper))
        scored.sort(key=lambda item: item[:3])
        papers = [item[3] for item in scored]
        return papers[:limit] if limit is not None else papers

    def compare(
        self,
        paper_ids: list[str],
        *,
        dimensions: list[str] | None = None,
    ) -> dict[str, Any]:
        if not isinstance(paper_ids, list) or not paper_ids:
            raise DataValidationError("compare requires a non-empty list of paper IDs")
        return compare_papers([self.get_paper(paper_id) for paper_id in paper_ids], dimensions=dimensions)

    compare_papers = compare

    def add_finding(
        self,
        paper_id: str,
        finding: Mapping[str, Any],
        *,
        identifier: str | None = None,
    ) -> dict[str, Any]:
        paper = self.get_paper(paper_id)
        record = deepcopy(dict(finding))
        record["paper_id"] = paper_id
        normalized = validate_finding(record)
        created = self.store.create(FINDING_COLLECTION, normalized, identifier=identifier)
        finding_ids = list(paper.get("findings", []))
        if any(isinstance(item, Mapping) and item.get("finding_id") == created["id"] for item in finding_ids):
            raise RegistryError(f"Finding already linked to paper: {created['id']}")
        finding_ids.append(created["id"])
        self.store.update(
            PAPER_COLLECTION,
            paper_id,
            {"findings": finding_ids},
            expected_version=int(paper.get("version", 1)),
            message=f"Added literature finding {created['id']}",
        )
        return created

    record_finding = add_finding

    def get_finding(self, finding_id: str) -> dict[str, Any]:
        return self.store.get(FINDING_COLLECTION, finding_id)

    def list_findings(
        self,
        *,
        paper_id: str | None = None,
        target_type: str | None = None,
        relation: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        _positive_limit(limit)
        canonical_type = _target(target_type, "filter")["type"] if target_type is not None else None
        records = self.store.list(FINDING_COLLECTION)
        result = []
        for record in records:
            if paper_id is not None and record.get("paper_id") != paper_id:
                continue
            links = record.get("links", [])
            if canonical_type is not None and not any(link.get("type") == canonical_type for link in links):
                continue
            if relation is not None and not any(link.get("relation") == relation for link in links):
                continue
            result.append(record)
        return result[:limit] if limit is not None else result

    def update_finding(
        self,
        finding_id: str,
        changes: Mapping[str, Any],
        *,
        expected_version: int | None = None,
        message: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(changes, Mapping):
            raise DataValidationError("Finding changes must be a mapping")
        protected = PROTECTED_FINDING_FIELDS.intersection(changes)
        if protected:
            raise DataValidationError("Managed finding fields cannot be replaced: " + ", ".join(sorted(protected)))
        current = self.get_finding(finding_id)
        merged = deepcopy(current)
        merged.update(deepcopy(dict(changes)))
        normalized = validate_finding(merged)
        changes_only = {key: value for key, value in normalized.items() if key not in {"id", "version", "created_at", "updated_at", "history"}}
        return self.store.update(
            FINDING_COLLECTION,
            finding_id,
            changes_only,
            expected_version=expected_version,
            message=message or "Updated literature finding",
        )

    def link_finding(
        self,
        finding_id: str,
        *,
        target_type: str,
        target_id: str,
        relation: str,
        expected_version: int | None = None,
    ) -> dict[str, Any]:
        finding = self.get_finding(finding_id)
        self.get_paper(finding["paper_id"])
        target = _target(target_type, target_id)
        return self.store.link(
            FINDING_COLLECTION,
            finding_id,
            relation,
            target,
            expected_version=expected_version,
        )

    def unlink_finding(
        self,
        finding_id: str,
        *,
        target_type: str,
        target_id: str,
        relation: str,
        expected_version: int | None = None,
    ) -> dict[str, Any]:
        finding = self.get_finding(finding_id)
        target = _target(target_type, target_id)
        item = {"relation": relation.strip(), **target}
        links = [link for link in finding.get("links", []) if link != item]
        return self.store.update(
            FINDING_COLLECTION,
            finding_id,
            {"links": links},
            expected_version=expected_version,
            message="Unlinked literature finding",
        )

    def link_paper(
        self,
        paper_id: str,
        *,
        target_type: str,
        target_id: str,
        relation: str,
        expected_version: int | None = None,
    ) -> dict[str, Any]:
        self.get_paper(paper_id)
        return self.store.link(
            PAPER_COLLECTION,
            paper_id,
            relation,
            _target(target_type, target_id),
            expected_version=expected_version,
        )

    def unlink_paper(
        self,
        paper_id: str,
        *,
        target_type: str,
        target_id: str,
        relation: str,
        expected_version: int | None = None,
    ) -> dict[str, Any]:
        paper = self.get_paper(paper_id)
        item = {"relation": relation.strip(), **_target(target_type, target_id)}
        links = [link for link in paper.get("links", []) if link != item]
        return self.store.update(
            PAPER_COLLECTION,
            paper_id,
            {"links": links},
            expected_version=expected_version,
            message="Unlinked paper",
        )

    def findings_for_target(
        self,
        target_type: str,
        target_id: str,
        *,
        relation: str | None = None,
    ) -> list[dict[str, Any]]:
        target = _target(target_type, target_id)
        result = []
        for finding in self.store.list(FINDING_COLLECTION):
            for link in finding.get("links", []):
                if link.get("type") == target["type"] and link.get("id") == target["id"]:
                    if relation is None or link.get("relation") == relation:
                        result.append(finding)
                        break
        return result


__all__ = ["FINDING_COLLECTION", "PAPER_COLLECTION", "TARGET_TYPES", "LiteratureManager"]
