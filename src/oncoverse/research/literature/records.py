from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
import re
from typing import Any, Mapping
from urllib.parse import urlparse

from ...core.exceptions import DataValidationError
from ...utils.helpers import sanitize_for_json

PAPER_STATUSES = {"unreviewed", "screened", "included", "excluded", "archived"}
FINDING_STATUSES = {"recorded", "verified", "disputed", "archived"}
LIST_TEXT_FIELDS = (
    "authors", "keywords", "dataset", "methodology", "baseline", "limitations",
    "notes", "modality", "training", "evaluation", "research_gap", "tags",
)
OPTIONAL_TEXT_FIELDS = (
    "venue", "abstract", "research_task", "architecture", "relevance", "citation",
    "source_id", "project_id",
)
COMPARISON_FIELDS = (
    "authors", "year", "venue", "abstract", "keywords", "research_task", "dataset",
    "methodology", "architecture", "baseline", "metrics", "results", "limitations",
    "modality", "training", "evaluation", "reproducibility", "research_gap",
)
DOI_PATTERN = re.compile(r"^10\.\d{4,9}/\S+$", re.IGNORECASE)
DOI_URL_PATTERN = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi\s*:\s*)", re.IGNORECASE)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def clean_text(value: str) -> str:
    return " ".join(value.split())


def normalize_doi(value: Any, *, strict: bool = True) -> str | None:
    """Canonicalize only syntax supplied by a caller or source.

    Invalid source DOIs are retained verbatim (apart from surrounding whitespace)
    and flagged by the record validator. Invalid manual DOIs are rejected.
    """

    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if not isinstance(value, str):
        if strict:
            raise DataValidationError("paper.doi must be a string")
        return str(value)
    candidate = DOI_URL_PATTERN.sub("", value.strip()).strip()
    if not DOI_PATTERN.fullmatch(candidate):
        if strict:
            raise DataValidationError("paper.doi is not a syntactically valid DOI")
        return candidate
    return candidate.lower()


def normalize_url(value: Any, *, strict: bool = True) -> str | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if not isinstance(value, str):
        if strict:
            raise DataValidationError("paper.url must be a string")
        return str(value)
    candidate = value.strip()
    parsed = urlparse(candidate)
    valid = parsed.scheme.lower() in {"http", "https"} and bool(parsed.netloc)
    if not valid and strict:
        raise DataValidationError("paper.url must be an absolute HTTP or HTTPS URL")
    return candidate


def _optional_text(record: dict[str, Any], key: str) -> None:
    value = record.get(key)
    if value is None or (isinstance(value, str) and not value.strip()):
        record[key] = None
        return
    if not isinstance(value, str):
        raise DataValidationError(f"paper.{key} must be a string or null")
    record[key] = clean_text(value)


def _text_list(record: dict[str, Any], key: str, *, allow_single: bool = True) -> None:
    value = record.get(key)
    if value is None:
        record[key] = []
        return
    if isinstance(value, str) and allow_single:
        value = [value]
    if not isinstance(value, (list, tuple)):
        raise DataValidationError(f"paper.{key} must be a list of non-empty strings")
    result: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise DataValidationError(f"paper.{key} must contain only non-empty strings")
        result.append(clean_text(item))
    record[key] = result


def _authors(record: dict[str, Any]) -> None:
    value = record.get("authors")
    if value is None:
        record["authors"] = []
        return
    if isinstance(value, (str, Mapping)):
        value = [value]
    if not isinstance(value, (list, tuple)):
        raise DataValidationError("paper.authors must be a list of names")
    authors: list[str] = []
    for item in value:
        if isinstance(item, Mapping):
            item = item.get("name") or item.get("display_name") or item.get("fullName")
        if not isinstance(item, str) or not item.strip():
            raise DataValidationError("paper.authors must contain only named authors")
        authors.append(clean_text(item))
    record["authors"] = authors


def _year(record: dict[str, Any], *, strict: bool) -> None:
    value = record.get("year")
    if value is None or (isinstance(value, str) and not value.strip()):
        record["year"] = None
        return
    if isinstance(value, bool):
        raise DataValidationError("paper.year must be an integer")
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, str):
        match = re.match(r"^(\d{4})(?:\D|$)", value.strip())
        if not match:
            if strict:
                raise DataValidationError("paper.year must contain a four-digit year")
            parsed = None
        else:
            parsed = int(match.group(1))
    else:
        raise DataValidationError("paper.year must be an integer or null")
    if parsed is not None and not 1000 <= parsed <= 9999:
        if strict:
            raise DataValidationError("paper.year must be between 1000 and 9999")
        parsed = None
    record["year"] = parsed


def _metrics(record: dict[str, Any]) -> None:
    value = record.get("metrics")
    if value is None:
        record["metrics"] = {}
    elif isinstance(value, Mapping):
        record["metrics"] = deepcopy(dict(value))
    elif isinstance(value, str):
        if value.strip():
            record["metrics"] = [clean_text(value)]
        else:
            record["metrics"] = {}
    elif isinstance(value, (list, tuple)):
        record["metrics"] = _validated_text_values(value, "paper.metrics")
    else:
        raise DataValidationError("paper.metrics must be a mapping, list, string, or null")


def _validated_text_values(value: list[Any] | tuple[Any, ...], label: str) -> list[str]:
    result: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise DataValidationError(f"{label} must contain only non-empty strings")
        result.append(clean_text(item))
    return result


def _is_missing(value: Any) -> bool:
    return value is None or value == "" or value == [] or value == {}


def _missing_metadata(record: Mapping[str, Any]) -> list[str]:
    missing = [field for field in COMPARISON_FIELDS if _is_missing(record.get(field))]
    if _is_missing(record.get("doi")) and _is_missing(record.get("url")):
        missing.insert(4, "doi_or_url")
    return missing


def default_paper(title: str | None = None, **values: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        "record_type": "paper",
        "title": title,
        "authors": [],
        "year": None,
        "venue": None,
        "doi": None,
        "url": None,
        "abstract": None,
        "keywords": [],
        "research_task": None,
        "dataset": [],
        "methodology": [],
        "architecture": None,
        "baseline": [],
        "metrics": {},
        "results": None,
        "limitations": [],
        "notes": [],
        "relevance": None,
        "modality": [],
        "training": [],
        "evaluation": [],
        "reproducibility": {},
        "research_gap": [],
        "findings": [],
        "links": [],
        "tags": [],
        "status": "unreviewed",
        "project_id": None,
        "source": "manual",
        "source_id": None,
        "provenance": {"source": "manual"},
        "metadata_warnings": [],
    }
    record.update(deepcopy(values))
    return record


def validate_paper(
    paper: Mapping[str, Any],
    *,
    strict_doi: bool = True,
    strict_url: bool = True,
    source: str | None = None,
) -> dict[str, Any]:
    if not isinstance(paper, Mapping):
        raise DataValidationError("Paper record must be a mapping")
    record = sanitize_for_json(deepcopy(dict(paper)))
    title = record.get("title")
    if not isinstance(title, str) or not title.strip():
        raise DataValidationError("paper.title must be a non-empty string")
    record["title"] = clean_text(title)
    record["record_type"] = "paper"

    _authors(record)
    _year(record, strict=strict_doi)
    for key in OPTIONAL_TEXT_FIELDS:
        _optional_text(record, key)
    for key in LIST_TEXT_FIELDS:
        _text_list(record, key)
    _metrics(record)

    record["doi"] = normalize_doi(record.get("doi"), strict=strict_doi)
    record["url"] = normalize_url(record.get("url"), strict=strict_url)
    if record["doi"] is not None and strict_doi is False and not DOI_PATTERN.fullmatch(record["doi"]):
        if record.get("metadata_warnings") is None:
            record["metadata_warnings"] = []
        record.setdefault("metadata_warnings", []).append("DOI was malformed in the source and was retained without correction")
    if record["url"] is not None and strict_url is False:
        parsed = urlparse(record["url"])
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
            record.setdefault("metadata_warnings", []).append("URL was malformed in the source and was retained without correction")

    status = record.get("status", "unreviewed")
    if status not in PAPER_STATUSES:
        raise DataValidationError(f"Unknown paper status: {status}")
    record["status"] = status
    record.setdefault("findings", [])
    record.setdefault("links", [])
    for key in ("findings", "links"):
        if not isinstance(record[key], list):
            raise DataValidationError(f"paper.{key} must be a list")

    provenance = record.get("provenance")
    if provenance is None:
        provenance = {"source": record.get("source", source or "manual")}
    if not isinstance(provenance, Mapping):
        raise DataValidationError("paper.provenance must be a mapping")
    provenance = deepcopy(dict(provenance))
    if source is not None:
        provenance["source"] = source
        record["source"] = source
    else:
        record["source"] = str(record.get("source") or provenance.get("source") or "manual")
        provenance["source"] = record["source"]
    record["provenance"] = provenance

    warnings = record.get("metadata_warnings", [])
    if warnings is None:
        warnings = []
    if not isinstance(warnings, list) or any(not isinstance(item, str) for item in warnings):
        raise DataValidationError("paper.metadata_warnings must be a list of strings")
    warnings = list(dict.fromkeys(clean_text(item) for item in warnings if item.strip()))
    missing = _missing_metadata(record)
    if missing:
        warnings.append("Incomplete metadata; not reported: " + ", ".join(missing))
    record["metadata_warnings"] = list(dict.fromkeys(warnings))
    existing_quality = record.get("metadata_quality", {})
    if not isinstance(existing_quality, Mapping):
        existing_quality = {}
    quality = deepcopy(dict(existing_quality))
    quality.update({
        "complete": not missing,
        "missing_fields": missing,
        "warnings": record["metadata_warnings"],
        "inferred_fields": [],
        "normalization": quality.get("normalization", "direct_fields_only"),
    })
    record["metadata_quality"] = quality
    try:
        json.dumps(record, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise DataValidationError("Paper record must contain JSON-serializable values") from exc
    return record


def validate_finding(finding: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(finding, Mapping):
        raise DataValidationError("Literature finding must be a mapping")
    record = sanitize_for_json(deepcopy(dict(finding)))
    statement = record.get("statement", record.get("summary"))
    if not isinstance(statement, str) or not statement.strip():
        raise DataValidationError("finding.statement must be a non-empty string")
    record["statement"] = clean_text(statement)
    record["record_type"] = "literature_finding"
    for key in ("title", "kind", "paper_location", "quote"):
        if key in record:
            _optional_text(record, key)
    record.setdefault("title", None)
    record.setdefault("kind", "finding")
    record.setdefault("paper_location", None)
    record.setdefault("quote", None)
    record.setdefault("tags", [])
    record.setdefault("notes", [])
    record.setdefault("links", [])
    _text_list(record, "tags")
    _text_list(record, "notes")
    if not isinstance(record["links"], list):
        raise DataValidationError("finding.links must be a list")
    status = record.get("status", "recorded")
    if status not in FINDING_STATUSES:
        raise DataValidationError(f"Unknown finding status: {status}")
    record["status"] = status
    try:
        json.dumps(record, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise DataValidationError("Literature finding must contain JSON-serializable values") from exc
    return record


__all__ = [
    "COMPARISON_FIELDS",
    "FINDING_STATUSES",
    "PAPER_STATUSES",
    "clean_text",
    "default_paper",
    "normalize_doi",
    "normalize_url",
    "utc_now",
    "validate_finding",
    "validate_paper",
]
