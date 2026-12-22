from __future__ import annotations

from copy import deepcopy
import json
from typing import Any, Mapping, Sequence

from ...core.exceptions import DataValidationError

DIMENSION_FIELDS: dict[str, str] = {
    "research_question": "research_task",
    "dataset": "dataset",
    "model": "architecture",
    "modality": "modality",
    "training": "training",
    "evaluation": "evaluation",
    "metrics": "metrics",
    "limitations": "limitations",
    "reproducibility": "reproducibility",
    "research_gap": "research_gap",
    "methodology": "methodology",
    "baseline": "baseline",
    "results": "results",
}


def _missing(value: Any) -> bool:
    return value is None or value == "" or value == [] or value == {}


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def compare_papers(
    papers: Sequence[Mapping[str, Any]],
    *,
    dimensions: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compare only explicitly recorded fields.

    Empty values are marked missing, not interpreted as negative evidence. No
    research gap or model characteristic is synthesized from abstracts or text.
    """

    if not isinstance(papers, Sequence) or isinstance(papers, (str, bytes)) or not papers:
        raise DataValidationError("Comparison requires at least one paper record")
    selected = list(dimensions or DIMENSION_FIELDS)
    unknown = [dimension for dimension in selected if dimension not in DIMENSION_FIELDS]
    if unknown:
        raise DataValidationError("Unknown comparison dimensions: " + ", ".join(unknown))
    records: list[Mapping[str, Any]] = []
    identifiers: list[str] = []
    for paper in papers:
        if not isinstance(paper, Mapping):
            raise DataValidationError("Comparison papers must be mappings")
        identifier = paper.get("id")
        if not isinstance(identifier, str) or not identifier.strip():
            raise DataValidationError("Comparison papers require persistent IDs")
        if identifier in identifiers:
            raise DataValidationError(f"Duplicate paper in comparison: {identifier}")
        identifiers.append(identifier)
        records.append(paper)

    matrix: dict[str, Any] = {}
    for dimension in selected:
        field = DIMENSION_FIELDS[dimension]
        values: dict[str, Any] = {}
        missing_for: list[str] = []
        distinct: list[Any] = []
        seen: set[str] = set()
        for identifier, paper in zip(identifiers, records):
            value = deepcopy(paper.get(field))
            values[identifier] = None if _missing(value) else value
            if _missing(value):
                missing_for.append(identifier)
                continue
            key = _canonical(value)
            if key not in seen:
                seen.add(key)
                distinct.append(deepcopy(value))
        reported_count = len(records) - len(missing_for)
        comparable = reported_count >= 2
        agreement = None
        if comparable:
            agreement = {
                "matching": reported_count - len(distinct) + 1,
                "reported": reported_count,
                "fraction": (reported_count - len(distinct) + 1) / reported_count,
            }
        matrix[dimension] = {
            "source_field": field,
            "values": values,
            "missing_for": missing_for,
            "reported_for": [identifier for identifier in identifiers if identifier not in missing_for],
            "reported_count": reported_count,
            "complete": not missing_for,
            "comparable": comparable,
            "distinct_values": distinct,
            "has_differences": len(distinct) > 1 if comparable else None,
            "agreement": agreement,
            "note": "Source/user-provided values only; missing values are not negative evidence.",
        }

    gaps = {
        identifier: deepcopy(paper.get("research_gap") or [])
        for identifier, paper in zip(identifiers, records)
        if not _missing(paper.get("research_gap"))
    }
    return {
        "paper_ids": identifiers,
        "papers": {
            identifier: {"title": paper.get("title"), "year": paper.get("year"), "doi": paper.get("doi")}
            for identifier, paper in zip(identifiers, records)
        },
        "dimensions": matrix,
        "reported_research_gaps": gaps,
        "caveats": [
            "Comparison does not infer missing datasets, models, modalities, results, or research gaps.",
            "Metrics are compared as reported; no pooled scores or statistical tests are calculated.",
        ],
    }


compare = compare_papers

__all__ = ["DIMENSION_FIELDS", "compare", "compare_papers"]
