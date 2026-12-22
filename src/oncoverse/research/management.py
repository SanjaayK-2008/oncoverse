from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from ..core.exceptions import ConfigurationError, DataValidationError, RegistryError
from .store import ResearchStore, new_research_id

PROJECT_STATUSES = {
    "idea", "literature_review", "hypothesis_formulated", "dataset_selected", "protocol_defined",
    "baselines_implemented", "method_implemented", "experiments_underway", "analysis", "validation",
    "drafting", "completed", "rejected", "abandoned",
}
PROJECT_TRANSITIONS = {
    "idea": {"literature_review", "hypothesis_formulated", "abandoned"},
    "literature_review": {"hypothesis_formulated", "abandoned"},
    "hypothesis_formulated": {"dataset_selected", "literature_review", "rejected", "abandoned"},
    "dataset_selected": {"protocol_defined", "hypothesis_formulated", "abandoned"},
    "protocol_defined": {"baselines_implemented", "method_implemented", "dataset_selected", "abandoned"},
    "baselines_implemented": {"method_implemented", "experiments_underway", "protocol_defined", "abandoned"},
    "method_implemented": {"experiments_underway", "baselines_implemented", "protocol_defined", "abandoned"},
    "experiments_underway": {"analysis", "abandoned"},
    "analysis": {"validation", "experiments_underway", "abandoned"},
    "validation": {"drafting", "analysis", "rejected", "abandoned"},
    "drafting": {"completed", "validation", "rejected", "abandoned"},
    "completed": set(), "rejected": set(), "abandoned": set(),
}
HYPOTHESIS_STATUSES = {
    "proposed", "under_investigation", "preliminary_support", "contradictory_evidence",
    "inconclusive", "rejected", "revised",
}
EVIDENCE_RELATIONS = {"supports", "contradicts", "inconclusive"}
EXPERIMENT_TYPES = {
    "baseline", "model_comparison", "hyperparameter_search", "ablation", "robustness", "cross_validation",
    "external_validation", "domain_generalization", "feature_study", "calibration", "representation_learning",
    "multimodal", "statistical_analysis",
}


def _require_text(record: Mapping[str, Any], key: str, label: str) -> None:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise DataValidationError(f"{label}.{key} must be a non-empty string")


def _string_list(record: Mapping[str, Any], key: str, label: str, *, required: bool = False) -> None:
    value = record.get(key, [])
    if value is None and not required:
        return
    if not isinstance(value, list) or any(not isinstance(item, str) or not item.strip() for item in value):
        raise DataValidationError(f"{label}.{key} must be a list of non-empty strings")
    if required and not value:
        raise DataValidationError(f"{label}.{key} must contain at least one item")


class ResearchManager:
    def __init__(self, root: str | Path):
        self.store = ResearchStore(root)

    def create_project(self, definition: Mapping[str, Any], *, identifier: str | None = None) -> dict[str, Any]:
        if not isinstance(definition, Mapping):
            raise DataValidationError("Project definition must be a mapping")
        record = dict(definition)
        _require_text(record, "title", "project")
        for key in ("abstract", "problem_statement", "motivation", "hypothesis", "scope", "expected_outcomes"):
            if key in record:
                _require_text(record, key, "project")
        for key in ("research_questions", "objectives", "contributions", "assumptions", "dataset_references", "baselines", "proposed_methods", "tags"):
            _string_list(record, key, "project")
        record.setdefault("status", "idea")
        if record["status"] not in PROJECT_STATUSES:
            raise DataValidationError(f"Unknown project status: {record['status']}")
        record.setdefault("protocols", [])
        record.setdefault("experiment_ids", [])
        record.setdefault("results", [])
        record.setdefault("ablations", [])
        record.setdefault("statistical_analyses", [])
        record.setdefault("notes", [])
        record.setdefault("findings", [])
        record.setdefault("limitations", [])
        record.setdefault("artifacts", [])
        return self.store.create("projects", record, identifier=identifier)

    def get_project(self, project_id: str) -> dict[str, Any]:
        return self.store.get("projects", project_id)

    def list_projects(self, **filters: Any) -> list[dict[str, Any]]:
        return self.store.list("projects", **filters)

    def update_project(self, project_id: str, changes: Mapping[str, Any], *, expected_version: int | None = None) -> dict[str, Any]:
        if "title" in changes:
            _require_text(changes, "title", "project")
        if "status" in changes and changes["status"] != self.get_project(project_id).get("status"):
            return self.transition_project(project_id, str(changes["status"]), expected_version=expected_version)
        return self.store.update("projects", project_id, changes, expected_version=expected_version, message="Updated project")

    def transition_project(self, project_id: str, status: str, *, expected_version: int | None = None, reason: str | None = None) -> dict[str, Any]:
        project = self.get_project(project_id)
        current = project.get("status")
        if status not in PROJECT_STATUSES:
            raise DataValidationError(f"Unknown project status: {status}")
        if status not in PROJECT_TRANSITIONS.get(current, set()):
            raise ConfigurationError(f"Project transition {current!r} -> {status!r} is not allowed")
        return self.store.update(
            "projects", project_id, {"status": status, "status_reason": reason},
            expected_version=expected_version, message=f"Transitioned {current} -> {status}",
        )

    def create_hypothesis(self, project_id: str, definition: Mapping[str, Any], *, identifier: str | None = None) -> dict[str, Any]:
        self.get_project(project_id)
        if not isinstance(definition, Mapping):
            raise DataValidationError("Hypothesis definition must be a mapping")
        record = dict(definition)
        record["project_id"] = project_id
        for key in ("title", "motivation", "problem_definition", "existing_limitation", "proposed_mechanism", "expected_outcome"):
            _require_text(record, key, "hypothesis")
        for key in ("independent_variables", "dependent_variables", "controlled_variables", "assumptions", "falsifiable_predictions", "evaluation_criteria", "rejection_criteria"):
            _string_list(record, key, "hypothesis", required=key in {"falsifiable_predictions", "evaluation_criteria", "rejection_criteria"})
        record.setdefault("status", "proposed")
        if record["status"] not in HYPOTHESIS_STATUSES:
            raise DataValidationError(f"Unknown hypothesis status: {record['status']}")
        record.setdefault("evidence", [])
        record.setdefault("failed_assumptions", [])
        record.setdefault("conditions", [])
        hypothesis = self.store.create("hypotheses", record, identifier=identifier)
        self.store.link("projects", project_id, "has_hypothesis", {"type": "hypothesis", "id": hypothesis["id"]})
        return hypothesis

    def get_hypothesis(self, hypothesis_id: str) -> dict[str, Any]:
        return self.store.get("hypotheses", hypothesis_id)

    def list_hypotheses(self, *, project_id: str | None = None, **filters: Any) -> list[dict[str, Any]]:
        return self.store.list("hypotheses", project_id=project_id, **filters)

    def update_hypothesis(self, hypothesis_id: str, changes: Mapping[str, Any], *, expected_version: int | None = None) -> dict[str, Any]:
        if "status" in changes and changes["status"] not in HYPOTHESIS_STATUSES:
            raise DataValidationError(f"Unknown hypothesis status: {changes['status']}")
        return self.store.update("hypotheses", hypothesis_id, changes, expected_version=expected_version, message="Updated hypothesis")

    def add_hypothesis_evidence(
        self,
        hypothesis_id: str,
        *,
        experiment_id: str,
        relation: str,
        summary: str,
        assumptions_failed: list[str] | None = None,
        conditions: list[str] | None = None,
        metrics: Mapping[str, Any] | None = None,
        expected_version: int | None = None,
    ) -> dict[str, Any]:
        if relation not in EVIDENCE_RELATIONS:
            raise DataValidationError("Evidence relation must be supports, contradicts, or inconclusive")
        if not isinstance(experiment_id, str) or not experiment_id.strip() or not isinstance(summary, str) or not summary.strip():
            raise DataValidationError("Hypothesis evidence requires experiment_id and summary")
        hypothesis = self.get_hypothesis(hypothesis_id)
        evidence = list(hypothesis.get("evidence", []))
        item = {
            "experiment_id": experiment_id, "relation": relation, "summary": summary,
            "metrics": dict(metrics or {}), "assumptions_failed": list(assumptions_failed or []),
            "conditions": list(conditions or []),
        }
        evidence.append(item)
        failed = list(dict.fromkeys([*hypothesis.get("failed_assumptions", []), *(assumptions_failed or [])]))
        observed_conditions = list(dict.fromkeys([*hypothesis.get("conditions", []), *(conditions or [])]))
        return self.store.update(
            "hypotheses", hypothesis_id,
            {"evidence": evidence, "failed_assumptions": failed, "conditions": observed_conditions},
            expected_version=expected_version, message=f"Recorded {relation} evidence",
        )

    def revise_hypothesis(self, hypothesis_id: str, changes: Mapping[str, Any], *, reason: str) -> dict[str, Any]:
        if not isinstance(reason, str) or not reason.strip():
            raise DataValidationError("Hypothesis revision requires a reason")
        original = self.get_hypothesis(hypothesis_id)
        revised = {key: value for key, value in original.items() if key not in {"history", "created_at", "updated_at", "version", "evidence", "failed_assumptions", "conditions"}}
        revised.update(dict(changes))
        revised.update({"status": "proposed", "parent_hypothesis_id": hypothesis_id, "revision_reason": reason})
        result = self.create_hypothesis(original["project_id"], revised)
        self.update_hypothesis(hypothesis_id, {"status": "revised", "revised_to": result["id"]})
        return result

    def create_protocol(self, project_id: str, definition: Mapping[str, Any], *, identifier: str | None = None) -> dict[str, Any]:
        self.get_project(project_id)
        if not isinstance(definition, Mapping):
            raise DataValidationError("Protocol definition must be a mapping")
        record = dict(definition)
        record["project_id"] = project_id
        _require_text(record, "title", "protocol")
        record.setdefault("validation", self.validate_protocol(record))
        protocol = self.store.create("protocols", record, identifier=identifier)
        self.store.link("projects", project_id, "has_protocol", {"type": "protocol", "id": protocol["id"]})
        return protocol

    def validate_protocol(self, protocol: Mapping[str, Any]) -> dict[str, Any]:
        errors: list[str] = []
        warnings: list[str] = []
        required_text = (
            "research_question", "hypothesis_id", "dataset", "target", "baseline", "proposed_method",
            "training_strategy", "validation_strategy", "test_strategy", "statistical_analysis",
        )
        for key in required_text:
            value = protocol.get(key)
            if not isinstance(value, str) or not value.strip():
                errors.append(f"protocol.{key} is required")
        for key in ("inclusion_criteria", "exclusion_criteria", "input_features", "metrics"):
            value = protocol.get(key)
            if not isinstance(value, list) or not value or any(not isinstance(item, str) or not item.strip() for item in value):
                errors.append(f"protocol.{key} must be a non-empty list of strings")
        seeds = protocol.get("random_seeds")
        if not isinstance(seeds, list) or not seeds or any(isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 for seed in seeds):
            errors.append("protocol.random_seeds must contain non-negative integers")
        if not isinstance(protocol.get("hyperparameters"), Mapping):
            errors.append("protocol.hyperparameters must be a mapping")
        if not isinstance(protocol.get("reproducibility"), Mapping):
            errors.append("protocol.reproducibility must be a mapping")
        experiment_type = protocol.get("experiment_type", "baseline")
        if experiment_type not in EXPERIMENT_TYPES:
            errors.append(f"Unknown experiment_type: {experiment_type}")
        validation = protocol.get("validation_strategy")
        test = protocol.get("test_strategy")
        if isinstance(validation, str) and isinstance(test, str) and validation.strip().lower() == test.strip().lower():
            warnings.append("Validation and test strategies are identical; verify that model selection does not use the test set")
        if "test" in str(protocol.get("metrics", {})).lower():
            warnings.append("Metric selection mentions the test set; hyperparameters must be selected using validation data only")
        if isinstance(protocol.get("expected_compute"), Mapping):
            compute = protocol["expected_compute"]
            if not compute.get("estimated_minutes") and not compute.get("max_epochs") and not compute.get("max_trials"):
                warnings.append("expected_compute has no explicit time, epoch, or trial bound")
        else:
            warnings.append("expected_compute is not specified; expensive experiments require explicit resource bounds")
        return {"valid": not errors, "errors": errors, "warnings": warnings, "experiment_type": experiment_type}

    def get_protocol(self, protocol_id: str) -> dict[str, Any]:
        return self.store.get("protocols", protocol_id)

    def list_protocols(self, *, project_id: str | None = None, **filters: Any) -> list[dict[str, Any]]:
        return self.store.list("protocols", project_id=project_id, **filters)

    def register_experiment(
        self,
        project_id: str,
        experiment_id: str,
        *,
        hypothesis_id: str | None = None,
        protocol_id: str | None = None,
        parent_experiment_id: str | None = None,
        variant: str | None = None,
        tags: list[str] | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        self.get_project(project_id)
        if hypothesis_id is not None:
            hypothesis = self.get_hypothesis(hypothesis_id)
            if hypothesis["project_id"] != project_id:
                raise DataValidationError("Hypothesis belongs to a different project")
        if protocol_id is not None:
            protocol = self.get_protocol(protocol_id)
            if protocol["project_id"] != project_id:
                raise DataValidationError("Protocol belongs to a different project")
            if not protocol.get("validation", {}).get("valid", False):
                raise ConfigurationError("Experiment cannot use an invalid protocol")
        record = {
            "project_id": project_id, "experiment_id": experiment_id, "hypothesis_id": hypothesis_id,
            "protocol_id": protocol_id, "parent_experiment_id": parent_experiment_id, "variant": variant,
            "tags": list(tags or []), "notes": notes, "status": "registered",
        }
        linked = self.store.create("experiment_links", record, identifier=experiment_id)
        project = self.get_project(project_id)
        experiment_ids = list(project.get("experiment_ids", []))
        if experiment_id not in experiment_ids:
            experiment_ids.append(experiment_id)
        self.store.update("projects", project_id, {"experiment_ids": experiment_ids}, message="Registered experiment")
        if hypothesis_id is not None:
            self.store.link("hypotheses", hypothesis_id, "tested_by", {"type": "experiment", "id": experiment_id})
        return linked

    def list_experiment_links(self, *, project_id: str | None = None, **filters: Any) -> list[dict[str, Any]]:
        return self.store.list("experiment_links", project_id=project_id, **filters)


__all__ = [
    "EXPERIMENT_TYPES", "HYPOTHESIS_STATUSES", "PROJECT_STATUSES", "PROJECT_TRANSITIONS", "ResearchManager",
]
