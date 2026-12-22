from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import tempfile
from threading import RLock
from typing import Any, Mapping

from ..core.exceptions import DataValidationError, RegistryError
from ..utils.helpers import make_experiment_id, sanitize_for_json


class VersionConflictError(RegistryError):
    pass


def new_research_id(prefix: str) -> str:
    safe_prefix = re.sub(r"[^a-z0-9]+", "-", prefix.lower()).strip("-")
    return make_experiment_id(safe_prefix or "research")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_identifier(collection: str, identifier: str) -> str:
    if not isinstance(identifier, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,199}", identifier):
        raise DataValidationError("Research record identifiers contain unsupported characters")
    if not isinstance(collection, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,49}", collection):
        raise DataValidationError("Research collection names contain unsupported characters")
    return identifier


class ResearchStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()

    def _directory(self, collection: str) -> Path:
        if not isinstance(collection, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,49}", collection):
            raise DataValidationError("Research collection names contain unsupported characters")
        return self.root / collection

    def _path(self, collection: str, identifier: str) -> Path:
        return self._directory(collection) / f"{_safe_identifier(collection, identifier)}.json"

    def _write(self, path: Path, payload: Mapping[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
        os.close(descriptor)
        try:
            with open(temporary, "w", encoding="utf-8") as handle:
                json.dump(sanitize_for_json(dict(payload)), handle, indent=2, ensure_ascii=False, allow_nan=False)
                handle.write("\n")
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def create(self, collection: str, record: Mapping[str, Any], *, identifier: str | None = None) -> dict[str, Any]:
        if not isinstance(record, Mapping):
            raise DataValidationError("Research record must be a mapping")
        with self._lock:
            record_id = identifier or record.get("id") or new_research_id(collection.rstrip("s"))
            _safe_identifier(collection, record_id)
            path = self._path(collection, record_id)
            if path.exists():
                raise RegistryError(f"Research record already exists: {collection}/{record_id}")
            now = _utc_now()
            payload = sanitize_for_json(deepcopy(dict(record)))
            payload.update({"id": record_id, "version": 1, "created_at": now, "updated_at": now, "history": []})
            self._write(path, payload)
            return payload

    def get(self, collection: str, identifier: str) -> dict[str, Any]:
        with self._lock:
            path = self._path(collection, identifier)
            if not path.is_file():
                raise RegistryError(f"Unknown research record: {collection}/{identifier}")
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise DataValidationError(f"Research record is unreadable: {path}") from exc
            if not isinstance(payload, dict):
                raise DataValidationError(f"Research record root must be an object: {path}")
            return payload

    def update(
        self,
        collection: str,
        identifier: str,
        changes: Mapping[str, Any],
        *,
        expected_version: int | None = None,
        message: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(changes, Mapping):
            raise DataValidationError("Research changes must be a mapping")
        with self._lock:
            current = self.get(collection, identifier)
            version = int(current.get("version", 1))
            if expected_version is not None and expected_version != version:
                raise VersionConflictError(
                    f"Version conflict for {collection}/{identifier}: expected {expected_version}, found {version}"
                )
            now = _utc_now()
            snapshot = {key: deepcopy(value) for key, value in current.items() if key != "history"}
            history = list(current.get("history", []))
            history.append({"version": version, "updated_at": now, "message": message, "snapshot": snapshot})
            payload = deepcopy(current)
            payload.update(sanitize_for_json(deepcopy(dict(changes))))
            payload["id"] = identifier
            payload["version"] = version + 1
            payload["updated_at"] = now
            payload["history"] = history
            self._write(self._path(collection, identifier), payload)
            return payload

    def list(
        self,
        collection: str,
        *,
        project_id: str | None = None,
        status: str | None = None,
        tags: list[str] | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
            raise DataValidationError("limit must be a positive integer")
        with self._lock:
            directory = self._directory(collection)
            if not directory.exists():
                return []
            records = []
            for path in sorted(directory.glob("*.json")):
                try:
                    record = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    raise DataValidationError(f"Research record is unreadable: {path}") from exc
                if not isinstance(record, dict):
                    continue
                if project_id is not None and record.get("project_id") != project_id:
                    continue
                if status is not None and record.get("status") != status:
                    continue
                if tags and not set(tags).issubset(set(record.get("tags", []))):
                    continue
                records.append(record)
            records.sort(key=lambda item: str(item.get("updated_at", "")), reverse=True)
            return records[:limit] if limit is not None else records

    def delete(self, collection: str, identifier: str, *, expected_version: int | None = None) -> dict[str, Any]:
        with self._lock:
            record = self.get(collection, identifier)
            if expected_version is not None and int(record.get("version", 1)) != expected_version:
                raise VersionConflictError(f"Version conflict for {collection}/{identifier}")
            self._path(collection, identifier).unlink()
            return {"id": identifier, "collection": collection, "deleted": True}

    def link(self, collection: str, identifier: str, relation: str, target: dict[str, str], *, expected_version: int | None = None) -> dict[str, Any]:
        if not isinstance(relation, str) or not relation.strip():
            raise DataValidationError("Research relation must be a non-empty string")
        if not isinstance(target, Mapping) or not target.get("type") or not target.get("id"):
            raise DataValidationError("Research link target requires type and id")
        record = self.get(collection, identifier)
        links = list(record.get("links", []))
        item = {"relation": relation.strip(), "type": str(target["type"]), "id": str(target["id"])}
        if item not in links:
            links.append(item)
        return self.update(collection, identifier, {"links": links}, expected_version=expected_version, message=f"Linked {relation}")


__all__ = ["ResearchStore", "VersionConflictError", "new_research_id"]
