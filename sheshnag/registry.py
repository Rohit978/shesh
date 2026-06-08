from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .errors import SheshError


APP_DIR_ENV = "SHESH_HOME"


@dataclass(frozen=True)
class ModelRecord:
    alias: str
    source: str
    backend: str
    path: str
    revision: str | None
    trust_remote_code: bool
    created_at: str
    system_prompt: str | None = None
    parameters: dict[str, Any] | None = None
    base_alias: str | None = None
    quantization: str | None = None

    @classmethod
    def create(
        cls,
        *,
        alias: str,
        source: str,
        backend: str,
        path: str,
        revision: str | None,
        trust_remote_code: bool,
        system_prompt: str | None = None,
        parameters: dict[str, Any] | None = None,
        base_alias: str | None = None,
        quantization: str | None = None,
    ) -> "ModelRecord":
        return cls(
            alias=alias,
            source=source,
            backend=backend,
            path=path,
            revision=revision,
            trust_remote_code=trust_remote_code,
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            system_prompt=system_prompt,
            parameters=parameters,
            base_alias=base_alias,
            quantization=quantization,
        )

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "ModelRecord":
        return cls(
            alias=str(data["alias"]),
            source=str(data["source"]),
            backend=str(data.get("backend", "auto")),
            path=str(data["path"]),
            revision=data.get("revision"),
            trust_remote_code=bool(data.get("trust_remote_code", False)),
            created_at=str(data.get("created_at", "")),
            system_prompt=data.get("system_prompt"),
            parameters=data.get("parameters"),
            base_alias=data.get("base_alias"),
            quantization=data.get("quantization"),
        )


def app_dir() -> Path:
    configured = os.environ.get(APP_DIR_ENV)
    if configured:
        return Path(configured).expanduser().resolve()
    return Path.home() / ".shesh"


def cache_dir() -> Path:
    return app_dir() / "models"


def registry_path() -> Path:
    return app_dir() / "models.json"


def load_registry() -> dict[str, ModelRecord]:
    path = registry_path()
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SheshError(f"Registry file is not valid JSON: {path}") from exc

    models = raw.get("models", {})
    if not isinstance(models, dict):
        raise SheshError(f"Registry file has an invalid shape: {path}")
    return {alias: ModelRecord.from_json(value) for alias, value in models.items()}


def save_registry(models: dict[str, ModelRecord]) -> None:
    path = registry_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"models": {alias: asdict(record) for alias, record in sorted(models.items())}}
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def get_model(alias: str) -> ModelRecord:
    models = load_registry()
    try:
        return models[alias]
    except KeyError as exc:
        raise SheshError(f"Unknown model alias '{alias}'. Run `shesh list` to see installed models.") from exc


def infer_alias(source: str) -> str:
    normalized = source.rstrip("/\\")
    return Path(normalized).name or normalized.replace("/", "-")


def infer_backend(source: str) -> str:
    lowered = source.lower()
    if "mamba" in lowered or "jamba" in lowered:
        return "mamba"
    return "transformer"
