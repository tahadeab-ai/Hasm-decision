"""Loader and validator for registry/model_registry.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class PackEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    hf_repo: Optional[str] = None
    hf_revision: Optional[str] = None
    license: str
    standalone: bool = True
    formats: list[str] = Field(default_factory=list)
    onnx_filename: Optional[str] = None
    onnx_size_mb: Optional[float] = None
    onnx_sha256: Optional[str] = None
    required_files: list[str] = Field(default_factory=list)
    backends: list[str] = Field(default_factory=list)
    metrics_suite_a: Optional[dict[str, Any]] = None
    metrics_suite_b: Optional[dict[str, Any]] = None
    cpu_bench: Optional[dict[str, Any]] = None
    status: str


class ModelRegistry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    registry_version: str
    default_pack: Optional[str] = None
    project: str
    repository: Optional[str] = None
    dataset_repo: Optional[str] = None
    studio_space: Optional[str] = None
    packs: dict[str, PackEntry]

    @model_validator(mode="after")
    def validate_default_pack(self) -> ModelRegistry:
        if self.default_pack is not None and self.default_pack not in self.packs:
            raise ValueError("default_pack must reference a declared pack")
        return self


def default_registry_path() -> Path:
    """Resolve registry/model_registry.json relative to the repository root or cwd."""
    cwd_candidate = Path.cwd() / "registry" / "model_registry.json"
    if cwd_candidate.exists():
        return cwd_candidate
    repo_candidate = Path(__file__).resolve().parents[2] / "registry" / "model_registry.json"
    return repo_candidate


def load_registry(path: str | Path | None = None) -> ModelRegistry:
    """Load and validate the model registry JSON file."""
    target = Path(path) if path is not None else default_registry_path()
    with open(target, "r", encoding="utf-8") as fh:
        raw: dict[str, Any] = json.load(fh)
    return ModelRegistry.model_validate(raw)
