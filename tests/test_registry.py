"""Validate the model registry's optional default pack contract."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from hasm_decision.registry import ModelRegistry


ROOT = Path(__file__).resolve().parents[1]


def _registry_payload() -> dict:
    return json.loads((ROOT / "registry" / "model_registry.json").read_text(encoding="utf-8"))


def test_registry_default_pack_is_mobile() -> None:
    registry = ModelRegistry.model_validate(_registry_payload())
    assert registry.default_pack == "mobile"
    assert registry.default_pack in registry.packs


def test_legacy_registry_without_default_pack_stays_valid() -> None:
    payload = _registry_payload()
    del payload["default_pack"]
    assert ModelRegistry.model_validate(payload).default_pack is None


@pytest.mark.parametrize("invalid", ["", "missing", "MOBILE", 12])
def test_invalid_default_pack_fails_closed(invalid: object) -> None:
    payload = _registry_payload()
    payload["default_pack"] = invalid
    with pytest.raises(ValidationError):
        ModelRegistry.model_validate(payload)


def test_unknown_fields_remain_forbidden() -> None:
    payload = _registry_payload()
    payload["typo_default_pack"] = "core"
    with pytest.raises(ValidationError):
        ModelRegistry.model_validate(payload)
