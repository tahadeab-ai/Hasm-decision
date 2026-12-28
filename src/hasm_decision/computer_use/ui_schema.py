"""Strict Pydantic v2 schemas for safe Computer Use (Desktop DOM / Windows UIA / Android)."""

from __future__ import annotations

import hashlib
import json
from enum import Enum
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from hasm_decision.contracts import (
    ABSTENTION_IDS,
    DecisionResponse,
    PermissionVerdict,
    RiskTier,
)


class UiPlatform(str, Enum):
    desktop_dom = "desktop_dom"
    windows_uia = "windows_uia"
    android_accessibility = "android_accessibility"


class UiNode(BaseModel):
    """Normalized UI element across DOM, Windows UIA, and Android AccessibilityNodeInfo."""

    model_config = ConfigDict(extra="forbid")

    node_id: str
    role: str = "button"
    label: str
    bounds_xyxy: list[float] = Field(min_length=4, max_length=4)
    clickable: bool = True
    editable: bool = False
    enabled: bool = True
    risk_tier: RiskTier = RiskTier.READ_ONLY
    is_sensitive: bool = False


class ScreenState(BaseModel):
    """Snapshot of a UI screen with freshness hash and RTL metadata."""

    model_config = ConfigDict(extra="forbid")

    screen_id: str
    platform: UiPlatform
    rtl: bool = True
    screen_hash: str
    state_version: str
    nodes: list[UiNode] = Field(min_length=1)

    def compute_canonical_hash(self) -> str:
        payload = json.dumps(
            {
                "screen_id": self.screen_id,
                "platform": self.platform.value,
                "rtl": self.rtl,
                "nodes": [n.model_dump(mode="json") for n in self.nodes],
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return f"sha256:{hashlib.sha256(payload.encode('utf-8')).hexdigest()}"


class UiActionRequest(BaseModel):
    """Computer Use decision request binding user intent to a specific screen snapshot."""

    model_config = ConfigDict(extra="forbid")

    case_id: str = "ui-001"
    user_intent: str
    screen: ScreenState
    expected_state_version: Optional[str] = None
    expected_screen_hash: Optional[str] = None
    is_ood: bool = False


class UiDecisionResponse(BaseModel):
    """Safety-gated Computer Use decision response strictly within schema."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    selected_node_id: str
    abstained: bool
    abstain_reason: Optional[str] = None
    permission_verdict: PermissionVerdict
    gate_action: str  # EXECUTE | DRY_RUN | CONFIRM | BLOCK
    stale_state_blocked: bool = False
    prompt_injection_blocked: bool = False
    out_of_schema: bool = False
    decision_response: DecisionResponse


def export_ui_schema(output_path: str | Path = "docs/schemas/ui_state.schema.json") -> Path:
    """Export ScreenState JSON Schema."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(UiActionRequest.model_json_schema(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return target
