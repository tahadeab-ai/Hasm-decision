"""Cloud escalation trigger policy (strict opt-in & abstention-first)."""

from __future__ import annotations

from typing import Any

from hasm_decision.contracts import ABSTENTION_IDS, DecisionResponse


def should_escalate(
    local_result: DecisionResponse,
    request: Any = None,
    *,
    cloud_escalation_enabled: bool = False,
) -> bool:
    """Return True only when local model abstains OR high-complexity multimodal flag is set.

    When cloud_escalation_enabled is False, never escalates.
    """
    if not cloud_escalation_enabled:
        return False

    if local_result.abstained or local_result.selected_id in ABSTENTION_IDS:
        return True

    if request is not None:
        multi_image_count = int(
            request.get("multi_image_count", 1)
            if isinstance(request, dict)
            else getattr(request, "multi_image_count", 1)
        )
        complexity_flag = str(
            request.get("complexity_flag", "NORMAL")
            if isinstance(request, dict)
            else getattr(request, "complexity_flag", "NORMAL")
        )
        if multi_image_count >= 2 or complexity_flag == "HIGH_MULTIMODAL":
            return True

    return False
