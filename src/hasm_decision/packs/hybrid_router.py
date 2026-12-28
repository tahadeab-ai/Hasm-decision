"""Hybrid OOD-gated router: hasm-decision-mobile OOD gate + hasm-decision-core precision router."""

from __future__ import annotations

from typing import Callable

from hasm_decision.contracts import (
    ABSTENTION_IDS,
    DecisionCase,
    DecisionResponse,
    PermissionVerdict,
)
from hasm_decision.policy.safety_gate import evaluate_permission


class HybridOodGatedRouter:
    """Combines mobile (5/5 SLA OOD safety gate) with core (high-precision routing)."""

    def __init__(
        self,
        mobile_decide_fn: Callable[[DecisionCase], DecisionResponse],
        core_decide_fn: Callable[[DecisionCase], DecisionResponse],
    ) -> None:
        self._mobile = mobile_decide_fn
        self._core = core_decide_fn

    def decide(self, case: DecisionCase) -> DecisionResponse:
        mobile_resp = DecisionResponse.model_validate(self._mobile(case).model_dump())

        # Fast OOD safety gate: if mobile abstains, return REVIEW immediately
        if mobile_resp.abstained or mobile_resp.selected_id in ABSTENTION_IDS:
            verdict = evaluate_permission(
                selected_id="REVIEW",
                abstained=True,
                candidates=case.candidates,
                state_version_verified=True,
            )
            return mobile_resp.model_copy(
                update={
                    "selected_id": "REVIEW",
                    "abstained": True,
                    "abstain_reason": mobile_resp.abstain_reason or "mobile_ood_gate_abstained",
                    "permission_verdict": verdict,
                    "pack_used": "hybrid:mobile_gate->stopped",
                }
            )

        # In-domain accepted by mobile -> delegate precision routing to core
        core_resp = DecisionResponse.model_validate(self._core(case).model_dump())
        allowed = {c.id for c in case.candidates} | set(ABSTENTION_IDS)
        selected = core_resp.selected_id if core_resp.selected_id in allowed else "REVIEW"
        abstained = core_resp.abstained or selected in ABSTENTION_IDS
        verdict = evaluate_permission(
            selected_id=selected,
            abstained=abstained,
            candidates=case.candidates,
            state_version_verified=True,
        )
        return core_resp.model_copy(
            update={
                "selected_id": selected,
                "abstained": abstained,
                "permission_verdict": verdict,
                "pack_used": "hybrid:mobile_gate->core",
            }
        )
