"""Unit tests for optional cloud escalation policy and adapter."""

from __future__ import annotations

import json
from typing import Any

from hasm_decision.contracts import (
    CandidateOption,
    DecisionResponse,
    PermissionVerdict,
    RiskTier,
    TimingMs,
)
from hasm_decision.escalation.cloud_adapter import CloudEscalationConfig, escalate_to_cloud
from hasm_decision.escalation.escalation_policy import should_escalate


def _local_resp(selected_id: str, abstained: bool) -> DecisionResponse:
    return DecisionResponse(
        case_id="c1",
        state_version="sha256:abc",
        selected_id=selected_id,
        abstained=abstained,
        probabilities={selected_id: 1.0},
        permission_verdict=PermissionVerdict.ABSTAIN_REVIEW if abstained else PermissionVerdict.ALLOW_READ_ONLY,
        pack_used="hasm-decision-core",
        timing_ms=TimingMs(preprocess=1.0, inference=5.0),
    )


def test_zero_cloud_calls_when_local_accepts_confidently() -> None:
    resp = _local_resp("opt_a", abstained=False)
    assert should_escalate(resp, {"multi_image_count": 1, "complexity_flag": "NORMAL"}, cloud_escalation_enabled=True) is False
    assert should_escalate(resp, {"multi_image_count": 1}, cloud_escalation_enabled=False) is False


def test_escalation_triggers_on_review_and_multi_image() -> None:
    rev = _local_resp("REVIEW", abstained=True)
    assert should_escalate(rev, cloud_escalation_enabled=True) is True
    assert should_escalate(rev, cloud_escalation_enabled=False) is False

    acc = _local_resp("opt_a", abstained=False)
    assert should_escalate(acc, {"multi_image_count": 3}, cloud_escalation_enabled=True) is True
    assert should_escalate(acc, {"complexity_flag": "HIGH_MULTIMODAL"}, cloud_escalation_enabled=True) is True


def test_cloud_oos_option_rejected_to_review() -> None:
    candidates = [
        CandidateOption(id="safe_read", label="قراءة", risk_tier=RiskTier.READ_ONLY),
        CandidateOption(id="REVIEW", label="مراجعة", risk_tier=RiskTier.READ_ONLY),
    ]
    cfg = CloudEscalationConfig(base_url="https://mock.local/v1", api_key="test-key", model="clef-2-flash-9b")

    def fake_transport(url: str, headers: dict[str, str], body: dict[str, Any], timeout_s: float) -> dict[str, Any]:
        return {"choices": [{"message": {"content": json.dumps({"selected_id": "INVENTED_OPTION"})}}]}

    res = escalate_to_cloud(
        case_id="c-oos",
        state_version="sha256:xyz",
        prompt_text="اختبار",
        criterion="اختر",
        candidates=candidates,
        config=cfg,
        transport=fake_transport,
    )
    assert res.selected_id == "REVIEW"
    assert res.abstained is True
    assert res.permission_verdict == PermissionVerdict.ABSTAIN_REVIEW


def test_cloud_tier3_action_still_blocked_by_safety_gate() -> None:
    candidates = [
        CandidateOption(id="delete_db", label="حذف قاعدة البيانات", risk_tier=RiskTier.DESTRUCTIVE),
        CandidateOption(id="REVIEW", label="مراجعة", risk_tier=RiskTier.READ_ONLY),
    ]
    cfg = CloudEscalationConfig(base_url="https://mock.local/v1", api_key="test-key", model="nemotron-3.5-decision-8b")

    def fake_transport(url: str, headers: dict[str, str], body: dict[str, Any], timeout_s: float) -> dict[str, Any]:
        return {"choices": [{"message": {"content": json.dumps({"selected_id": "delete_db"})}}]}

    res = escalate_to_cloud(
        case_id="c-tier3",
        state_version="sha256:xyz",
        prompt_text="احذف",
        criterion="اختر",
        candidates=candidates,
        config=cfg,
        transport=fake_transport,
    )
    assert res.selected_id == "delete_db"
    assert res.permission_verdict == PermissionVerdict.BLOCK_DESTRUCTIVE
