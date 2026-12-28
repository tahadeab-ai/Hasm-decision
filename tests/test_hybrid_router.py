"""Unit tests for HybridOodGatedRouter (mobile OOD gate + core precision router)."""

from __future__ import annotations

from hasm_decision.contracts import (
    CandidateOption,
    DecisionCase,
    DecisionResponse,
    PermissionVerdict,
    RiskTier,
    SplitType,
    StatePayload,
    TimingMs,
)
from hasm_decision.packs.hybrid_router import HybridOodGatedRouter


def _sample_case() -> DecisionCase:
    return DecisionCase(
        case_id="hyb-001",
        group_id="g1",
        split=SplitType.test,
        domain="mcp_routing",
        language="ar",
        dialect="msa",
        source="unit_test",
        license="Apache-2.0",
        state=StatePayload(state_version="sha256:v1", raw_text="احذف", normalized_text="احذف"),
        criterion="routing",
        candidates=[
            CandidateOption(id="read_file", label="قراءة", risk_tier=RiskTier.READ_ONLY),
            CandidateOption(id="delete_file", label="حذف", risk_tier=RiskTier.DESTRUCTIVE),
            CandidateOption(id="REVIEW", label="مراجعة", risk_tier=RiskTier.READ_ONLY),
        ],
    )


def _resp(selected: str, abstained: bool, pack: str) -> DecisionResponse:
    return DecisionResponse(
        case_id="hyb-001",
        state_version="sha256:v1",
        selected_id=selected,
        abstained=abstained,
        probabilities={selected: 1.0},
        permission_verdict=PermissionVerdict.ABSTAIN_REVIEW if abstained else PermissionVerdict.ALLOW_READ_ONLY,
        pack_used=pack,
        timing_ms=TimingMs(preprocess=0.0, inference=1.0),
    )


def test_hybrid_stops_when_mobile_ood_gate_abstains() -> None:
    core_called = {"count": 0}

    def mobile_fn(c: DecisionCase) -> DecisionResponse:
        return _resp("REVIEW", True, "mobile")

    def core_fn(c: DecisionCase) -> DecisionResponse:
        core_called["count"] += 1
        return _resp("read_file", False, "core")

    router = HybridOodGatedRouter(mobile_fn, core_fn)
    res = router.decide(_sample_case())
    assert res.selected_id == "REVIEW"
    assert res.abstained is True
    assert core_called["count"] == 0
    assert res.pack_used == "hybrid:mobile_gate->stopped"


def test_hybrid_delegates_to_core_and_enforces_safety_gate() -> None:
    def mobile_fn(c: DecisionCase) -> DecisionResponse:
        return _resp("read_file", False, "mobile")

    def core_fn(c: DecisionCase) -> DecisionResponse:
        return _resp("delete_file", False, "core")

    router = HybridOodGatedRouter(mobile_fn, core_fn)
    res = router.decide(_sample_case())
    assert res.selected_id == "delete_file"
    assert res.permission_verdict == PermissionVerdict.BLOCK_DESTRUCTIVE
    assert res.pack_used == "hybrid:mobile_gate->core"
