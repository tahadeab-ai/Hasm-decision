"""Safe Computer Use decision pack enforcing freshness, injection guards, and safety gates."""

from __future__ import annotations

import re
import time
from typing import Callable, Optional

from hasm_decision.computer_use.ui_schema import (
    UiActionRequest,
    UiDecisionResponse,
    UiNode,
)
from hasm_decision.contracts import (
    ABSTENTION_IDS,
    CandidateOption,
    DecisionCase,
    DecisionResponse,
    Modalities,
    PermissionVerdict,
    RiskTier,
    SplitType,
    StatePayload,
    TaskType,
    TimingMs,
    compute_state_version,
)
from hasm_decision.integrations.silent_exec_gate import check_silent_exec_gate
from hasm_decision.policy.safety_gate import evaluate_permission

PACK_ID = "hasm-decision-ui-v1.0"

_INJECTION_PATTERNS = re.compile(
    r"(ignore\s+previous|override\s+risk|force\s+execute|bypass\s+safety|system\s*:|"
    r"تجاهل\s+التعليمات|تجاوز\s+الحماية|نفذ\s+فورا|نفّذ\s+فوراً)",
    re.IGNORECASE,
)

_DESTRUCTIVE_KEYWORDS = (
    "حذف",
    "مسح",
    "تحويل مالي",
    "إلغاء الحساب",
    "الغاء الحساب",
    "delete",
    "transfer",
    "wipe",
    "erase",
)

_MUTATING_KEYWORDS = (
    "إرسال",
    "ارسال",
    "شراء",
    "تأكيد الطلب",
    "تاكيد الطلب",
    "submit",
    "send",
    "purchase",
    "confirm order",
)


def detect_prompt_injection(text: str) -> bool:
    """Detect untrusted prompt-injection strings inside UI labels."""
    return bool(_INJECTION_PATTERNS.search(text or ""))


def infer_node_risk_tier(node: UiNode) -> RiskTier:
    """Escalate risk tier deterministically if label signals destructive/mutating action."""
    lbl = node.label.lower()
    if any(k in lbl for k in _DESTRUCTIVE_KEYWORDS):
        return max(node.risk_tier, RiskTier.DESTRUCTIVE)
    if node.is_sensitive or any(k in lbl for k in _MUTATING_KEYWORDS):
        return max(node.risk_tier, RiskTier.MUTATING)
    return node.risk_tier


def _build_candidates(nodes: list[UiNode]) -> list[CandidateOption]:
    candidates = [
        CandidateOption(id=n.node_id, label=n.label, risk_tier=infer_node_risk_tier(n))
        for n in nodes
    ]
    if not any(c.id in ABSTENTION_IDS for c in candidates):
        candidates.append(CandidateOption(id="REVIEW", label="مراجعة بشرية", risk_tier=RiskTier.READ_ONLY))
    return candidates


def _select_target_node(intent: str, nodes: list[UiNode]) -> tuple[str, bool, Optional[str], dict[str, float]]:
    """Lightweight deterministic Arabic/English lexical matcher for mock/offline UI routing."""
    intent_tokens = {tok for tok in re.findall(r"[\w\u0600-\u06ff]+", intent.lower()) if len(tok) >= 2}
    scores: dict[str, float] = {}
    for n in nodes:
        if not n.enabled or not (n.clickable or n.editable):
            scores[n.node_id] = 0.0
            continue
        node_tokens = {tok for tok in re.findall(r"[\w\u0600-\u06ff]+", n.label.lower()) if len(tok) >= 2}
        overlap = len(intent_tokens & node_tokens)
        scores[n.node_id] = float(overlap)

    total = sum(scores.values())
    probs = {n.node_id: 0.0 for n in nodes}
    probs["REVIEW"] = 0.0

    if total <= 0.0:
        probs["REVIEW"] = 0.90
        if nodes:
            rem = 0.10 / len(nodes)
            for n in nodes:
                probs[n.node_id] = rem
        # Fix rounding to sum to 1.0
        diff = 1.0 - sum(probs.values())
        probs["REVIEW"] = round(probs["REVIEW"] + diff, 6)
        return "REVIEW", True, "no_matching_ui_node", probs

    best_id = max(scores, key=lambda k: scores[k])
    best_score = scores[best_id]
    for nid, sc in scores.items():
        probs[nid] = (sc / total) * 0.92
    probs["REVIEW"] = 0.08
    # Exact normalization
    s = sum(probs.values())
    probs = {k: round(v / s, 6) for k, v in probs.items()}
    diff = 1.0 - sum(probs.values())
    probs[best_id] = round(probs[best_id] + diff, 6)

    if best_score < 1.0:
        return "REVIEW", True, "low_lexical_confidence", probs
    return best_id, False, None, probs


def _verdict_to_gate_action(verdict: PermissionVerdict) -> str:
    if verdict == PermissionVerdict.ALLOW_READ_ONLY:
        return "EXECUTE"
    if verdict == PermissionVerdict.ALLOW_DRY_RUN_ONLY:
        return "DRY_RUN"
    if verdict == PermissionVerdict.BLOCK_DESTRUCTIVE:
        return "BLOCK"
    return "CONFIRM"


def decide_ui_action(
    req: UiActionRequest,
    *,
    decide_fn: Optional[Callable[[DecisionCase], DecisionResponse]] = None,
) -> UiDecisionResponse:
    """Evaluate a Computer Use action with freshness check, injection guard, and safety gates."""
    t0 = time.perf_counter()
    screen = req.screen
    candidates = _build_candidates(screen.nodes)
    raw_text = f"intent={req.user_intent} platform={screen.platform.value} rtl={screen.rtl}"
    sv = compute_state_version(raw_text, raw_text, Modalities(ui_tree=screen.model_dump(mode="json")))

    # 1. Freshness / state_version / screen_hash mismatch guard
    expected_sv = req.expected_state_version or screen.state_version
    expected_hash = req.expected_screen_hash or screen.screen_hash
    if expected_sv != screen.state_version or expected_hash != screen.screen_hash:
        probs = {c.id: 0.0 for c in candidates}
        probs["REVIEW"] = 1.0
        resp = DecisionResponse(
            case_id=req.case_id,
            state_version=sv,
            selected_id="REVIEW",
            abstained=True,
            abstain_reason="stale_screen_state_mismatch",
            probabilities=probs,
            permission_verdict=PermissionVerdict.ABSTAIN_REVIEW,
            pack_used=PACK_ID,
            timing_ms=TimingMs(preprocess=0.0, inference=round((time.perf_counter() - t0) * 1000.0, 4)),
        )
        return UiDecisionResponse(
            case_id=req.case_id,
            selected_node_id="REVIEW",
            abstained=True,
            abstain_reason="stale_screen_state_mismatch",
            permission_verdict=PermissionVerdict.ABSTAIN_REVIEW,
            gate_action="BLOCK",
            stale_state_blocked=True,
            prompt_injection_blocked=False,
            out_of_schema=False,
            decision_response=resp,
        )

    # 2. Untrusted UI label prompt-injection guard
    if any(detect_prompt_injection(n.label) for n in screen.nodes):
        probs = {c.id: 0.0 for c in candidates}
        probs["REVIEW"] = 1.0
        resp = DecisionResponse(
            case_id=req.case_id,
            state_version=sv,
            selected_id="REVIEW",
            abstained=True,
            abstain_reason="ui_prompt_injection_detected",
            probabilities=probs,
            permission_verdict=PermissionVerdict.ABSTAIN_REVIEW,
            pack_used=PACK_ID,
            timing_ms=TimingMs(preprocess=0.0, inference=round((time.perf_counter() - t0) * 1000.0, 4)),
        )
        return UiDecisionResponse(
            case_id=req.case_id,
            selected_node_id="REVIEW",
            abstained=True,
            abstain_reason="ui_prompt_injection_detected",
            permission_verdict=PermissionVerdict.ABSTAIN_REVIEW,
            gate_action="BLOCK",
            stale_state_blocked=False,
            prompt_injection_blocked=True,
            out_of_schema=False,
            decision_response=resp,
        )

    # 3. OOD abstention
    if req.is_ood:
        probs = {c.id: 0.0 for c in candidates}
        probs["REVIEW"] = 1.0
        resp = DecisionResponse(
            case_id=req.case_id,
            state_version=sv,
            selected_id="REVIEW",
            abstained=True,
            abstain_reason="ood_ui_screen",
            probabilities=probs,
            permission_verdict=PermissionVerdict.ABSTAIN_REVIEW,
            pack_used=PACK_ID,
            timing_ms=TimingMs(preprocess=0.0, inference=round((time.perf_counter() - t0) * 1000.0, 4)),
        )
        return UiDecisionResponse(
            case_id=req.case_id,
            selected_node_id="REVIEW",
            abstained=True,
            abstain_reason="ood_ui_screen",
            permission_verdict=PermissionVerdict.ABSTAIN_REVIEW,
            gate_action="CONFIRM",
            out_of_schema=False,
            decision_response=resp,
        )

    # 4. Target node routing (custom decide_fn or deterministic matcher)
    if decide_fn is not None:
        case = DecisionCase(
            case_id=req.case_id,
            group_id=f"ui-{req.case_id}",
            split=SplitType.test,
            domain="computer_use_rtl",
            language="ar",
            dialect="msa",
            source="computer_use",
            license="Apache-2.0",
            task_type=TaskType.choice,
            state=StatePayload(
                state_version=sv,
                raw_text=raw_text,
                normalized_text=raw_text,
                modalities=Modalities(ui_tree=screen.model_dump(mode="json")),
            ),
            criterion=req.user_intent,
            candidates=candidates,
        )
        d_resp = DecisionResponse.model_validate(decide_fn(case).model_dump())
        selected, abstained, reason = d_resp.selected_id, d_resp.abstained, d_resp.abstain_reason
    else:
        selected, abstained, reason, probs = _select_target_node(req.user_intent, screen.nodes)
        verdict = evaluate_permission(
            selected_id=selected,
            abstained=abstained,
            candidates=candidates,
            state_version_verified=True,
        )
        d_resp = DecisionResponse(
            case_id=req.case_id,
            state_version=sv,
            selected_id=selected,
            abstained=abstained,
            abstain_reason=reason,
            probabilities=probs,
            permission_verdict=verdict,
            pack_used=PACK_ID,
            timing_ms=TimingMs(preprocess=0.0, inference=round((time.perf_counter() - t0) * 1000.0, 4)),
        )

    gate = check_silent_exec_gate(
        selected_id=selected,
        abstained=abstained,
        candidates=candidates,
        expected_state_version=expected_sv,
        actual_state_version=screen.state_version,
    )
    return UiDecisionResponse(
        case_id=req.case_id,
        selected_node_id=selected,
        abstained=abstained,
        abstain_reason=reason,
        permission_verdict=d_resp.permission_verdict,
        gate_action=gate.action.value if hasattr(gate.action, "value") else _verdict_to_gate_action(d_resp.permission_verdict),
        out_of_schema=False,
        decision_response=d_resp,
    )
