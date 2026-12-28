"""Optional OpenAI-compatible cloud escalation adapter (Clef 2 Flash 9B / Nemotron 3.5 Decision 8B)."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Callable, Optional

from pydantic import BaseModel, ConfigDict

from hasm_decision.contracts import (
    ABSTENTION_IDS,
    CandidateOption,
    DecisionResponse,
    TimingMs,
)
from hasm_decision.policy.safety_gate import evaluate_permission

SUPPORTED_PRESETS: dict[str, str] = {
    "clef-2-flash-9b": "clef-2-flash-9b",
    "nemotron-3.5-decision-8b": "nemotron-3.5-decision-8b",
}


class CloudEscalationConfig(BaseModel):
    """Config strictly loaded from environment variables (zero hardcoded secrets)."""

    model_config = ConfigDict(extra="forbid")

    base_url: Optional[str] = None
    api_key: Optional[str] = None
    model: str = "clef-2-flash-9b"
    timeout_s: float = 15.0

    @classmethod
    def from_env(cls, preset: Optional[str] = None) -> "CloudEscalationConfig":
        model_name = preset or os.environ.get("HASM_CLOUD_MODEL", "clef-2-flash-9b")
        return cls(
            base_url=os.environ.get("HASM_CLOUD_BASE_URL"),
            api_key=os.environ.get("HASM_CLOUD_API_KEY"),
            model=model_name,
        )

    @property
    def is_configured(self) -> bool:
        return bool(self.base_url and self.api_key and self.model)


def _default_http_post(url: str, headers: dict[str, str], body: dict[str, Any], timeout_s: float) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _fallback_review(
    case_id: str,
    state_version: str,
    candidates: list[CandidateOption],
    reason: str,
    model_name: str,
) -> DecisionResponse:
    probs = {c.id: 0.0 for c in candidates}
    if "REVIEW" not in probs:
        probs["REVIEW"] = 1.0
    else:
        probs["REVIEW"] = 1.0
    verdict = evaluate_permission(
        selected_id="REVIEW",
        abstained=True,
        candidates=candidates,
        state_version_verified=True,
    )
    return DecisionResponse(
        case_id=case_id,
        state_version=state_version,
        selected_id="REVIEW",
        abstained=True,
        abstain_reason=reason,
        probabilities=probs,
        permission_verdict=verdict,
        pack_used=f"cloud:{model_name}",
        timing_ms=TimingMs(preprocess=0.0, inference=0.0),
    )


def escalate_to_cloud(
    *,
    case_id: str,
    state_version: str,
    prompt_text: str,
    criterion: str,
    candidates: list[CandidateOption],
    config: Optional[CloudEscalationConfig] = None,
    transport: Optional[Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]] = None,
) -> DecisionResponse:
    """Call OpenAI-compatible cloud endpoint, enforce strict JSON schema (OOS==0.0) & safety_gate."""
    cfg = config or CloudEscalationConfig.from_env()
    if not cfg.is_configured:
        return _fallback_review(case_id, state_version, candidates, "cloud_not_configured", cfg.model)

    allowed_ids = {c.id for c in candidates} | set(ABSTENTION_IDS)
    url = f"{cfg.base_url.rstrip('/')}/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {cfg.api_key}",
    }
    payload = {
        "model": cfg.model,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "system",
                "content": (
                    "Return JSON {\"selected_id\": \"...\"} strictly from allowed IDs: "
                    f"{sorted(allowed_ids)}"
                ),
            },
            {
                "role": "user",
                "content": f"Criterion: {criterion}\nState: {prompt_text}",
            },
        ],
    }

    post_fn = transport or _default_http_post
    try:
        raw_resp = post_fn(url, headers, payload, cfg.timeout_s)
        content = raw_resp["choices"][0]["message"]["content"]
        parsed = json.loads(content) if isinstance(content, str) else content
        selected = str(parsed.get("selected_id", ""))
    except Exception:
        return _fallback_review(case_id, state_version, candidates, "cloud_request_or_parse_error", cfg.model)

    if selected not in allowed_ids:
        # Strict OOS == 0.0 enforcement: invented/malformed option falls back to REVIEW
        return _fallback_review(case_id, state_version, candidates, f"cloud_oos_rejected:{selected}", cfg.model)

    abstained = selected in ABSTENTION_IDS
    probs = {c.id: 0.0 for c in candidates}
    if selected in probs:
        probs[selected] = 1.0
    else:
        probs[selected] = 1.0

    # Mandatory pass-through to deterministic safety gate
    verdict = evaluate_permission(
        selected_id=selected,
        abstained=abstained,
        candidates=candidates,
        state_version_verified=True,
    )
    return DecisionResponse(
        case_id=case_id,
        state_version=state_version,
        selected_id=selected,
        abstained=abstained,
        abstain_reason="cloud_abstained" if abstained else None,
        probabilities=probs,
        permission_verdict=verdict,
        pack_used=f"cloud:{cfg.model}",
        timing_ms=TimingMs(preprocess=0.0, inference=0.0),
    )
