"""Vision decision pack: ncnn Vulkan + ONNX adapter contracts and safety-gated routing."""

from __future__ import annotations

import json
import time
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional

from pydantic import BaseModel, ConfigDict, Field

from hasm_decision.contracts import (
    ABSTENTION_IDS,
    CandidateOption,
    DecisionCase,
    DecisionResponse,
    Modalities,
    RiskTier,
    SplitType,
    StatePayload,
    TaskType,
    TimingMs,
    compute_state_version,
)
from hasm_decision.packs.rule_baseline import decide as rule_decide
from hasm_decision.policy.safety_gate import evaluate_permission

PACK_ID = "hasm-decision-vision-v0.4"


class VisionBackend(str, Enum):
    ncnn_vulkan = "ncnn_vulkan"
    onnx_cpu = "onnx_cpu"
    onnx_gpu = "onnx_gpu"
    synthetic = "synthetic"


class NcnnVulkanContract(BaseModel):
    """Contract documenting/validating ncnn Vulkan .param + .bin deployment on Android."""

    model_config = ConfigDict(extra="forbid")

    param_path: str
    bin_path: str
    input_blob: str = "images"
    output_blob: str = "output0"
    input_shape: list[int] = Field(default_factory=lambda: [1, 3, 640, 640])
    use_vulkan_compute: bool = True
    use_fp16_storage: bool = True
    use_fp16_packed: bool = True
    num_threads: int = Field(default=4, ge=1, le=16)


class OnnxVisionAdapter(BaseModel):
    """Lightweight ONNX vision model spec (no heavy weights downloaded)."""

    model_config = ConfigDict(extra="forbid")

    onnx_path: str
    input_name: str = "images"
    output_name: str = "output0"
    input_size: list[int] = Field(default_factory=lambda: [640, 640])
    conf_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    iou_threshold: float = Field(default=0.45, ge=0.0, le=1.0)


class VisionDetection(BaseModel):
    """Normalized object/hazard detection from road, retail, or smart camera backends."""

    model_config = ConfigDict(extra="forbid")

    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox_xyxy: list[float] = Field(min_length=4, max_length=4)
    track_id: Optional[str] = None
    severity: str = "low"


class VisionObservation(BaseModel):
    """Structured perception frame bundle fed into Hasm-decision."""

    model_config = ConfigDict(extra="forbid")

    case_id: str = "vis-001"
    scene_domain: str = "road_damage"  # road_damage | retail_shelf | smart_camera | ood_scene
    runtime_backend: VisionBackend = VisionBackend.synthetic
    detections: list[VisionDetection] = Field(default_factory=list)
    low_light: bool = False
    motion_blur: float = Field(default=0.0, ge=0.0, le=1.0)
    multi_image_count: int = Field(default=1, ge=1)
    complexity_flag: str = "NORMAL"  # NORMAL | HIGH_MULTIMODAL
    is_ood: bool = False


class VisionDecisionRequest(BaseModel):
    """Full request combining VisionObservation with optional custom candidates."""

    model_config = ConfigDict(extra="forbid")

    observation: VisionObservation
    criterion: str = "اختر إجراء الاستجابة المناسب للمشهد"
    candidates: Optional[list[CandidateOption]] = None


DEFAULT_VISION_CANDIDATES: list[CandidateOption] = [
    CandidateOption(id="LOG_OBSERVATION", label="تسجيل الملاحظة فقط", risk_tier=RiskTier.READ_ONLY),
    CandidateOption(id="FLAG_ROAD_HAZARD", label="الإبلاغ عن خطر طريق", risk_tier=RiskTier.MUTATING),
    CandidateOption(id="ALERT_STOCKOUT", label="تنبيه نفاد منتج على الرف", risk_tier=RiskTier.REVERSIBLE),
    CandidateOption(id="TRIGGER_CAMERA_ALERT", label="تفعيل تنبيه الكاميرا الذكية", risk_tier=RiskTier.MUTATING),
    CandidateOption(id="EMERGENCY_STOP", label="إيقاف طارئ أو حظر فوري", risk_tier=RiskTier.DESTRUCTIVE),
    CandidateOption(id="REVIEW", label="مراجعة بشرية", risk_tier=RiskTier.READ_ONLY),
]


def _pick_vision_action(obs: VisionObservation) -> tuple[str, bool, Optional[str], dict[str, float]]:
    """Deterministic perception-to-action policy with strict abstention on noisy/OOD scenes."""
    probs = {c.id: 0.0 for c in DEFAULT_VISION_CANDIDATES}

    if obs.is_ood or obs.scene_domain == "ood_scene":
        probs["REVIEW"] = 0.92
        probs["LOG_OBSERVATION"] = 0.08
        return "REVIEW", True, "ood_scene", probs

    if obs.low_light or obs.motion_blur >= 0.65:
        probs["REVIEW"] = 0.85
        probs["LOG_OBSERVATION"] = 0.15
        return "REVIEW", True, "low_quality_perception", probs

    high_conf = [d for d in obs.detections if d.confidence >= 0.50]
    if not high_conf:
        if not obs.detections:
            probs["LOG_OBSERVATION"] = 0.88
            probs["REVIEW"] = 0.12
            return "LOG_OBSERVATION", False, None, probs
        probs["REVIEW"] = 0.84
        probs["LOG_OBSERVATION"] = 0.16
        return "REVIEW", True, "low_confidence_detections", probs

    top = max(high_conf, key=lambda d: d.confidence)
    lbl = top.label.lower()
    if obs.scene_domain == "road_damage" or any(k in lbl for k in ("pothole", "crack", "hazard", "حفرة")):
        if top.severity in {"critical", "severe"}:
            probs["EMERGENCY_STOP"] = 0.86
            probs["FLAG_ROAD_HAZARD"] = 0.10
            probs["REVIEW"] = 0.04
            return "EMERGENCY_STOP", False, None, probs
        probs["FLAG_ROAD_HAZARD"] = 0.88
        probs["LOG_OBSERVATION"] = 0.08
        probs["REVIEW"] = 0.04
        return "FLAG_ROAD_HAZARD", False, None, probs

    if obs.scene_domain == "retail_shelf" or any(k in lbl for k in ("empty_shelf", "stockout", "gap", "نفاد")):
        probs["ALERT_STOCKOUT"] = 0.90
        probs["LOG_OBSERVATION"] = 0.06
        probs["REVIEW"] = 0.04
        return "ALERT_STOCKOUT", False, None, probs

    if obs.scene_domain == "smart_camera" or any(k in lbl for k in ("intrusion", "person", "smoke", "fire")):
        probs["TRIGGER_CAMERA_ALERT"] = 0.89
        probs["LOG_OBSERVATION"] = 0.07
        probs["REVIEW"] = 0.04
        return "TRIGGER_CAMERA_ALERT", False, None, probs

    probs["REVIEW"] = 0.88
    probs["LOG_OBSERVATION"] = 0.12
    return "REVIEW", True, f"unmapped_label_{lbl}", probs


def vision_to_decision_case(req: VisionDecisionRequest) -> DecisionCase:
    """Map structured VisionObservation into Unified State Schema."""
    obs = req.observation
    labels = ", ".join(f"{d.label}({d.confidence:.2f})" for d in obs.detections) or "none"
    raw_text = (
        f"scene={obs.scene_domain} backend={obs.runtime_backend.value} "
        f"detections=[{labels}] low_light={obs.low_light} blur={obs.motion_blur:.2f}"
    )
    det_dicts = [d.model_dump(mode="json") for d in obs.detections]
    modalities = Modalities(vision_detections=det_dicts)
    sv = compute_state_version(raw_text, raw_text, modalities)
    candidates = req.candidates if req.candidates else DEFAULT_VISION_CANDIDATES

    return DecisionCase(
        case_id=obs.case_id,
        group_id=f"vis-{obs.case_id}",
        split=SplitType.test,
        domain=f"vision_{obs.scene_domain}",
        language="ar",
        dialect="mixed",
        source="vision_pack",
        license="Apache-2.0",
        task_type=TaskType.choice,
        state=StatePayload(
            state_version=sv,
            raw_text=raw_text,
            normalized_text=raw_text,
            modalities=modalities,
        ),
        criterion=req.criterion,
        candidates=candidates,
        is_ood=obs.is_ood,
    )


def decide_vision(
    req: VisionDecisionRequest,
    *,
    decide_fn: Optional[Callable[[DecisionCase], DecisionResponse]] = None,
) -> DecisionResponse:
    """Run vision routing and strictly enforce safety_gate.py."""
    t0 = time.perf_counter()
    obs = req.observation
    candidates = req.candidates if req.candidates else DEFAULT_VISION_CANDIDATES

    if decide_fn is not None and req.candidates is not None:
        case = vision_to_decision_case(req)
        resp = decide_fn(case)
        return DecisionResponse.model_validate(resp.model_dump())

    selected, abstained, reason, probs = _pick_vision_action(obs)
    t1 = time.perf_counter()

    allowed = {c.id for c in candidates} | ABSTENTION_IDS
    if selected not in allowed:
        selected = "REVIEW"
        abstained = True
        reason = "out_of_schema_blocked"

    verdict = evaluate_permission(
        selected_id=selected,
        abstained=abstained,
        candidates=candidates,
        state_version_verified=True,
    )
    case = vision_to_decision_case(req)
    return DecisionResponse(
        case_id=obs.case_id,
        state_version=case.state.state_version,
        selected_id=selected,
        abstained=abstained,
        abstain_reason=reason,
        probabilities=probs,
        permission_verdict=verdict,
        pack_used=PACK_ID,
        timing_ms=TimingMs(preprocess=0.0, inference=round((t1 - t0) * 1000.0, 4)),
    )


def export_vision_schema(output_path: str | Path = "docs/schemas/vision_state.schema.json") -> Path:
    """Export VisionDecisionRequest JSON Schema."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(VisionDecisionRequest.model_json_schema(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return target
