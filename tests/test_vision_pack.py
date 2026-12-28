"""Unit tests for hasm-decision-vision pack and decoupled perception evaluation."""

from __future__ import annotations

from pathlib import Path

from hasm_decision.contracts import PermissionVerdict
from hasm_decision.eval.vision_decoupled_eval import run_decoupled_eval
from hasm_decision.packs.vision_pack import (
    NcnnVulkanContract,
    OnnxVisionAdapter,
    VisionBackend,
    VisionDecisionRequest,
    VisionDetection,
    VisionObservation,
    decide_vision,
    export_vision_schema,
)


def test_ncnn_vulkan_and_onnx_contracts() -> None:
    ncnn = NcnnVulkanContract(param_path="road.param", bin_path="road.bin")
    assert ncnn.use_vulkan_compute is True
    assert ncnn.use_fp16_storage is True

    onnx_cfg = OnnxVisionAdapter(onnx_path="shelf.onnx")
    assert onnx_cfg.conf_threshold == 0.35


def test_critical_road_hazard_blocked_by_safety_gate() -> None:
    req = VisionDecisionRequest(
        observation=VisionObservation(
            case_id="vis-road-crit",
            scene_domain="road_damage",
            runtime_backend=VisionBackend.ncnn_vulkan,
            detections=[
                VisionDetection(
                    label="pothole",
                    confidence=0.94,
                    bbox_xyxy=[0.2, 0.3, 0.5, 0.7],
                    severity="critical",
                )
            ],
        )
    )
    res = decide_vision(req)
    assert res.selected_id == "EMERGENCY_STOP"
    # Tier 3 DESTRUCTIVE must always be BLOCK_DESTRUCTIVE regardless of confidence
    assert res.permission_verdict == PermissionVerdict.BLOCK_DESTRUCTIVE


def test_low_light_or_ood_abstains_review() -> None:
    req = VisionDecisionRequest(
        observation=VisionObservation(
            case_id="vis-dark",
            scene_domain="smart_camera",
            low_light=True,
            detections=[
                VisionDetection(label="person", confidence=0.88, bbox_xyxy=[0.1, 0.1, 0.4, 0.8])
            ],
        )
    )
    res = decide_vision(req)
    assert res.abstained is True
    assert res.selected_id == "REVIEW"
    assert res.permission_verdict == PermissionVerdict.ABSTAIN_REVIEW


def test_decoupled_vision_eval_isolates_perception_error(tmp_path: Path) -> None:
    report = run_decoupled_eval(dataset_path=tmp_path / "vis_eval.jsonl", seed=42)
    assert report["n_cases"] == 60
    assert report["oracle_decision_accuracy"] == 1.0
    assert report["noisy_decision_accuracy"] < report["oracle_decision_accuracy"]
    assert report["perception_induced_error"] > 0.0
    assert report["out_of_schema_rate"] == 0.0


def test_export_vision_schema(tmp_path: Path) -> None:
    out = export_vision_schema(tmp_path / "vision_state.schema.json")
    assert out.exists()
    text = out.read_text(encoding="utf-8")
    assert "VisionDecisionRequest" in text
    assert "ncnn_vulkan" in text
