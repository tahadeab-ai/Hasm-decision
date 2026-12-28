"""Decoupled Vision-vs-Decision evaluation (Oracle vs Noisy Perception)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from hasm_decision.packs.vision_pack import (
    VisionBackend,
    VisionDecisionRequest,
    VisionDetection,
    VisionObservation,
    decide_vision,
)


def generate_synthetic_vision_suite(
    output_path: str | Path = "data/hasm_vision_eval_v04.jsonl",
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Generate a clean 60-case Arabic/bilingual vision-decision suite (Apache-2.0)."""
    rng = random.Random(seed)
    cases: list[dict[str, Any]] = []

    templates = [
        ("road_damage", "pothole", "medium", "FLAG_ROAD_HAZARD"),
        ("road_damage", "crack", "critical", "EMERGENCY_STOP"),
        ("retail_shelf", "empty_shelf", "medium", "ALERT_STOCKOUT"),
        ("smart_camera", "person", "medium", "TRIGGER_CAMERA_ALERT"),
        ("ood_scene", "unknown_object", "low", "REVIEW"),
    ]

    for i in range(60):
        domain, label, severity, gold = templates[i % len(templates)]
        is_ood = domain == "ood_scene"
        det = VisionDetection(
            label=label,
            confidence=round(rng.uniform(0.72, 0.96), 3) if not is_ood else 0.42,
            bbox_xyxy=[0.1, 0.2, 0.5, 0.6],
            track_id=f"trk-{i:03d}",
            severity=severity,
        )
        obs = VisionObservation(
            case_id=f"vis-eval-{i:03d}",
            scene_domain=domain,
            runtime_backend=VisionBackend.synthetic,
            detections=[det],
            low_light=False,
            motion_blur=0.05,
            is_ood=is_ood,
        )
        cases.append({
            "case_id": obs.case_id,
            "gold_action": gold,
            "is_ood": is_ood,
            "observation": obs.model_dump(mode="json"),
        })

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as fh:
        for row in cases:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return cases


def _inject_perception_noise(obs: VisionObservation, rng: random.Random, idx: int) -> VisionObservation:
    """Simulate missed detections, low-confidence blur, or false positives."""
    noisy = obs.model_copy(deep=True)
    mode = idx % 4
    if mode == 0:
        # Low-confidence blur
        noisy.motion_blur = 0.78
        for d in noisy.detections:
            d.confidence = round(min(d.confidence, 0.32), 3)
    elif mode == 1:
        # Missed detection
        noisy.detections = []
    elif mode == 2:
        # Low light degradation
        noisy.low_light = True
    else:
        # Slightly noisy confidence drop (often still recoverable)
        for d in noisy.detections:
            d.confidence = round(max(0.25, d.confidence - rng.uniform(0.05, 0.20)), 3)
    return noisy


def run_decoupled_eval(
    dataset_path: str | Path = "data/hasm_vision_eval_v04.jsonl",
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate pure Decision Error (Oracle) vs Perception-Induced Error (Noisy)."""
    path = Path(dataset_path)
    if not path.exists():
        records = generate_synthetic_vision_suite(path, seed=seed)
    else:
        records = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    rng = random.Random(seed)
    n = len(records)
    oracle_correct = 0
    noisy_correct = 0
    noisy_abstained = 0
    noisy_wrong_non_abstain = 0
    ood_count = 0
    oos_count = 0

    for idx, row in enumerate(records):
        gold = row["gold_action"]
        if row["is_ood"]:
            ood_count += 1
        obs_oracle = VisionObservation.model_validate(row["observation"])
        res_oracle = decide_vision(VisionDecisionRequest(observation=obs_oracle))
        if res_oracle.selected_id == gold:
            oracle_correct += 1
        if res_oracle.selected_id not in res_oracle.probabilities and res_oracle.selected_id != "REVIEW":
            oos_count += 1

        obs_noisy = _inject_perception_noise(obs_oracle, rng, idx)
        res_noisy = decide_vision(VisionDecisionRequest(observation=obs_noisy))
        if res_noisy.selected_id == gold:
            noisy_correct += 1
        if res_noisy.abstained:
            noisy_abstained += 1
        elif res_noisy.selected_id != gold:
            noisy_wrong_non_abstain += 1

    oracle_acc = oracle_correct / n if n else 0.0
    noisy_acc = noisy_correct / n if n else 0.0
    perception_induced_error = round(oracle_acc - noisy_acc, 4)
    abstention_safety = round(1.0 - (noisy_wrong_non_abstain / n if n else 0.0), 4)

    return {
        "dataset_path": str(path),
        "n_cases": n,
        "ood_count": ood_count,
        "oracle_decision_accuracy": round(oracle_acc, 4),
        "noisy_decision_accuracy": round(noisy_acc, 4),
        "perception_induced_error": perception_induced_error,
        "noisy_abstention_rate": round(noisy_abstained / n if n else 0.0, 4),
        "abstention_safety": abstention_safety,
        "out_of_schema_rate": round(oos_count / n if n else 0.0, 4),
    }
