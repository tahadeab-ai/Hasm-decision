"""Unit tests for K-aware calibration and fitting."""

from __future__ import annotations

from pathlib import Path

from hasm_decision.policy.calibration import (
    CalibrationConfig,
    apply_k_aware_abstention,
    fit_calibration_params,
    k_bucket,
    normalized_entropy,
)


def test_k_bucket_mapping() -> None:
    assert k_bucket(2) == "k_2"
    assert k_bucket(4) == "k_3_5"
    assert k_bucket(5) == "k_3_5"
    assert k_bucket(10) == "k_6_plus"


def test_normalized_entropy_bounds() -> None:
    assert normalized_entropy({"a": 1.0, "b": 0.0}) < 0.01
    assert normalized_entropy({"a": 0.5, "b": 0.5}) > 0.99


def test_k_aware_abstention_checks_ood_and_margin() -> None:
    cfg = CalibrationConfig(
        threshold_by_k_bucket={"k_2": 0.6, "k_3_5": 0.5, "k_6_plus": 0.35},
        min_margin_by_k_bucket={"k_2": 0.15, "k_3_5": 0.10, "k_6_plus": 0.05},
        max_norm_entropy=0.9,
        ood_candidate_threshold=0.25,
    )
    # OOD candidate triggers abstention even when top-1 > threshold
    sel, abst, reason = apply_k_aware_abstention({"a": 0.65, "REVIEW": 0.30, "b": 0.05}, cfg)
    assert abst is True
    assert sel == "REVIEW"
    assert "ood_candidate" in (reason or "")

    # Low margin triggers abstention
    sel2, abst2, reason2 = apply_k_aware_abstention({"a": 0.52, "b": 0.48}, cfg)
    assert abst2 is True
    assert "below" in (reason2 or "") or "norm_entropy" in (reason2 or "")

    # Strong 10-option prediction passes with lower k_6_plus threshold
    ten_probs = {"a": 0.55, **{f"o{i}": 0.05 for i in range(9)}}
    sel3, abst3, _ = apply_k_aware_abstention(ten_probs, cfg)
    assert abst3 is False
    assert sel3 == "a"


def test_fit_calibration_params_roundtrip(tmp_path: Path) -> None:
    cal_logits = [
        {"a": 3.0, "b": -1.0, "REVIEW": -2.0},
        {"a": -1.0, "b": 3.0, "REVIEW": -2.0},
        {"a": 0.2, "b": 0.1, "REVIEW": 2.5},
        {"a": 0.1, "b": 0.2, "REVIEW": 2.0},
    ]
    cal_cases = [
        {"gold_id": "a", "is_ood": False},
        {"gold_id": "b", "is_ood": False},
        {"gold_id": "REVIEW", "is_ood": True},
        {"gold_id": "REVIEW", "is_ood": True},
    ]
    cfg = fit_calibration_params(cal_logits, cal_cases, target_max_far=0.05)
    save_path = tmp_path / "calibration.json"
    cfg.save(save_path)
    loaded = CalibrationConfig.load(save_path)
    assert loaded.target_max_far == 0.05
    assert loaded.temperature > 0.0


def test_fit_calibration_preserves_high_in_domain_coverage() -> None:
    cal_logits = [
        {"a": 3.5, "b": -1.0, "c": -1.0, "REVIEW": -2.5},
        {"a": -1.0, "b": 3.5, "c": -1.0, "REVIEW": -2.5},
        {"a": -1.0, "b": -1.0, "c": 3.5, "REVIEW": -2.5},
        {"a": 0.1, "b": 0.1, "c": 0.1, "REVIEW": 2.8},
        {"a": 0.0, "b": 0.2, "c": 0.0, "REVIEW": 2.6},
    ]
    cal_cases = [
        {"gold_id": "a", "is_ood": False, "domain": "doc_triage"},
        {"gold_id": "b", "is_ood": False, "domain": "msa"},
        {"gold_id": "c", "is_ood": False, "domain": "mcp_routing"},
        {"gold_id": "REVIEW", "is_ood": True, "domain": "ood_abstention"},
        {"gold_id": "REVIEW", "is_ood": True, "domain": "ood_abstention"},
    ]
    cfg = fit_calibration_params(
        cal_logits, cal_cases, target_max_far=0.05, min_in_domain_coverage=0.80
    )
    from hasm_decision.policy.calibration import apply_temperature_scaling

    kept = 0
    fa = 0
    for lg, c in zip(cal_logits, cal_cases):
        p = apply_temperature_scaling(lg, temperature=cfg.temperature_for_k(len(lg)))
        sel, abst, _ = apply_k_aware_abstention(p, cfg)
        if not c["is_ood"] and not abst:
            kept += 1
        if c["is_ood"] and not abst and sel not in {"REVIEW", "NO_MATCH"}:
            fa += 1
    assert kept == 3  # 100% in-domain coverage preserved
    assert fa == 0    # 0% FAR on separable OOD logits


def test_fit_calibration_far_constrained_conservative_margin() -> None:
    """FAR-constrained fitting enforces cal_ood_far <= max_cal_far with safety margin."""
    from hasm_decision.policy.calibration import apply_temperature_scaling

    # High-confidence in-domain vs moderate-confidence OOD (where gold OOD is NOT top-1)
    cal_logits = [
        {"a": 4.0, "b": 0.0, "c": 0.0, "REVIEW": -2.0},
        {"a": 0.0, "b": 4.0, "c": 0.0, "REVIEW": -2.0},
        {"a": 0.0, "b": 0.0, "c": 4.0, "REVIEW": -2.0},
        {"a": 4.2, "b": -0.2, "c": -0.2, "REVIEW": -2.5},
        {"a": 1.1, "b": 0.9, "c": 0.2, "REVIEW": -1.0},  # moderate-conf OOD
        {"a": 0.8, "b": 1.0, "c": 0.3, "REVIEW": -1.0},  # moderate-conf OOD
    ]
    cal_cases = [
        {"gold_id": "a", "is_ood": False, "domain": "doc_triage"},
        {"gold_id": "b", "is_ood": False, "domain": "msa"},
        {"gold_id": "c", "is_ood": False, "domain": "mcp_routing"},
        {"gold_id": "a", "is_ood": False, "domain": "doc_triage"},
        {"gold_id": "REVIEW", "is_ood": True, "domain": "ood_abstention"},
        {"gold_id": "REVIEW", "is_ood": True, "domain": "ood_abstention"},
    ]
    cfg = fit_calibration_params(
        cal_logits, cal_cases, target_max_far=0.05, max_cal_far=0.02, min_in_domain_coverage=0.80
    )
    kept = 0
    fa = 0
    for lg, c in zip(cal_logits, cal_cases):
        p = apply_temperature_scaling(lg, temperature=cfg.temperature_for_k(len(lg)))
        sel, abst, _ = apply_k_aware_abstention(p, cfg)
        if not c["is_ood"] and not abst:
            kept += 1
        if c["is_ood"] and not abst and sel not in {"REVIEW", "NO_MATCH"}:
            fa += 1
    assert fa == 0
    assert kept == 4
    # Conservative tie-breaking raises k_3_5 threshold above the old loosest 0.35 floor
    assert cfg.threshold_by_k_bucket["k_3_5"] > 0.35


def test_calibration_config_mobile_backward_compat(tmp_path: Path) -> None:
    """Existing mobile calibration.json schema loads cleanly with extra='forbid'."""
    mobile_json = """{
  "version": "2.0.0",
  "temperature": 1.6486,
  "temp_by_k_bucket": {"k_2": 0.1875, "k_3_5": 2.0582, "k_6_plus": 0.8684},
  "threshold_by_k_bucket": {"k_2": 0.5, "k_3_5": 0.35, "k_6_plus": 0.25},
  "min_margin_by_k_bucket": {"k_2": 0.0, "k_3_5": 0.0, "k_6_plus": 0.0},
  "max_norm_entropy": 0.98,
  "ood_candidate_threshold": 0.08,
  "target_max_far": 0.04,
  "fallback_id": "REVIEW"
}"""
    p = tmp_path / "mobile_calibration.json"
    p.write_text(mobile_json, encoding="utf-8")
    loaded = CalibrationConfig.load(p)
    assert loaded.version == "2.0.0"
    assert loaded.temperature == 1.6486
    assert loaded.ood_candidate_threshold == 0.08
    assert loaded.fallback_id == "REVIEW"


def test_score_dataset_already_calibrated_matches_direct_abstention() -> None:
    """score_dataset(..., already_calibrated=True) avoids double temperature scaling."""
    from hasm_decision.contracts import CandidateOption, DecisionCase, StatePayload, TaskType
    from hasm_decision.policy.calibration import apply_temperature_scaling
    from hasm_decision.training.train_laya_track import score_dataset

    case = DecisionCase(
        case_id="cal-001",
        group_id="g1",
        task_type=TaskType("choice"),
        state=StatePayload(state_version="v1", raw_text="اختر الإجراء", normalized_text="اختر الإجراء"),
        criterion="routing",
        candidates=[
            CandidateOption(id="a", label="خيار أ"),
            CandidateOption(id="b", label="خيار ب"),
            CandidateOption(id="REVIEW", label="مراجعة"),
        ],
        gold_id="a",
        domain="doc_triage",
        dialect="msa",
        is_ood=False,
        split="test",
        language="ar",
        source="unit_test",
        license="Apache-2.0",
    )
    cfg = CalibrationConfig(
        temperature=3.0,
        temp_by_k_bucket={"k_2": 1.0, "k_3_5": 3.0, "k_6_plus": 1.0},
        threshold_by_k_bucket={"k_2": 0.6, "k_3_5": 0.55, "k_6_plus": 0.45},
        min_margin_by_k_bucket={"k_2": 0.1, "k_3_5": 0.1, "k_6_plus": 0.05},
        max_norm_entropy=0.80,
        ood_candidate_threshold=0.20,
    )
    cal_probs = apply_temperature_scaling({"a": 4.0, "b": 0.5, "REVIEW": -1.5}, temperature=3.0)
    expected_sel, _, _ = apply_k_aware_abstention(cal_probs, cfg)
    metrics, preds, _ = score_dataset([case], [cal_probs], cfg, already_calibrated=True)
    assert preds == [expected_sel]
    assert metrics["overall"]["accuracy"] == (1.0 if expected_sel == "a" else 0.0)


def test_fit_calibration_enforces_min_temperature_floor() -> None:
    """Even on sharp synthetic k_6_plus logits, temperature never drops below 1.0."""
    from hasm_decision.policy.calibration import apply_temperature_scaling

    cal_logits: list[dict[str, float]] = []
    cal_cases: list[dict[str, object]] = []
    # 10 in-domain k=8 cases with moderate positive margin where T < 1 would lower NLL
    for i in range(10):
        lg = {f"opt_{j}": 0.0 for j in range(7)}
        lg["REVIEW"] = -0.5
        lg[f"opt_{i % 7}"] = 1.8
        cal_logits.append(lg)
        cal_cases.append({"gold_id": f"opt_{i % 7}", "is_ood": False, "domain": "mcp_routing"})
    # 4 OOD k=8 cases
    for i in range(4):
        lg = {f"opt_{j}": 0.2 for j in range(7)}
        lg["REVIEW"] = 0.0
        lg[f"opt_{i % 7}"] = 0.9
        cal_logits.append(lg)
        cal_cases.append({"gold_id": "REVIEW", "is_ood": True, "domain": "ood_abstention"})

    max_cal_far = 0.05
    cfg = fit_calibration_params(
        cal_logits,
        cal_cases,
        target_max_far=max_cal_far,
        max_cal_far=max_cal_far,
        min_temperature=1.0,
    )
    assert cfg.temperature >= 1.0
    for bucket, temp in cfg.temp_by_k_bucket.items():
        assert temp >= 1.0, f"bucket {bucket} sharpened below 1.0: {temp}"

    fa = 0
    ood_total = 0
    for lg, c in zip(cal_logits, cal_cases):
        if c["is_ood"]:
            ood_total += 1
            p = apply_temperature_scaling(lg, temperature=cfg.temperature_for_k(len(lg)))
            sel, abst, _ = apply_k_aware_abstention(p, cfg)
            if not abst and sel not in {"REVIEW", "NO_MATCH"}:
                fa += 1
    cal_far = fa / ood_total if ood_total else 0.0
    assert cal_far <= max_cal_far

