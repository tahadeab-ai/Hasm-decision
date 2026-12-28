"""Unit tests for ONNX exporter parity metrics and Android ADB harness."""

from __future__ import annotations

import numpy as np
import pytest

from eval.android_adb_bench.run_adb_bench import check_adb_devices
from hasm_decision.contracts import (
    CandidateOption,
    DecisionCase,
    RiskTier,
    SplitType,
    StatePayload,
    compute_state_version,
)
from hasm_decision.export.onnx_exporter import compute_parity_metrics
from hasm_decision.policy.calibration import CalibrationConfig


def _dummy_cases() -> list[DecisionCase]:
    return [
        DecisionCase(
            case_id="c1",
            group_id="g1",
            split=SplitType.test,
            domain="mcp_routing",
            language="ar",
            dialect="msa",
            source="unit",
            license="Apache-2.0",
            state=StatePayload(
                state_version=compute_state_version("بحث", "بحث"),
                raw_text="بحث",
                normalized_text="بحث",
            ),
            criterion="اختر",
            candidates=[
                CandidateOption(id="a", label="أ", risk_tier=RiskTier.READ_ONLY),
                CandidateOption(id="b", label="ب", risk_tier=RiskTier.READ_ONLY),
            ],
            gold_id="a",
            is_ood=False,
        ),
        DecisionCase(
            case_id="c2",
            group_id="g2",
            split=SplitType.test,
            domain="ood_abstention",
            language="ar",
            dialect="yemeni",
            source="unit",
            license="Apache-2.0",
            state=StatePayload(
                state_version=compute_state_version("طبخ", "طبخ"),
                raw_text="طبخ",
                normalized_text="طبخ",
            ),
            criterion="اختر",
            candidates=[
                CandidateOption(id="a", label="أ", risk_tier=RiskTier.READ_ONLY),
                CandidateOption(id="REVIEW", label="مراجعة", risk_tier=RiskTier.READ_ONLY),
            ],
            gold_id="REVIEW",
            is_ood=True,
        ),
    ]


def test_parity_metrics_pass_on_identical_logits() -> None:
    cases = _dummy_cases()
    cfg = CalibrationConfig(
        threshold_by_k_bucket={"k_2": 0.55, "k_3_5": 0.45, "k_6_plus": 0.35},
        ood_candidate_threshold=0.25,
    )
    logits = [np.array([3.0, -1.0]), np.array([-1.0, 3.0])]
    report = compute_parity_metrics(cases, logits, logits, cfg)
    assert report["gate_pass"] is True
    assert report["flip_rate"] == 0.0
    assert report["max_abs_prob_diff"] == 0.0
    assert report["far"] == 0.0


def test_parity_metrics_reject_flipped_logits() -> None:
    cases = _dummy_cases()
    cfg = CalibrationConfig(
        threshold_by_k_bucket={"k_2": 0.55, "k_3_5": 0.45, "k_6_plus": 0.35},
        ood_candidate_threshold=0.25,
    )
    ref = [np.array([3.0, -1.0]), np.array([-1.0, 3.0])]
    bad = [np.array([-1.0, 3.0]), np.array([3.0, -1.0])]
    report = compute_parity_metrics(cases, ref, bad, cfg, max_flip_rate=0.02)
    assert report["gate_pass"] is False
    assert report["flip_rate"] == 1.0


def test_adb_check_runs_cleanly() -> None:
    devices, raw = check_adb_devices()
    assert isinstance(devices, list)
    assert isinstance(raw, str)


def test_cast_feed_for_session_handles_bool_marker_mask() -> None:
    from hasm_decision.packs.core_onnx import cast_feed_for_session

    class _FakeInput:
        def __init__(self, name: str, typ: str) -> None:
            self.name = name
            self.type = typ

    class _FakeSession:
        def get_inputs(self):
            return [
                _FakeInput("input_ids", "tensor(int64)"),
                _FakeInput("marker_mask", "tensor(bool)"),
            ]

    feed = {
        "input_ids": np.array([[1, 2, 3]], dtype=np.int64),
        "marker_mask": np.array([[1, 1]], dtype=np.int64),
        "unused": np.array([99], dtype=np.int64),
    }
    casted = cast_feed_for_session(_FakeSession(), feed)
    assert set(casted.keys()) == {"input_ids", "marker_mask"}
    assert casted["input_ids"].dtype == np.int64
    assert casted["marker_mask"].dtype == np.bool_


def test_patch_frozen_seq_len_in_onnx_fixes_reshape(tmp_path) -> None:
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper, numpy_helper

    from hasm_decision.export.onnx_exporter import patch_frozen_seq_len_in_onnx

    # Simulate ModernBERT/RLAgent frozen Reshape: [seq, 1, 768] -> [107, 12, 64]
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["seq", 1, 768])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, ["seq", 12, 64])
    shape_init = numpy_helper.from_array(np.array([107, 12, 64], dtype=np.int64), name="frozen_shape")
    reshape = helper.make_node("Reshape", ["x", "frozen_shape"], ["y"])
    graph = helper.make_graph([reshape], "frozen_reshape_test", [x], [y], [shape_init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx_path = tmp_path / "frozen.onnx"
    onnx.save(model, str(onnx_path))

    patched = patch_frozen_seq_len_in_onnx(onnx_path, dummy_seq_len=107)
    assert patched == 1

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    for seq in (17, 109, 133):
        arr = np.zeros((seq, 1, 768), dtype=np.float32)
        out = sess.run(["y"], {"x": arr})[0]
        assert out.shape == (seq, 12, 64)


def test_patch_frozen_seq_len_handles_concat_pattern(tmp_path) -> None:
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper, numpy_helper

    from hasm_decision.export.onnx_exporter import patch_frozen_seq_len_in_onnx

    # Simulate TorchScript pattern: Concat(Constant([105]), Constant([12]), Constant([64])) -> Reshape
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["seq", 1, 768])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, ["seq", 12, 64])
    c_s = helper.make_node("Constant", [], ["c_s"], value=numpy_helper.from_array(np.array([105], dtype=np.int64)))
    c_h = helper.make_node("Constant", [], ["c_h"], value=numpy_helper.from_array(np.array([12], dtype=np.int64)))
    c_d = helper.make_node("Constant", [], ["c_d"], value=numpy_helper.from_array(np.array([64], dtype=np.int64)))
    cat = helper.make_node("Concat", ["c_s", "c_h", "c_d"], ["cat_shape"], axis=0)
    reshape = helper.make_node("Reshape", ["x", "cat_shape"], ["y"])
    graph = helper.make_graph([c_s, c_h, c_d, cat, reshape], "concat_reshape_test", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx_path = tmp_path / "frozen_concat.onnx"
    onnx.save(model, str(onnx_path))

    patched = patch_frozen_seq_len_in_onnx(onnx_path, dummy_seq_len=105)
    assert patched == 1

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    for seq in (17, 109, 133):
        arr = np.zeros((seq, 1, 768), dtype=np.float32)
        out = sess.run(["y"], {"x": arr})[0]
        assert out.shape == (seq, 12, 64)
