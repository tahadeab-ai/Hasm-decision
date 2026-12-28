"""PyTorch -> ONNX FP32 -> Compact Format Ladder (FP16 / Weight-Only INT8 / Static QDQ INT8)."""

from __future__ import annotations

import json
import signal
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

import numpy as np

from eval.metrics import accuracy, compute_slice_metrics, ece, false_acceptance_rate, macro_f1
from hasm_decision.contracts import DecisionCase
from hasm_decision.policy.calibration import (
    CalibrationConfig,
    apply_k_aware_abstention,
    apply_temperature_scaling,
)


def compute_full_slice_metrics(
    cases: list[DecisionCase],
    logits_list: list[np.ndarray],
    cal_cfg: CalibrationConfig,
) -> tuple[dict[str, Any], list[str]]:
    """Compute complete Suite A slice metrics (overall, dialect, domain, tags)."""
    records: list[dict[str, Any]] = []
    preds: list[str] = []
    for case, raw_arr in zip(cases, logits_list):
        cids = [o.id for o in case.candidates]
        vec = np.asarray(raw_arr, dtype=np.float64).reshape(-1)[: len(cids)]
        temp = cal_cfg.temperature_for_k(len(cids))
        probs = apply_temperature_scaling({cid: float(vec[i]) for i, cid in enumerate(cids)}, temp)
        sel, abst, _ = apply_k_aware_abstention(probs, cal_cfg)
        preds.append(sel)
        records.append(
            {
                "case_id": case.case_id,
                "group_id": case.group_id,
                "dialect": case.dialect,
                "domain": case.domain,
                "is_ood": case.is_ood,
                "tags": list(case.tags),
                "gold_id": case.gold_id,
                "selected_id": sel,
                "abstained": abst,
                "probabilities": probs,
                "schema_error": False,
            }
        )
    out = {
        "overall": compute_slice_metrics(records),
        "by_dialect": {
            d: compute_slice_metrics([r for r in records if r["dialect"] == d])
            for d in ("msa", "yemeni", "mixed")
        },
        "by_domain": {
            d: compute_slice_metrics([r for r in records if r["domain"] == d])
            for d in ("mcp_routing", "silent_exec", "doc_triage", "ood_abstention")
        },
        "by_tag": {
            t: compute_slice_metrics([r for r in records if t in r["tags"]])
            for t in ("negation", "minimal_pair", "arabic_digits", "opt_2", "opt_5", "opt_10")
            if any(t in r["tags"] for r in records)
        },
    }
    return out, preds


def compute_parity_metrics(
    cases: list[DecisionCase],
    ref_logits_list: list[np.ndarray],
    cand_logits_list: list[np.ndarray],
    cal_cfg: CalibrationConfig,
    *,
    max_flip_rate: float = 0.02,
    max_ece_delta: float = 0.015,
    max_far: float = 0.05,
    max_prob_diff_limit: float | None = None,
) -> dict[str, Any]:
    """Compare candidate logits against a reference across all evaluation cases."""
    n = len(cases)
    flips = 0
    max_prob_diff = 0.0
    ref_golds, ref_preds, ref_probs = [], [], []
    c_preds, c_probs, c_absts, is_oods = [], [], [], []

    for case, r_arr, c_arr in zip(cases, ref_logits_list, cand_logits_list):
        cids = [o.id for o in case.candidates]
        r_vec = np.asarray(r_arr, dtype=np.float64).reshape(-1)[: len(cids)]
        c_vec = np.asarray(c_arr, dtype=np.float64).reshape(-1)[: len(cids)]
        temp = cal_cfg.temperature_for_k(len(cids))

        rp = apply_temperature_scaling({cid: float(r_vec[i]) for i, cid in enumerate(cids)}, temp)
        cp = apply_temperature_scaling({cid: float(c_vec[i]) for i, cid in enumerate(cids)}, temp)
        for cid in cids:
            max_prob_diff = max(max_prob_diff, abs(rp[cid] - cp[cid]))

        rs, _, _ = apply_k_aware_abstention(rp, cal_cfg)
        cs, ca, _ = apply_k_aware_abstention(cp, cal_cfg)
        if rs != cs:
            flips += 1

        ref_golds.append(str(case.gold_id))
        ref_preds.append(rs)
        ref_probs.append(rp)
        c_preds.append(cs)
        c_probs.append(cp)
        c_absts.append(ca)
        is_oods.append(bool(case.is_ood))

    flip_rate = flips / max(1, n)
    ref_ece = ece(ref_golds, ref_preds, ref_probs)
    cand_ece = ece(ref_golds, c_preds, c_probs)
    delta_ece = cand_ece - ref_ece
    cand_far = false_acceptance_rate(is_oods, c_absts, c_preds)

    gate_pass = (flip_rate <= max_flip_rate) and (delta_ece <= max_ece_delta) and (cand_far <= max_far)
    if max_prob_diff_limit is not None:
        gate_pass = gate_pass and (max_prob_diff < max_prob_diff_limit)

    return {
        "n": n,
        "accuracy": round(accuracy(ref_golds, c_preds), 4),
        "macro_f1": round(macro_f1(ref_golds, c_preds), 4),
        "ece": round(cand_ece, 4),
        "delta_ece": round(delta_ece, 4),
        "far": round(cand_far, 4),
        "flip_rate": round(flip_rate, 4),
        "flips": flips,
        "max_abs_prob_diff": round(max_prob_diff, 6),
        "gate_pass": bool(gate_pass),
    }


@contextmanager
def _hard_timeout(seconds: int, label: str):
    """Enforce a POSIX SIGALRM timeout (no-op on Windows)."""
    if not hasattr(signal, "SIGALRM"):
        yield
        return

    def _handler(_signum: int, _frame: Any) -> None:
        raise TimeoutError(f"{label} exceeded {seconds}s timeout")

    prev = signal.signal(signal.SIGALRM, _handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev)


def configure_encoder_for_onnx_export(encoder: Any) -> Any:
    """Disable compile & force eager attention so dynamic seq_len isn't baked into Reshape."""
    cfg = getattr(encoder, "config", None)
    if cfg is not None:
        if hasattr(cfg, "reference_compile"):
            cfg.reference_compile = False
        if hasattr(cfg, "_attn_implementation"):
            cfg._attn_implementation = "eager"
        if hasattr(cfg, "attn_implementation"):
            try:
                cfg.attn_implementation = "eager"
            except Exception:  # noqa: BLE001
                pass
    if hasattr(encoder, "set_attn_implementation"):
        try:
            encoder.set_attn_implementation("eager")
        except Exception:  # noqa: BLE001
            pass
    for mod in encoder.modules():
        if hasattr(mod, "attn_implementation"):
            try:
                mod.attn_implementation = "eager"
            except Exception:  # noqa: BLE001
                pass
        if hasattr(mod, "config") and getattr(mod, "config", None) is not None:
            mcfg = mod.config
            if hasattr(mcfg, "_attn_implementation"):
                mcfg._attn_implementation = "eager"
    return encoder


def patch_frozen_seq_len_in_onnx(onnx_path: str | Path, dummy_seq_len: int) -> int:
    """Replace frozen dummy sequence length with -1 in ONNX Reshape shape tensors.

    Walks backwards from every Reshape.input[1] through Concat/Unsqueeze/Identity/Cast
    so both direct shape initializers ([105, 12, 64]) and TorchScript scalar-Concat
    patterns (Concat(Constant(105), 12, 64)) are patched cleanly.
    Returns the number of tensors patched.
    """
    import onnx
    from onnx import numpy_helper

    p = Path(onnx_path)
    model = onnx.load(str(p))
    producer: dict[str, Any] = {}
    for node in model.graph.node:
        for out_name in node.output:
            if out_name:
                producer[out_name] = node

    # BFS backwards from all Reshape shape inputs through shape-building ops
    passthrough_ops = {"Concat", "Unsqueeze", "Squeeze", "Identity", "Cast"}
    target_val = int(dummy_seq_len)
    direct_shapes = {
        n.input[1] for n in model.graph.node if n.op_type == "Reshape" and len(n.input) >= 2
    }
    shape_ancestors = set(direct_shapes)
    queue = list(direct_shapes)
    visited = set(direct_shapes)
    while queue:
        cur = queue.pop()
        node = producer.get(cur)
        if node is None or node.op_type not in passthrough_ops:
            continue
        for inp_name in node.input:
            if inp_name and inp_name not in visited:
                visited.add(inp_name)
                shape_ancestors.add(inp_name)
                queue.append(inp_name)

    def _patch_array(arr: Any) -> tuple[Any, bool]:
        import numpy as np

        if not np.issubdtype(arr.dtype, np.integer):
            return arr, False
        if arr.ndim == 0 and int(arr.item()) == target_val:
            return np.array(-1, dtype=arr.dtype), True
        if arr.ndim == 1 and target_val in arr.tolist() and -1 not in arr.tolist():
            out = arr.copy()
            out[out == target_val] = -1
            return out, True
        return arr, False

    patched = 0
    for init in model.graph.initializer:
        if init.name not in shape_ancestors:
            continue
        arr = numpy_helper.to_array(init)
        new_arr, changed = _patch_array(arr)
        if changed:
            init.CopyFrom(numpy_helper.from_array(new_arr, name=init.name))
            patched += 1

    for node in model.graph.node:
        if node.op_type != "Constant" or not node.output or node.output[0] not in shape_ancestors:
            continue
        for attr in node.attribute:
            if attr.name == "value" and attr.HasField("t"):
                arr = numpy_helper.to_array(attr.t)
                new_arr, changed = _patch_array(arr)
                if changed:
                    attr.t.CopyFrom(numpy_helper.from_array(new_arr))
                    patched += 1

    if patched > 0:
        onnx.save(model, str(p))
    return patched


def _fix_mixed_dtype_layernorm_nodes(model: Any) -> Any:
    """Ensure LayerNormalization inputs share float32 when FP16 conversion leaves mixed types."""
    import onnx
    from onnx import TensorProto, helper

    # Only run if graph has LayerNormalization nodes; safe no-op otherwise.
    ln_nodes = [n for n in model.graph.node if n.op_type == "LayerNormalization"]
    if not ln_nodes:
        return model

    # Run fast C++ shape inference first to populate value_info dtypes
    try:
        model = onnx.shape_inference.infer_shapes(model)
    except Exception:  # noqa: BLE001
        return model

    val_types: dict[str, int] = {}
    for vi in list(model.graph.input) + list(model.graph.value_info) + list(model.graph.output):
        if vi.type.tensor_type.HasField("elem_type"):
            val_types[vi.name] = vi.type.tensor_type.elem_type
    for init in model.graph.initializer:
        val_types[init.name] = init.data_type

    new_nodes = []
    cast_idx = 0
    for node in model.graph.node:
        if node.op_type == "LayerNormalization":
            in_types = {val_types.get(name) for name in node.input if name and name in val_types}
            if TensorProto.FLOAT in in_types and TensorProto.FLOAT16 in in_types:
                # Cast any FP16 input of LayerNormalization up to FP32
                for i, name in enumerate(node.input):
                    if name and val_types.get(name) == TensorProto.FLOAT16:
                        cast_name = f"{name}__ln_f32_{cast_idx}"
                        cast_idx += 1
                        new_nodes.append(
                            helper.make_node("Cast", [name], [cast_name], to=TensorProto.FLOAT)
                        )
                        node.input[i] = cast_name
                        val_types[cast_name] = TensorProto.FLOAT
        new_nodes.append(node)

    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    return model


def convert_fp32_to_fp16(fp32_path: str | Path, fp16_path: str | Path) -> Path:
    """Convert ONNX FP32 to FP16 keeping LayerNorm/Softmax/IO in FP32.

    Uses disable_shape_infer=True to avoid onnxconverter_common's slow/hanging
    Python shape inference loop, followed by a fast C++ dtype fix for
    LayerNormalization nodes.
    """
    import onnx
    from onnxconverter_common import float16

    model = onnx.load(str(fp32_path))
    block = [
        "LayerNormalization",
        "SkipLayerNormalization",
        "Softmax",
        "ReduceMean",
        "Pow",
        "Sqrt",
        "Div",
        "Add",
        "Cast",
        "Where",
        "Equal",
        "NonZero",
        "TopK",
        "ArgMax",
    ]
    model_fp16 = float16.convert_float_to_float16(
        model,
        keep_io_types=True,
        op_block_list=block,
        disable_shape_infer=True,
    )
    model_fp16 = _fix_mixed_dtype_layernorm_nodes(model_fp16)
    dst = Path(fp16_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model_fp16, str(dst))
    return dst


def convert_weight_only_int8(
    fp32_path: str | Path,
    out_path: str | Path,
    *,
    exclude_prefixes: list[str] | None = None,
) -> Path:
    """Weight-only MatMul INT8 quantization (excluding embeddings and head ops)."""
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    model = onnx.load(str(fp32_path))
    exclude = []
    for node in model.graph.node:
        if node.op_type not in ("MatMul", "Gemm"):
            exclude.append(node.name)
            continue
        if exclude_prefixes and any(p.lower() in node.name.lower() for p in exclude_prefixes):
            exclude.append(node.name)
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(dst),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
        nodes_to_exclude=exclude,
    )
    return dst


def _check_sla_gates(slices: dict[str, Any]) -> dict[str, bool]:
    ov = slices["overall"]
    return {
        "oos_zero": ov["out_of_schema_rate"] == 0.0,
        "yemeni_gt_07524": slices["by_dialect"]["yemeni"]["accuracy"] > 0.7524,
        "msa_ge_08067": slices["by_dialect"]["msa"]["accuracy"] >= 0.8067,
        "ece_le_008": ov["ece"] <= 0.08,
        "far_le_005": ov["false_acceptance_rate"] <= 0.05,
    }


def export_compact_onnx_ladder(
    *,
    fp32_onnx_path: str | Path,
    out_dir: str | Path,
    cases: list[DecisionCase],
    ref_pt_logits: list[np.ndarray],
    run_onnx_logits_fn: Callable[[Path], list[np.ndarray]],
    cal_cfg: CalibrationConfig,
    head_node_prefixes: list[str] | None = None,
) -> dict[str, Any]:
    """Evaluate ONNX FP32 vs compact candidates (FP16, weight-only INT8) and pick smallest PASS."""
    import shutil

    fp32_path = Path(fp32_onnx_path)
    work_dir = Path(out_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = fp32_path.parent

    onnx_fp32_logits = run_onnx_logits_fn(fp32_path)
    fp32_parity = compute_parity_metrics(
        cases,
        ref_pt_logits,
        onnx_fp32_logits,
        cal_cfg,
        max_flip_rate=0.005,
        max_ece_delta=0.015,
        max_far=1.0,
        max_prob_diff_limit=1e-2,
    )
    fp32_slices, _ = compute_full_slice_metrics(cases, onnx_fp32_logits, cal_cfg)
    pt_slices, _ = compute_full_slice_metrics(cases, ref_pt_logits, cal_cfg)

    candidates_report: dict[str, Any] = {}
    cand_paths: dict[str, Path] = {}

    builders = [
        ("fp16", tmp_dir / f"{fp32_path.stem}_fp16.onnx", lambda s, d: convert_fp32_to_fp16(s, d)),
        (
            "weight_only_int8",
            tmp_dir / f"{fp32_path.stem}_wo_int8.onnx",
            lambda s, d: convert_weight_only_int8(
                s, d, exclude_prefixes=(head_node_prefixes or []) + ["embed"]
            ),
        ),
    ]

    for cname, cpath, build_fn in builders:
        t0 = time.time()
        print(f"[ladder] Building candidate={cname} ...", flush=True)
        try:
            with _hard_timeout(120, f"convert:{cname}"):
                build_fn(fp32_path, cpath)
            size_mb = round(cpath.stat().st_size / (1024**2), 2)
            print(f"[ladder] Built {cname} ({size_mb} MB) in {time.time() - t0:.1f}s. Evaluating...", flush=True)
            t1 = time.time()
            lgs = run_onnx_logits_fn(cpath)
            par = compute_parity_metrics(
                cases,
                onnx_fp32_logits,
                lgs,
                cal_cfg,
                max_flip_rate=0.02,
                max_ece_delta=0.015,
                max_far=0.05,
            )
            slices, preds = compute_full_slice_metrics(cases, lgs, cal_cfg)
            sla = _check_sla_gates(slices)
            eligible = bool(par["gate_pass"] and all(sla.values()))
            print(
                f"[ladder] Evaluated {cname} in {time.time() - t1:.1f}s | "
                f"Acc={slices['overall']['accuracy']:.4f} ECE={par['ece']:.4f} "
                f"FAR={par['far']:.4f} flips={par['flips']}/{par['n']} eligible={eligible}",
                flush=True,
            )
            candidates_report[cname] = {
                "size_mb": size_mb,
                "cpu_smoke_ok": True,
                "parity": par,
                "sla_gates": sla,
                "slices": slices,
                "eligible": eligible,
                "preds": preds,
            }
            cand_paths[cname] = cpath
        except Exception as exc:  # noqa: BLE001
            print(f"[ladder] Candidate {cname} FAILED after {time.time() - t0:.1f}s: {exc}", flush=True)
            candidates_report[cname] = {
                "cpu_smoke_ok": False,
                "error": str(exc),
                "eligible": False,
            }

    # Select smallest passing candidate; fallback to fp32 only if all compact candidates fail
    passing = [
        (data["size_mb"], cname)
        for cname, data in candidates_report.items()
        if data.get("eligible")
    ]
    if passing:
        passing.sort()
        winner_format = passing[0][1]
        winner_src = cand_paths[winner_format]
        winner_filename = "model_fp16.onnx" if winner_format == "fp16" else "model_int8.onnx"
        winner_slices = candidates_report[winner_format]["slices"]
        winner_preds = candidates_report[winner_format]["preds"]
    else:
        winner_format = "fp32"
        winner_src = fp32_path
        winner_filename = "model_fp32.onnx"
        winner_slices = fp32_slices
        winner_preds = compute_full_slice_metrics(cases, onnx_fp32_logits, cal_cfg)[1]

    winner_dst = work_dir / winner_filename
    shutil.copy2(winner_src, winner_dst)

    # Strip large prediction lists from persisted candidate summary
    clean_cands = {
        k: {ck: cv for ck, cv in v.items() if ck != "preds"} for k, v in candidates_report.items()
    }

    return {
        "winner_format": winner_format,
        "winner_filename": winner_filename,
        "winner_size_mb": round(winner_dst.stat().st_size / (1024**2), 2),
        "fp32_onnx_size_mb": round(fp32_path.stat().st_size / (1024**2), 2),
        "pytorch_fp32_slices": pt_slices,
        "onnx_fp32_vs_pytorch_fp32": fp32_parity,
        "onnx_fp32_slices": fp32_slices,
        "candidates": clean_cands,
        "winner_slices": winner_slices,
        "winner_sla_gates": _check_sla_gates(winner_slices),
        "winner_preds": winner_preds,
    }
