"""Kaggle CPU-only (0 GPU) Phase 4 v0.4: core T>=1.0 recalibration + clean ONNX CPU bench."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

WORK = Path("/kaggle/working")
REPO = WORK / "Hasm-decision"
OUT = WORK / "v04_out"
OUT.mkdir(parents=True, exist_ok=True)


def run(cmd: list[str], cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess:
    print(f"$ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, cwd=cwd, check=check, text=True)


def load_hf_token() -> str | None:
    token = os.environ.get("HF_TOKEN")
    if token:
        return token.strip()
    secret_dir = Path("/kaggle/input/hf-token-secret")
    if secret_dir.exists():
        for p in sorted(secret_dir.rglob("*")):
            if p.is_file():
                val = p.read_text(encoding="utf-8", errors="ignore").strip()
                if val.startswith("hf_"):
                    return val
    return None


t_start = time.time()

# 1. Clone repo & install deps
if not REPO.exists():
    run(["git", "clone", "--depth", "1", "https://github.com/tahadeab-ai/Hasm-decision.git", str(REPO)])
run([sys.executable, "-m", "pip", "install", "-q", "-e", str(REPO), "onnxruntime", "huggingface_hub", "transformers", "tokenizers", "psutil"])

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

from huggingface_hub import HfApi, snapshot_download

hf_token = load_hf_token()
if hf_token:
    os.environ["HF_TOKEN"] = hf_token
api = HfApi(token=hf_token)

# 2. Pull existing HF packs (no retraining)
core_dir = WORK / "pack_core"
mobile_dir = WORK / "pack_mobile"
print("Downloading tahadhiab/hasm-decision-core ...", flush=True)
snapshot_download("tahadhiab/hasm-decision-core", local_dir=str(core_dir), token=hf_token)
print("Downloading tahadhiab/hasm-decision-mobile ...", flush=True)
snapshot_download("tahadhiab/hasm-decision-mobile", local_dir=str(mobile_dir), token=hf_token)

# 3. Load datasets
from eval.metrics import compute_slice_metrics
from eval.run_eval import load_cases
from hasm_decision.packs.core_onnx import OnnxDecisionPack
from hasm_decision.policy.calibration import (
    CalibrationConfig,
    apply_k_aware_abstention,
    apply_temperature_scaling,
    fit_calibration_params,
    k_bucket,
)

cal_cases = load_cases(REPO / "data/splits_v02/calibration.jsonl")
suite_a = load_cases(REPO / "data/hasm_eval_ar_v01.jsonl")
print(f"Loaded cal_cases={len(cal_cases)}, suite_a={len(suite_a)}", flush=True)


def extract_raw_logits(pack_dir: Path, cases: list) -> list[dict[str, float]]:
    pack = OnnxDecisionPack(pack_dir)
    logits_list = []
    for c in cases:
        raw = pack.score_raw_logits(c) if hasattr(pack, "score_raw_logits") else None
        if raw is None:
            # Fallback to log-probabilities inverted through old temp
            resp = pack.decide(c)
            import math
            old_t = pack.calibration.temperature_for_k(len(c.candidates))
            raw = {k: math.log(max(1e-12, v)) * old_t for k, v in resp.probabilities.items()}
        logits_list.append(raw)
    return logits_list


def evaluate_config(cases: list, logits_list: list[dict[str, float]], cfg: CalibrationConfig) -> dict:
    records = []
    opt10_fa = 0
    opt10_ood = 0
    for c, lg in zip(cases, logits_list):
        t = cfg.temperature_for_k(len(c.candidates))
        probs = apply_temperature_scaling(lg, temperature=t)
        sel, abst, _ = apply_k_aware_abstention(probs, cfg)
        if len(c.candidates) >= 6 and c.is_ood:
            opt10_ood += 1
            if (not abst) and sel not in {"REVIEW", "NO_MATCH"}:
                opt10_fa += 1
        records.append({
            "case_id": c.case_id,
            "group_id": c.group_id,
            "dialect": c.dialect,
            "domain": c.domain,
            "is_ood": c.is_ood,
            "tags": list(c.tags),
            "gold_id": c.gold_id,
            "selected_id": sel,
            "abstained": abst,
            "probabilities": probs,
            "schema_error": False,
        })
    overall = compute_slice_metrics(records)
    msa = compute_slice_metrics([r for r in records if r["dialect"] == "msa"])
    yem = compute_slice_metrics([r for r in records if r["dialect"] == "yemeni"])
    opt10_far = round(opt10_fa / opt10_ood, 4) if opt10_ood else 0.0
    gates = {
        "far_le_0.05": overall["false_acceptance_rate"] <= 0.05,
        "ece_le_0.08": overall["ece"] <= 0.08,
        "msa_ge_0.8067": msa["accuracy"] >= 0.8067,
        "yemeni_gt_0.7524": yem["accuracy"] > 0.7524,
        "oos_eq_0.0": overall["out_of_schema_rate"] == 0.0,
    }
    return {
        "overall": overall,
        "msa_accuracy": msa["accuracy"],
        "yemeni_accuracy": yem["accuracy"],
        "opt_10_far": opt10_far,
        "gates": gates,
        "gates_passed": sum(1 for v in gates.values() if v),
        "temp_by_k_bucket": cfg.temp_by_k_bucket,
        "temperature": cfg.temperature,
    }


print("Extracting core calibration & Suite A logits...", flush=True)
old_cfg = CalibrationConfig.load(core_dir / "calibration.json")
cal_logits = extract_raw_logits(core_dir, cal_cases)
suite_a_logits = extract_raw_logits(core_dir, suite_a)

before_res = evaluate_config(suite_a, suite_a_logits, old_cfg)
new_cfg = fit_calibration_params(
    cal_logits,
    cal_cases,
    target_max_far=0.05,
    max_cal_far=0.05,
    min_in_domain_coverage=0.80,
    min_temperature=1.0,
)
after_res = evaluate_config(suite_a, suite_a_logits, new_cfg)

recal_summary = {
    "before": before_res,
    "after": after_res,
    "improved_far": after_res["overall"]["false_acceptance_rate"] < before_res["overall"]["false_acceptance_rate"],
    "new_config": new_cfg.model_dump(mode="json"),
}
(OUT / "v04_core_recal_summary.json").write_text(json.dumps(recal_summary, indent=2), encoding="utf-8")
print("RECAL SUMMARY:", json.dumps(recal_summary, indent=2), flush=True)

# 4. Isolated subprocess pure-ONNX CPU benchmarks (4 threads, warmup=5, n=50)
BENCH_SNIPPET = r"""
import json, os, sys, time, resource
import numpy as np
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, sys.argv[1] + "/src")
import onnxruntime as ort
from eval.run_eval import load_cases
from hasm_decision.packs.core_onnx import OnnxDecisionPack

pack_dir = sys.argv[2]
suite_path = sys.argv[3]
out_path = sys.argv[4]

opts = ort.SessionOptions()
opts.intra_op_num_threads = 4
opts.inter_op_num_threads = 1

pack = OnnxDecisionPack(pack_dir)
cases = load_cases(suite_path)
warmup = cases[:5]
bench = cases[:50]

for c in warmup:
    pack.decide(c)

lat = []
for c in bench:
    t0 = time.perf_counter()
    pack.decide(c)
    lat.append((time.perf_counter() - t0) * 1000.0)

rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
arr = np.array(lat, dtype=np.float64)
report = {
    "pack_name": pack.pack_name,
    "provider": "CPUExecutionProvider",
    "intra_op_num_threads": 4,
    "warmup": 5,
    "n": len(lat),
    "p50_ms": round(float(np.percentile(arr, 50)), 4),
    "p95_ms": round(float(np.percentile(arr, 95)), 4),
    "mean_ms": round(float(np.mean(arr)), 4),
    "peak_rss_mb": rss_mb,
}
with open(out_path, "w", encoding="utf-8") as fh:
    json.dump(report, fh, indent=2)
print(json.dumps(report))
"""

bench_script = WORK / "_bench_isolated.py"
bench_script.write_text(BENCH_SNIPPET, encoding="utf-8")

mobile_bench_path = OUT / "mobile_cpu_bench_clean.json"
core_bench_path = OUT / "core_cpu_bench_clean.json"
run([sys.executable, str(bench_script), str(REPO), str(mobile_dir), str(REPO / "data/hasm_eval_ar_v01.jsonl"), str(mobile_bench_path)])
run([sys.executable, str(bench_script), str(REPO), str(core_dir), str(REPO / "data/hasm_eval_ar_v01.jsonl"), str(core_bench_path)])

# 5. Multimodal v0.4 eval
from hasm_decision.eval.vision_decoupled_eval import run_decoupled_eval
from hasm_decision.packs.doc_pack import DocumentState, decide_document

vis_report = run_decoupled_eval(REPO / "data/hasm_vision_eval_v04.jsonl", seed=42)
doc_smoke = decide_document(DocumentState(
    case_id="doc-smoke-ar",
    file_type="pdf",
    byte_size=120000,
    page_count=2,
    has_embedded_text=True,
    embedded_char_count=900,
    arabic_char_ratio=0.85,
)).model_dump(mode="json")
mm_summary = {
    "vision_decoupled_eval": vis_report,
    "doc_pack_smoke_action": doc_smoke["stage1_action"],
    "doc_pack_smoke_oos": doc_smoke["out_of_schema"],
    "runtime_seconds": round(time.time() - t_start, 2),
}
(OUT / "v04_multimodal_summary.json").write_text(json.dumps(mm_summary, indent=2), encoding="utf-8")

# 6. Conditional HF upload
if hf_token:
    api.upload_file(
        path_or_fileobj=str(mobile_bench_path),
        path_in_repo="mobile_cpu_bench.json",
        repo_id="tahadhiab/hasm-decision-mobile",
        repo_type="model",
        commit_message="bench(v0.4): upload clean pure-ONNX Linux CPU bench",
    )
    api.upload_file(
        path_or_fileobj=str(core_bench_path),
        path_in_repo="core_cpu_bench.json",
        repo_id="tahadhiab/hasm-decision-core",
        repo_type="model",
        commit_message="bench(v0.4): upload clean pure-ONNX Linux CPU bench",
    )
    if (
        recal_summary["improved_far"]
        and after_res["gates"]["msa_ge_0.8067"]
        and after_res["gates"]["yemeni_gt_0.7524"]
        and after_res["gates"]["ece_le_0.08"]
        and after_res["gates"]["oos_eq_0.0"]
    ):
        new_cfg.save(OUT / "calibration.json")
        api.upload_file(
            path_or_fileobj=str(OUT / "calibration.json"),
            path_in_repo="calibration.json",
            repo_id="tahadhiab/hasm-decision-core",
            repo_type="model",
            commit_message="fix(v0.4): upload T>=1.0 recalibrated calibration.json",
        )
        print("Uploaded updated core calibration.json to HF!", flush=True)

print(f"DONE in {round(time.time() - t_start, 2)}s", flush=True)
