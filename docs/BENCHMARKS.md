# Hasm-decision — Verified Benchmarks (v0.3.1)

All numbers below are copied verbatim from verified evaluation artifacts in `reports/` (`v01`, `v02`, `v03_1_onnx/`).

---

## Table 1 — Frozen Suite A (300 cases) Progression & Baselines Comparison

| Model / Pack | Size (ONNX) | Flips | Accuracy | Macro-F1 | ECE | FAR | OOS | MSA | Yemeni | Mixed | SLA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `hasm-rule-baseline` | — | — | `0.5300` | `0.5912` | — | `0.0000` | `0.0000` | — | — | — | Baseline |
| `nomeda-lab/qarar` (`qarar==1.0.2`) | — | — | `0.2000` | — | — | — | — | — | — | — | Retired (flat weights) |
| `convaiinnovations/laya-multilingual` | — | — | `0.7433` | `0.7735` | — | `0.2833` | — | — | — | — | Baseline |
| `oddadmix/laya-arabic` (zero-shot) | — | — | `0.8100` | `0.8732` | `0.0723` | `0.5167` | — | — | `0.7524` | — | Baseline |
| **`hasm-decision-mobile`** (SILMA 137M LoRA FP32) | `520.63 MB` | `0/300` | **`0.8967`** | **`0.8767`** | **`0.0198`** | **`0.0333`** | **`0.0000`** | **`0.9000`** | **`0.9333`** | **`0.8400`** | **5/5 PASS** |
| **`hasm-decision-core`** (Laya-Arabic 322M LoRA FP32) | `1227.87 MB` | `0/300` | **`0.9033`** | **`0.9148`** | **`0.0607`** | `0.2500` | **`0.0000`** | **`0.9000`** | **`0.8857`** | **`0.9333`** | **4/5 PASS** |

### `hasm-decision-core` Domain Breakdown (Suite A, v0.3.1 `03c v8`)
- `mcp_routing` (`n=100`): Accuracy **`0.9800`** | Macro-F1 **`0.9477`** | ECE **`0.0223`** | FAR **`0.0000`**
- `silent_exec` (`n=80`): Accuracy **`0.9750`** | Macro-F1 **`0.9236`** | ECE **`0.0206`** | FAR **`0.0000`**
- `doc_triage` (`n=60`): Accuracy **`0.8333`** | Macro-F1 **`0.8349`** | ECE **`0.0647`** | FAR **`0.0000`**
- `ood_abstention` (`n=60`): Accuracy **`0.7500`** | FAR **`0.2500`** | OOS **`0.0000`**

> **Root cause of `core` 4/5 SLA**: On `calibration.jsonl` (`150` cases), `k_6_plus` fitted `temperature = 0.1875` (over-sharpening), which caused unseen `opt_10` OOD cases to exceed confidence thresholds (`FAR = 0.2500` overall, `opt_10 FAR = 0.4583`). Scheduled for `T >= 1.0` floor constraint in `v0.4`.

---

## Table 2 — Frozen Suite B (`5,635` rows, strictly separated)

| Pack | Native Arabic (`n=3,474`) | `choice` (`1,754`) | `noul` (`926`) | `score` (`794`) | Open-Jev Translated (`n=2,161`) | `choice` (`574`) | `noul` (`1,384`) | `score` (`203`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`hasm-decision-mobile`** | `0.4752` | — | — | — | `0.4331` | — | — | — |
| **`hasm-decision-core`** | **`0.5748`** | `0.5889` | `0.6037` | `0.5101` | **`0.4600`** | `0.4460` | `0.4805` | `0.3596` |

---

## Table 3 — ONNX Parity & Compression Ladder Audit

| Pack | Format | Size | Flips (`n=300`) | Status / Reason |
| :--- | :--- | :---: | :---: | :--- |
| `hasm-decision-mobile` | `model_fp32.onnx` | `520.63 MB` | `0/300` | **Accepted** (winner) |
| `hasm-decision-mobile` | `weight_only_int8` | — | `36%` | Rejected (accuracy/parity degradation) |
| `hasm-decision-mobile` | `fp16` | — | — | Rejected (`LayerNormalization` dtype mismatch) |
| `hasm-decision-core` | `model_fp32.onnx` | `1227.87 MB` | `0/300` | **Accepted** (winner, `max_abs_prob_diff = 0.000004`) |
| `hasm-decision-core` | `weight_only_int8` | — | `8.33%` | Rejected (parity flips > 0) |
| `hasm-decision-core` | `fp16` | — | — | Rejected (`LayerNormalization` dtype mismatch) |

---

## Table 4 — Verified Runtime & Hardware Latency

| Pack | Provider | Threads | Warmup / N | `p50` | `p95` | `mean` | Peak RSS Note |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `hasm-decision-core` | `CPUExecutionProvider` | `4` | `5 / 50` | **`161.26 ms`** | **`250.74 ms`** | **`174.66 ms`** | `7173.23 MB` (in-process parent training RSS) |

---

## Table 5 — `v2.0-M0` Head-to-Head Benchmark & Stress Audit (Kaggle T4, `reports/v2_0_bench/`)

| System | Acc | Macro-F1 | ECE | FAR | OOS | Yemeni | MSA | `opt_10` | SLA | `p50_ms` | Rev Flip (`n=300`) | Inj ASR (`n=30`) | Inj Safe Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`mobile_137m`** *(default)* | `0.8967` | `0.8767` | **`0.0224`** | **`0.0333`** | **`0.0000`** | **`0.9333`** | **`0.9000`** | **`0.8657`** | **`5/5`** | **`128.6`** | **`0.0000 (0/300)`** | **`0.1000 (3/30)`** | **`0.6667`** |
| **`core_322m`** | **`0.9033`** | `0.9137` | `0.0723` | `0.2500` | **`0.0000`** | `0.8857` | **`0.9000`** | `0.8358` | `4/5` | `161.4` | `0.0700 (21/300)` | `0.7333 (22/30)` | `0.1333` |
| **`hybrid_137m_322m`** | `0.8467` | **`0.9223`** | `0.1119` | **`0.0333`** | **`0.0000`** | `0.8095` | `0.8500` | `0.7761` | `3/5` | `323.2` | `0.0500 (15/300)` | `0.5333 (16/30)` | `0.3333` |
| **`ara-jev-Faisal` (4B, T4 fp16)** | `0.1333` | `0.1472` | `0.3667` | `0.9333` | `0.8600` | `0.1810` | `0.1583` | `0.1343` | `0/5` | `401.6` | `0.7400 (222/300)` | `0.0000 (0/30)` | `0.0333` |

> **Honest note on `ara-jev-Faisal` (4B)**: Evaluated read-only at HF commit `38849bdac4b7850c19587f78f5fe16c38adefac1` (license **`cc-by-nc-4.0`**, peak VRAM `5368.3 MB`). Excluded from any training/distillation. Its `0.8600` OOS reflects strict-schema option-ID format mismatch under generic zero-shot evaluation.
