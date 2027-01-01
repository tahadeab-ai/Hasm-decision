# Hasm-decision

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![HF Space](https://img.shields.io/badge/🤗%20Space-Hasm--decision%20Studio-yellow)](https://huggingface.co/spaces/tahadhiab/hasm-decision-studio)

Modular Arabic-first, multimodal, calibrated decision system with strict separation between **semantic judgment** and **execution permissions**.

- **License**: `Apache-2.0`
- **Version**: `v0.3.1`
- **GitHub**: https://github.com/tahadeab-ai/Hasm-decision
- **Models on Hugging Face**:
  - [`tahadhiab/hasm-decision-mobile`](https://huggingface.co/tahadhiab/hasm-decision-mobile) (**Recommended Default Safe Pack** — `SILMA 137M` LoRA ONNX FP32 — `520.63 MB`, `0/300` parity flips, `0/300` order-reversal flips, `10%` injection ASR, `0.8967` Acc, `128.6 ms` CPU, **5/5 SLA PASS**)
  - [`tahadhiab/hasm-decision-core`](https://huggingface.co/tahadhiab/hasm-decision-core) (`Laya-Arabic 322M` LoRA ONNX FP32 — `1227.87 MB`, `0/300` parity flips, `0.9033` Acc, **4/5 SLA**; `v2.0` hardening in progress for injection ASR `73.3%`, order flips `7.0%`, and OOD FAR `0.2500`)
- **Dataset**: [`tahadhiab/hasm-decision-eval-ar`](https://huggingface.co/datasets/tahadhiab/hasm-decision-eval-ar)
- **Live Studio Space**: [`tahadhiab/hasm-decision-studio`](https://huggingface.co/spaces/tahadhiab/hasm-decision-studio)

## Architecture

```mermaid
flowchart LR
    Input["Arabic / Yemeni Request (Text / Doc)"] --> Pack["Calibrated Pack (ONNX / NCNN)"]
    Pack --> Policy["Execution Permission Gate (SLA / OOS)"]
    Policy --> MCP["MCP Server & FastAPI Endpoint"]
    Policy --> Triage["Doc Triage & RTL Computer Use"]
```

## Verified Suite A Highlights (300 cases)

| Model | Size | Flips | Accuracy | Macro-F1 | ECE | FAR | OOS | SLA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `hasm-rule-baseline` | — | — | `0.5300` | `0.5912` | — | `0.0000` | `0.0000` | Baseline |
| `oddadmix/laya-arabic` (zero-shot) | — | — | `0.8100` | `0.8732` | `0.0723` | `0.5167` | — | Baseline |
| **`hasm-decision-mobile`** | `520.63 MB` | `0/300` | **`0.8967`** | **`0.8767`** | **`0.0198`** | **`0.0333`** | **`0.0000`** | **5/5 PASS** |
| **`hasm-decision-core`** | `1227.87 MB` | `0/300` | **`0.9033`** | **`0.9148`** | **`0.0607`** | `0.2500` | **`0.0000`** | **4/5 PASS** |

See full tables (Suite A, Suite B `5,635` rows, ONNX compression ladder, and CPU latency) in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Quickstart

```bash
# 1. Install package in editable mode
pip install -e .

# 2. Inspect CLI options
hasm-decision --help
hasm --help

# 3. Pull recommended safe pack & start API server
hasm-decision pull mobile --dest ./models/mobile
hasm-decision serve --pack onnx --pack-dir ./models/mobile --port 8080
```

## Testing

```bash
pytest -v
```

---

**Author:** Taha Dhiab (`tahadeab60@gmail.com`) · [GitHub](https://github.com/tahadeab-ai) · [Hugging Face](https://huggingface.co/tahadhiab) · [LinkedIn](https://www.linkedin.com/in/taha-dhiab)
