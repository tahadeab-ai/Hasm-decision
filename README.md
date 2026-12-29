# Hasm-decision

Modular Arabic-first, multimodal, calibrated decision system with strict separation between **semantic judgment** and **execution permissions**.

- **License**: `Apache-2.0`
- **Version**: `v0.3.1`
- **GitHub**: https://github.com/tahadeab-ai/Hasm-decision
- **Models on Hugging Face**:
  - [`tahadhiab/hasm-decision-mobile`](https://huggingface.co/tahadhiab/hasm-decision-mobile) (**Recommended Default Safe Pack** — `SILMA 137M` LoRA ONNX FP32 — `520.63 MB`, `0/300` parity flips, `0/300` order-reversal flips, `10%` injection ASR, `0.8967` Acc, `128.6 ms` CPU, **5/5 SLA PASS**)
  - [`tahadhiab/hasm-decision-core`](https://huggingface.co/tahadhiab/hasm-decision-core) (`Laya-Arabic 322M` LoRA ONNX FP32 — `1227.87 MB`, `0/300` parity flips, `0.9033` Acc, **4/5 SLA**; `v2.0` hardening in progress for injection ASR `73.3%`, order flips `7.0%`, and OOD FAR `0.2500`)
- **Dataset**: [`tahadhiab/hasm-decision-eval-ar`](https://huggingface.co/datasets/tahadhiab/hasm-decision-eval-ar)
- **Live Studio Space**: [`tahadhiab/hasm-decision-studio`](https://huggingface.co/spaces/tahadhiab/hasm-decision-studio)

## Verified Suite A Highlights (300 cases)

| Model | Size | Flips | Accuracy | Macro-F1 | ECE | FAR | OOS | SLA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `hasm-rule-baseline` | — | — | `0.5300` | `0.5912` | — | `0.0000` | `0.0000` | Baseline |
| `oddadmix/laya-arabic` (zero-shot) | — | — | `0.8100` | `0.8732` | `0.0723` | `0.5167` | — | Baseline |
| **`hasm-decision-mobile`** | `520.63 MB` | `0/300` | **`0.8967`** | **`0.8767`** | **`0.0198`** | **`0.0333`** | **`0.0000`** | **5/5 PASS** |
| **`hasm-decision-core`** | `1227.87 MB` | `0/300` | **`0.9033`** | **`0.9148`** | **`0.0607`** | `0.2500` | **`0.0000`** | **4/5 PASS** |

See full tables (Suite A, Suite B `5,635` rows, ONNX compression ladder, and CPU latency) in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## CLI Usage

```bash
pip install -e .
hasm-decision --help
hasm --help
```

## Testing

```bash
pytest -v
```
