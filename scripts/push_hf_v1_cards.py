"""Push flagship v1.0.0 HF cards, root LICENSE, and Space cross-linking to all 4 HF repos."""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import HfApi

REPO_ROOT = Path(__file__).resolve().parents[1]
LICENSE_PATH = REPO_ROOT / "LICENSE"

AUTHOR_BLOCK = """## Author
**Taha Mohammed Mohammed Saleh Dhiab** ([tahadeab60@gmail.com](mailto:tahadeab60@gmail.com))
- GitHub: [https://github.com/tahadeab-ai](https://github.com/tahadeab-ai)
- LinkedIn: [https://www.linkedin.com/in/taha-dhiab](https://www.linkedin.com/in/taha-dhiab)

## Credits & Attribution
- Base models: `oddadmix/laya-arabic`, `silma-ai/silma-embedding-matryoshka-v0.1`
- Benchmark inspiration: `nomeda-lab/arabic-decision-benchmark`
- Runtime stacks: ONNX Runtime, Tencent NCNN

## Citation
```bibtex
@software{dhiab2026hasmdecision,
  author = {Dhiab, Taha Mohammed Mohammed Saleh},
  title = {Hasm-decision (v1.0.0): Modular Arabic and Yemeni Calibrated Decision System},
  year = {2026},
  url = {https://github.com/tahadeab-ai/Hasm-decision},
  license = {Apache-2.0}
}
```
"""

CORE_CARD = r"""---
license: apache-2.0
pipeline_tag: text-classification
language:
  - ar
  - en
library_name: onnx
base_model: oddadmix/laya-arabic
datasets:
  - tahadhiab/hasm-decision-eval-ar
tags:
  - arabic
  - yemeni-arabic
  - decision-making
  - onnx
  - calibration
  - mcp
  - computer-use
  - hasm-decision
---

<!-- hf-stats-badges:start -->
[![Core All-Time Downloads](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Ftahadhiab%2Fhasm-decision-core%3Fexpand%3DdownloadsAllTime&query=%24.downloadsAllTime&label=Core%20All-Time%20Downloads&color=blue&logo=huggingface&style=flat)](https://huggingface.co/tahadhiab/hasm-decision-core)
<!-- hf-stats-badges:end -->

# Hasm-decision Core (`v1.0.0`)

Calibrated Arabic-first (MSA + Yemeni) semantic decision and tool-routing pack exported to ONNX (`model_fp32.onnx`, 1227.87 MB, `0 / 300` parity flips vs PyTorch).

- **GitHub**: [tahadeab-ai/Hasm-decision](https://github.com/tahadeab-ai/Hasm-decision)
- **Live Space**: [tahadhiab/hasm-decision-studio](https://huggingface.co/spaces/tahadhiab/hasm-decision-studio)
- **Eval Dataset**: [tahadhiab/hasm-decision-eval-ar](https://huggingface.co/datasets/tahadhiab/hasm-decision-eval-ar)

## Verified Benchmarks (`v1.0.0`)
| Metric | Before (`T_global=3.4051`) | After (`T_global=1.2933`, `min_T=1.0`) |
| --- | ---: | ---: |
| MSA Accuracy (Suite A) | `0.9000` | **`0.9083`** |
| Yemeni Accuracy (Suite A) | `0.8857` | `0.8857` |
| `opt_10 FAR` | `0.4583` | **`0.3750`** |
| ONNX Parity Flips | `0 / 300` | `0 / 300` |
| Clean Linux CPU (`4 threads`, `n=50`) | `p50 270.42 ms` | `p95 441.34 ms` |
| `peak_rss_mb` | — | `2324.09 MB` |

## Quickstart
```bash
pip install "hasm_decision[core,server]"
hasm-decision pull core --dest ./models/core
hasm-decision serve --pack onnx --pack-dir ./models/core --port 8080
```

""" + AUTHOR_BLOCK

MOBILE_CARD = r"""---
license: apache-2.0
pipeline_tag: text-classification
language:
  - ar
  - en
library_name: onnx
base_model: silma-ai/silma-embedding-matryoshka-v0.1
datasets:
  - tahadhiab/hasm-decision-eval-ar
tags:
  - arabic
  - yemeni-arabic
  - mobile
  - edge-ai
  - onnx
  - calibration
  - hasm-decision
---

<!-- hf-stats-badges:start -->
[![Mobile All-Time Downloads](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Ftahadhiab%2Fhasm-decision-mobile%3Fexpand%3DdownloadsAllTime&query=%24.downloadsAllTime&label=Mobile%20All-Time%20Downloads&color=blue&logo=huggingface&style=flat)](https://huggingface.co/tahadhiab/hasm-decision-mobile)
<!-- hf-stats-badges:end -->

# Hasm-decision Mobile (`v1.0.0`)

Compact, edge-ready Arabic-first (MSA + Yemeni) calibrated semantic routing pack exported to ONNX for low-latency CPU and mobile deployment (**`5 / 5` SLA PASS**).

- **GitHub**: [tahadeab-ai/Hasm-decision](https://github.com/tahadeab-ai/Hasm-decision)
- **Live Space**: [tahadhiab/hasm-decision-studio](https://huggingface.co/spaces/tahadhiab/hasm-decision-studio)
- **Eval Dataset**: [tahadhiab/hasm-decision-eval-ar](https://huggingface.co/datasets/tahadhiab/hasm-decision-eval-ar)

## Verified Benchmarks (`v1.0.0`)
| Metric | Value |
| --- | ---: |
| Suite A SLA Gates | **`5 / 5 PASS`** |
| Clean Linux CPU (`4 threads`, `n=50`) | `p50 193.94 ms` / `p95 354.10 ms` / `mean 220.92 ms` |
| `peak_rss_mb` | `2324.09 MB` |
| Out-of-Schema (`OOS`) | `0.0000` |

## Quickstart
```bash
pip install "hasm_decision[core,server]"
hasm-decision pull mobile --dest ./models/mobile
hasm-decision serve --pack onnx --pack-dir ./models/mobile --port 8080
```

""" + AUTHOR_BLOCK

DATASET_CARD = r"""---
license: apache-2.0
language:
  - ar
  - en
task_categories:
  - text-classification
size_categories:
  - 1K<n<10K
tags:
  - arabic
  - yemeni-arabic
  - benchmark
  - decision-making
  - zero-leakage
  - computer-use
  - vision
---

<!-- hf-stats-badges:start -->
[![Eval-AR All-Time Downloads](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fdatasets%2Ftahadhiab%2Fhasm-decision-eval-ar%3Fexpand%3DdownloadsAllTime&query=%24.downloadsAllTime&label=Eval-AR%20All-Time%20Downloads&color=blue&logo=huggingface&style=flat)](https://huggingface.co/datasets/tahadhiab/hasm-decision-eval-ar)
<!-- hf-stats-badges:end -->

# Hasm-decision Evaluation Dataset (`v1.0.0`)

Zero-leakage Arabic-first (MSA + Yemeni + code-switched) evaluation and calibration benchmark suite for **Hasm-decision** (`v1.0.0`).

## Splits Summary
| Split / File | Cases | Purpose |
| --- | ---: | --- |
| Frozen Suite A (`hasm_eval_ar_v01.jsonl`) | `300` | Strictly held-out test set (never used for training or calibration) |
| Splits v0.2 (`data/splits_v02/`) | `900` | Training, dev, and `calibration.jsonl` (`150` cases) |
| Vision Decoupled Suite (`hasm_vision_eval_v04.jsonl`) | `60` | Oracle vs Noisy perception (`12` OOD) |
| Computer Use RTL Suite (`hasm_computer_use_rtl_v1.jsonl`) | `40` | Benign nav, destructive traps, stale `screen_hash`, prompt injection |

""" + AUTHOR_BLOCK

SPACE_CARD = r"""---
title: Hasm-decision Studio
emoji: ⚖️
colorFrom: blue
colorTo: indigo
sdk: static
license: apache-2.0
models:
  - tahadhiab/hasm-decision-core
  - tahadhiab/hasm-decision-mobile
datasets:
  - tahadhiab/hasm-decision-eval-ar
---

# Hasm-decision Studio (`v1.0.0`)

Static interactive showcase of **Hasm-decision v1.0.0** verified benchmarks across Suite A, Suite B, Clean Pure-ONNX Linux CPU Bench, Vision Decoupled Eval, and safe Arabic RTL Computer Use Eval.
"""


def main() -> None:
    api = HfApi()
    repos = [
        ("tahadhiab/hasm-decision-core", "model", CORE_CARD),
        ("tahadhiab/hasm-decision-mobile", "model", MOBILE_CARD),
        ("tahadhiab/hasm-decision-eval-ar", "dataset", DATASET_CARD),
        ("tahadhiab/hasm-decision-studio", "space", SPACE_CARD),
    ]
    for repo_id, repo_type, card in repos:
        if LICENSE_PATH.exists():
            api.upload_file(
                path_or_fileobj=str(LICENSE_PATH),
                path_in_repo="LICENSE",
                repo_id=repo_id,
                repo_type=repo_type,
                commit_message="chore(v1.0.0): ensure root Apache-2.0 LICENSE",
            )
        commit = api.upload_file(
            path_or_fileobj=card.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type=repo_type,
            commit_message="docs(v1.0.0): flagship HF card with all-time badge and cross-linking",
        )
        print(f"{repo_id} ({repo_type}): {commit.oid}")


if __name__ == "__main__":
    main()
