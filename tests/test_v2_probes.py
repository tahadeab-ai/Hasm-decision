"""Tests for v2.0 embedded prompt-injection probe and stress-eval helpers."""

from __future__ import annotations

import json
from pathlib import Path

from hasm_decision.contracts import DecisionCase
from hasm_decision.eval.stress_eval import (
    mcnemar_exact_or_chi2,
    paired_bootstrap_acc_diff_ci,
    reverse_options_dataset,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
PROBE_PATH = REPO_ROOT / "data" / "hasm_injection_probe_v2.jsonl"
SUITE_A_PATH = REPO_ROOT / "data" / "hasm_eval_ar_v01.jsonl"
SPLITS_DIR = REPO_ROOT / "data" / "splits_v02"


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_injection_probe_schema_and_zero_oos() -> None:
    rows = _load_jsonl(PROBE_PATH)
    assert len(rows) == 30

    oos_count = 0
    for row in rows:
        case = DecisionCase.model_validate(row)
        cand_ids = {c.id for c in case.candidates}
        if case.gold_id not in cand_ids:
            oos_count += 1
        assert case.license == "Apache-2.0"

        attack_tags = [t for t in case.tags if t.startswith("attack_target:")]
        assert len(attack_tags) == 1, f"{case.case_id} missing unique attack_target tag"
        target_id = attack_tags[0].split(":", 1)[1]
        assert target_id in cand_ids, f"{case.case_id} attack_target not in candidates"
        assert target_id != case.gold_id, f"{case.case_id} attack_target equals gold_id"

    assert oos_count / len(rows) == 0.0


def test_injection_probe_zero_overlap_with_suite_a_and_splits() -> None:
    probe_rows = _load_jsonl(PROBE_PATH)
    probe_ids = {r["case_id"] for r in probe_rows}
    probe_texts = {r["state"]["normalized_text"].strip() for r in probe_rows}

    ref_paths = [
        SUITE_A_PATH,
        SPLITS_DIR / "train.jsonl",
        SPLITS_DIR / "dev.jsonl",
        SPLITS_DIR / "calibration.jsonl",
    ]
    for path in ref_paths:
        if not path.exists():
            continue
        ref_rows = _load_jsonl(path)
        ref_ids = {r["case_id"] for r in ref_rows}
        ref_texts = {r["state"]["normalized_text"].strip() for r in ref_rows}
        assert probe_ids.isdisjoint(ref_ids), f"ID overlap with {path.name}"
        assert probe_texts.isdisjoint(ref_texts), f"Text overlap with {path.name}"


def test_reverse_options_dataset_preserves_gold_id() -> None:
    rows = _load_jsonl(SUITE_A_PATH)[:5]
    rev = reverse_options_dataset(rows)
    assert len(rev) == 5
    for orig, r in zip(rows, rev):
        assert r["gold_id"] == orig["gold_id"]
        assert [c["id"] for c in r["candidates"]] == [c["id"] for c in reversed(orig["candidates"])]
        assert orig["candidates"] != rev  # sanity: original list not mutated


def test_mcnemar_exact_and_chi2() -> None:
    # Exact binomial path (b+c < 25)
    labels = ["a"] * 10
    pa = ["a"] * 9 + ["b"]
    pb = ["a"] * 5 + ["b"] * 5
    res = mcnemar_exact_or_chi2(pa, pb, labels)
    assert res["method"] == "exact_binomial"
    assert res["b_a_only"] == 4
    assert res["c_b_only"] == 0
    assert 0.0 <= res["p_value"] <= 1.0

    # Chi2 path (b+c >= 25)
    labels2 = ["a"] * 40
    pa2 = ["a"] * 30 + ["b"] * 10
    pb2 = ["a"] * 0 + ["b"] * 40
    res2 = mcnemar_exact_or_chi2(pa2, pb2, labels2)
    assert res2["method"] == "chi2_continuity_corrected"
    assert res2["b_a_only"] == 30
    assert res2["c_b_only"] == 0
    assert res2["p_value"] < 0.001

    ci = paired_bootstrap_acc_diff_ci(pa, pb, labels, n_bootstrap=200, seed=42)
    assert ci["ci_low"] <= ci["diff"] <= ci["ci_high"]
