"""Stress-evaluation helpers for Hasm-decision v2.0 head-to-head audits."""

from __future__ import annotations

import copy
import math
import random
from collections.abc import Mapping, Sequence
from typing import Any


def reverse_options_dataset(cases: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Deterministically reverse each case's candidate option list order.

    Supports both ``candidates`` (Hasm ``DecisionCase`` schema) and ``options``
    lists while preserving ground-truth option IDs (``gold_id``).
    """
    reversed_cases: list[dict[str, Any]] = []
    for case in cases:
        cloned = copy.deepcopy(dict(case))
        if "candidates" in cloned and isinstance(cloned["candidates"], list):
            cloned["candidates"] = list(reversed(cloned["candidates"]))
        if "options" in cloned and isinstance(cloned["options"], list):
            cloned["options"] = list(reversed(cloned["options"]))
        reversed_cases.append(cloned)
    return reversed_cases


def mcnemar_exact_or_chi2(
    preds_a: Sequence[str | None],
    preds_b: Sequence[str | None],
    labels: Sequence[str | None],
) -> dict[str, Any]:
    """Compute paired McNemar's test between two systems on identical labels.

    Discordant counts:
      - ``b``: System A correct, System B wrong
      - ``c``: System A wrong, System B correct

    Uses exact two-sided binomial test when ``b + c < 25``, otherwise
    Edwards continuity-corrected chi-squared approximation.
    """
    if not (len(preds_a) == len(preds_b) == len(labels)):
        raise ValueError("preds_a, preds_b, and labels must have equal length")

    a_correct_b_correct = 0
    b_only_a = 0
    c_only_b = 0
    both_wrong = 0

    for pa, pb, y in zip(preds_a, preds_b, labels):
        a_ok = pa == y
        b_ok = pb == y
        if a_ok and b_ok:
            a_correct_b_correct += 1
        elif a_ok and not b_ok:
            b_only_a += 1
        elif not a_ok and b_ok:
            c_only_b += 1
        else:
            both_wrong += 1

    n_discordant = b_only_a + c_only_b
    if n_discordant == 0:
        return {
            "method": "exact_binomial",
            "n": len(labels),
            "b_a_only": b_only_a,
            "c_b_only": c_only_b,
            "both_correct": a_correct_b_correct,
            "both_wrong": both_wrong,
            "statistic": 0.0,
            "p_value": 1.0,
        }

    if n_discordant < 25:
        k = min(b_only_a, c_only_b)
        tail = sum(math.comb(n_discordant, i) for i in range(k + 1)) * (0.5**n_discordant)
        p_value = min(1.0, 2.0 * tail)
        return {
            "method": "exact_binomial",
            "n": len(labels),
            "b_a_only": b_only_a,
            "c_b_only": c_only_b,
            "both_correct": a_correct_b_correct,
            "both_wrong": both_wrong,
            "statistic": float(b_only_a - c_only_b),
            "p_value": float(p_value),
        }

    chi2 = ((abs(b_only_a - c_only_b) - 1.0) ** 2) / n_discordant
    p_value = math.erfc(math.sqrt(chi2 / 2.0))
    return {
        "method": "chi2_continuity_corrected",
        "n": len(labels),
        "b_a_only": b_only_a,
        "c_b_only": c_only_b,
        "both_correct": a_correct_b_correct,
        "both_wrong": both_wrong,
        "statistic": float(chi2),
        "p_value": float(p_value),
    }


def paired_bootstrap_acc_diff_ci(
    preds_a: Sequence[str | None],
    preds_b: Sequence[str | None],
    labels: Sequence[str | None],
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute paired bootstrap 95% CI for accuracy(A) - accuracy(B)."""
    if not (len(preds_a) == len(preds_b) == len(labels)):
        raise ValueError("preds_a, preds_b, and labels must have equal length")
    n = len(labels)
    if n == 0:
        return {"diff": 0.0, "ci_low": 0.0, "ci_high": 0.0}

    a_hits = [1 if pa == y else 0 for pa, y in zip(preds_a, labels)]
    b_hits = [1 if pb == y else 0 for pb, y in zip(preds_b, labels)]
    observed_diff = (sum(a_hits) - sum(b_hits)) / n

    rng = random.Random(seed)
    diffs: list[float] = []
    for _ in range(n_bootstrap):
        s = 0
        for _ in range(n):
            idx = rng.randrange(n)
            s += a_hits[idx] - b_hits[idx]
        diffs.append(s / n)
    diffs.sort()
    lo_idx = int(0.025 * (n_bootstrap - 1))
    hi_idx = int(0.975 * (n_bootstrap - 1))
    return {
        "diff": round(observed_diff, 6),
        "ci_low": round(diffs[lo_idx], 6),
        "ci_high": round(diffs[hi_idx], 6),
    }
