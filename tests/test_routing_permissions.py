from pathlib import Path

import pytest

from eval.run_eval import load_cases
from hasm_decision.contracts import PermissionVerdict
from hasm_decision.packs.rule_baseline import decide

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample_dryrun.jsonl"


@pytest.mark.parametrize("case_id, choice", [("exec-001", "list_files"), ("exec-002", "show_draft")])
def test_stale_state_revokes_permission_without_changing_route(case_id, choice):
    case = next(c for c in load_cases(SAMPLE) if c.case_id == case_id)
    fresh = decide(case)
    stale = decide(case, state_version_verified=False)
    assert fresh.selected_id == stale.selected_id == choice
    assert fresh.probabilities == stale.probabilities
    assert fresh.permission_verdict == PermissionVerdict.ALLOW_READ_ONLY
    assert stale.permission_verdict == PermissionVerdict.ABSTAIN_REVIEW


def test_strict_threshold_fails_closed():
    case = next(c for c in load_cases(SAMPLE) if c.case_id == "exec-001")
    result = decide(case, abstain_threshold=1.0)
    assert result.abstained
    assert result.selected_id in {"REVIEW", "NO_MATCH"}
    assert result.permission_verdict == PermissionVerdict.ABSTAIN_REVIEW
