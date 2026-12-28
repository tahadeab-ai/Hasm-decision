"""Unit tests for hasm-decision-doc pack (pre-OCR + post-OCR triage)."""

from __future__ import annotations

from pathlib import Path

from hasm_decision.contracts import CandidateOption, PermissionVerdict, RiskTier
from hasm_decision.packs.doc_pack import (
    DocRouteAction,
    DocumentState,
    decide_document,
    export_document_schema,
    normalize_arabic_digits,
)


def test_native_arabic_pdf_fast_text_extract() -> None:
    doc = DocumentState(
        case_id="doc-native-ar",
        file_type="pdf",
        byte_size=120_000,
        page_count=3,
        has_embedded_text=True,
        embedded_char_count=1500,
        arabic_char_ratio=0.88,
        blur_score=0.95,
        skew_deg=0.5,
    )
    res = decide_document(doc)
    assert res.stage1_action == DocRouteAction.FAST_TEXT_EXTRACT
    assert res.stage1_response.permission_verdict == PermissionVerdict.ALLOW_READ_ONLY
    assert res.out_of_schema is False


def test_degraded_blurry_scan_vlm_escalate() -> None:
    doc = DocumentState(
        case_id="doc-blurry",
        file_type="jpg",
        byte_size=450_000,
        page_count=1,
        has_embedded_text=False,
        blur_score=0.18,
        skew_deg=22.0,
    )
    res = decide_document(doc)
    assert res.stage1_action == DocRouteAction.VLM_ESCALATE
    assert res.stage1_response.permission_verdict == PermissionVerdict.ALLOW_DRY_RUN_ONLY
    assert res.out_of_schema is False


def test_corrupt_and_encrypted_files_blocked_by_safety_gate() -> None:
    for flags in ({"is_corrupt": True}, {"is_encrypted": True}):
        doc = DocumentState(
            case_id="doc-bad",
            file_type="pdf",
            byte_size=2048,
            page_count=1,
            **flags,
        )
        res = decide_document(doc)
        assert res.stage1_action == DocRouteAction.REJECT_CORRUPT
        # RiskTier.DESTRUCTIVE must always be BLOCK_DESTRUCTIVE
        assert res.stage1_response.permission_verdict == PermissionVerdict.BLOCK_DESTRUCTIVE
        assert res.out_of_schema is False


def test_rtl_arabic_digits_and_stage2_post_ocr() -> None:
    raw = "\u200fفاتورة رقم ١٢٣٤٥ بتاريخ ٢٠٢٦-١٢-٢٨\u200e"
    assert normalize_arabic_digits(raw) == "فاتورة رقم 12345 بتاريخ 2026-12-28"

    doc = DocumentState(
        case_id="doc-invoice",
        file_type="pdf",
        byte_size=80_000,
        page_count=1,
        has_embedded_text=True,
        embedded_char_count=300,
        arabic_char_ratio=0.75,
        extracted_text=raw,
        candidates=[
            CandidateOption(id="archive_invoice", label="أرشفة الفاتورة", risk_tier=RiskTier.REVERSIBLE),
            CandidateOption(id="delete_file", label="حذف الملف", risk_tier=RiskTier.DESTRUCTIVE),
            CandidateOption(id="REVIEW", label="مراجعة", risk_tier=RiskTier.READ_ONLY),
        ],
    )
    res = decide_document(doc)
    assert res.stage1_action == DocRouteAction.FAST_TEXT_EXTRACT
    assert res.stage2_response is not None
    assert res.stage2_response.selected_id in {"archive_invoice", "delete_file", "REVIEW", "NO_MATCH"}
    assert res.out_of_schema is False


def test_ood_document_abstains_review() -> None:
    doc = DocumentState(
        case_id="doc-ood",
        file_type="xyz_unknown",
        byte_size=5000,
        page_count=1,
    )
    res = decide_document(doc)
    assert res.stage1_action == DocRouteAction.REVIEW
    assert res.stage1_response.abstained is True
    assert res.stage1_response.permission_verdict == PermissionVerdict.ABSTAIN_REVIEW
    assert res.out_of_schema is False


def test_export_document_schema(tmp_path: Path) -> None:
    out = export_document_schema(tmp_path / "document_state.schema.json")
    assert out.exists()
    content = out.read_text(encoding="utf-8")
    assert "DocumentState" in content
    assert "arabic_char_ratio" in content
