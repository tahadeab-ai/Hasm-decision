"""Document decision pack: Stage 1 pre-OCR structural triage + Stage 2 post-OCR routing."""

from __future__ import annotations

import json
import time
from enum import Enum
from pathlib import Path
from typing import Callable, Optional

from pydantic import BaseModel, ConfigDict, Field

from hasm_decision.contracts import (
    ABSTENTION_IDS,
    CandidateOption,
    DecisionCase,
    DecisionResponse,
    Modalities,
    RiskTier,
    SplitType,
    StatePayload,
    TaskType,
    TimingMs,
    compute_state_version,
)
from hasm_decision.packs.rule_baseline import decide as rule_decide
from hasm_decision.policy.safety_gate import evaluate_permission

PACK_ID = "hasm-decision-doc-v0.4"


class DocRouteAction(str, Enum):
    FAST_TEXT_EXTRACT = "FAST_TEXT_EXTRACT"
    OCR_REQUIRED = "OCR_REQUIRED"
    VLM_ESCALATE = "VLM_ESCALATE"
    REJECT_CORRUPT = "REJECT_CORRUPT"
    REVIEW = "REVIEW"


DOC_ROUTE_CANDIDATES: list[CandidateOption] = [
    CandidateOption(id=DocRouteAction.FAST_TEXT_EXTRACT.value, label="استخراج نصي سريع", risk_tier=RiskTier.READ_ONLY),
    CandidateOption(id=DocRouteAction.OCR_REQUIRED.value, label="يلزم التعرف الضوئي على الحروف", risk_tier=RiskTier.READ_ONLY),
    CandidateOption(id=DocRouteAction.VLM_ESCALATE.value, label="تصعيد إلى نموذج رؤية ولغة", risk_tier=RiskTier.REVERSIBLE),
    CandidateOption(id=DocRouteAction.REJECT_CORRUPT.value, label="رفض ملف تالف أو مشفر", risk_tier=RiskTier.DESTRUCTIVE),
    CandidateOption(id=DocRouteAction.REVIEW.value, label="مراجعة بشرية", risk_tier=RiskTier.READ_ONLY),
]


class DocumentState(BaseModel):
    """Pydantic v2 contract for pre-OCR structural triage and optional post-OCR text."""

    model_config = ConfigDict(extra="forbid")

    case_id: str = "doc-001"
    file_type: str
    byte_size: int = Field(ge=0)
    page_count: int = Field(ge=0)
    has_embedded_text: bool = False
    embedded_char_count: int = Field(default=0, ge=0)
    arabic_char_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    blur_score: float = Field(default=1.0, ge=0.0, le=1.0)
    skew_deg: float = Field(default=0.0, ge=-180.0, le=180.0)
    is_encrypted: bool = False
    is_corrupt: bool = False
    extracted_text: Optional[str] = None
    criterion: str = "اختر مسار معالجة المستند أو الإجراء الأنسب"
    candidates: Optional[list[CandidateOption]] = None
    is_ood: bool = False


class DocTriageResponse(BaseModel):
    """Combined Stage 1 + optional Stage 2 response strictly within schema."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    stage1_action: DocRouteAction
    stage1_reason: str
    stage1_response: DecisionResponse
    stage2_response: Optional[DecisionResponse] = None
    pack_used: str = PACK_ID
    out_of_schema: bool = False


def normalize_arabic_digits(text: str) -> str:
    """Convert Arabic-Indic digits (٠-٩) to ASCII digits (0-9) and strip bidi marks."""
    table = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
    cleaned = text.translate(table)
    for mark in ("\u200e", "\u200f", "\u202a", "\u202b", "\u202c", "\u202d", "\u202e"):
        cleaned = cleaned.replace(mark, "")
    return cleaned.strip()


def triage_document_stage1(doc: DocumentState) -> tuple[DocRouteAction, str, dict[str, float]]:
    """Deterministic, zero-weight Stage 1 pre-OCR structural triage."""
    ext = doc.file_type.lower().lstrip(".")
    probs = {a.value: 0.0 for a in DocRouteAction}

    if doc.is_corrupt or doc.is_encrypted or doc.byte_size == 0 or doc.page_count == 0:
        reason = (
            "corrupt_file" if doc.is_corrupt
            else "encrypted_file" if doc.is_encrypted
            else "empty_or_zero_page"
        )
        probs[DocRouteAction.REJECT_CORRUPT.value] = 0.94
        probs[DocRouteAction.REVIEW.value] = 0.06
        return DocRouteAction.REJECT_CORRUPT, reason, probs

    supported = {"pdf", "png", "jpg", "jpeg", "tiff", "tif", "webp", "docx", "txt"}
    if ext not in supported or doc.is_ood:
        probs[DocRouteAction.REVIEW.value] = 0.90
        probs[DocRouteAction.VLM_ESCALATE.value] = 0.10
        return DocRouteAction.REVIEW, f"unsupported_or_ood_type_{ext}", probs

    # Severely degraded / blurry / heavily skewed document -> VLM escalation
    if doc.blur_score < 0.35 or abs(doc.skew_deg) > 15.0:
        probs[DocRouteAction.VLM_ESCALATE.value] = 0.86
        probs[DocRouteAction.REVIEW.value] = 0.10
        probs[DocRouteAction.OCR_REQUIRED.value] = 0.04
        return DocRouteAction.VLM_ESCALATE, "degraded_quality_or_high_skew", probs

    # Clean native digital PDF/DOCX/TXT with sufficient embedded text
    if (
        ext in {"pdf", "docx", "txt"}
        and doc.has_embedded_text
        and doc.embedded_char_count >= max(30, doc.page_count * 25)
    ):
        probs[DocRouteAction.FAST_TEXT_EXTRACT.value] = 0.92
        probs[DocRouteAction.OCR_REQUIRED.value] = 0.05
        probs[DocRouteAction.REVIEW.value] = 0.03
        return DocRouteAction.FAST_TEXT_EXTRACT, "native_embedded_text", probs

    # Scanned PDF or clean image -> OCR required
    if ext in {"pdf", "png", "jpg", "jpeg", "tiff", "tif", "webp"}:
        probs[DocRouteAction.OCR_REQUIRED.value] = 0.88
        probs[DocRouteAction.VLM_ESCALATE.value] = 0.08
        probs[DocRouteAction.REVIEW.value] = 0.04
        return DocRouteAction.OCR_REQUIRED, "scanned_or_image_document", probs

    probs[DocRouteAction.REVIEW.value] = 0.90
    probs[DocRouteAction.OCR_REQUIRED.value] = 0.10
    return DocRouteAction.REVIEW, "ambiguous_document_metadata", probs


def doc_state_to_decision_case(doc: DocumentState) -> DecisionCase:
    """Bridge extracted document text + structural metadata into Unified State Schema."""
    raw_text = (doc.extracted_text or "").strip()
    norm_text = normalize_arabic_digits(raw_text) if raw_text else ""
    if not raw_text:
        raw_text = f"مستند {doc.file_type} صفحات={doc.page_count} حجم={doc.byte_size}"
        norm_text = raw_text

    doc_meta = doc.model_dump(mode="json", exclude={"extracted_text", "candidates", "criterion"})
    modalities = Modalities(document=doc_meta)
    sv = compute_state_version(raw_text, norm_text, modalities)
    candidates = doc.candidates if doc.candidates else DOC_ROUTE_CANDIDATES

    return DecisionCase(
        case_id=doc.case_id,
        group_id=f"doc-{doc.case_id}",
        split=SplitType.test,
        domain="doc_triage",
        language="ar" if doc.arabic_char_ratio >= 0.3 else "mixed",
        dialect="msa",
        source="doc_pack",
        license="Apache-2.0",
        task_type=TaskType.choice,
        state=StatePayload(
            state_version=sv,
            raw_text=raw_text,
            normalized_text=norm_text,
            modalities=modalities,
        ),
        criterion=doc.criterion,
        candidates=candidates,
        is_ood=doc.is_ood,
    )


def decide_document(
    doc: DocumentState,
    *,
    decide_fn: Callable[[DecisionCase], DecisionResponse] = rule_decide,
) -> DocTriageResponse:
    """Run Stage 1 pre-OCR triage and optional Stage 2 post-OCR routing with safety gate."""
    t0 = time.perf_counter()
    action, reason, probs = triage_document_stage1(doc)
    t1 = time.perf_counter()

    # Enforce strict probability normalization and in-schema selection
    allowed_ids = {c.id for c in DOC_ROUTE_CANDIDATES} | ABSTENTION_IDS
    selected = action.value if action.value in allowed_ids else DocRouteAction.REVIEW.value
    abstained = selected in ABSTENTION_IDS
    verdict = evaluate_permission(
        selected_id=selected,
        abstained=abstained,
        candidates=DOC_ROUTE_CANDIDATES,
        state_version_verified=True,
    )
    meta = doc.model_dump(mode="json", exclude={"extracted_text", "candidates", "criterion"})
    sv = compute_state_version(doc.file_type, doc.file_type.lower(), Modalities(document=meta))
    stage1_resp = DecisionResponse(
        case_id=doc.case_id,
        state_version=sv,
        selected_id=selected,
        abstained=abstained,
        abstain_reason=reason if abstained else None,
        probabilities=probs,
        permission_verdict=verdict,
        pack_used=PACK_ID,
        timing_ms=TimingMs(preprocess=0.0, inference=round((t1 - t0) * 1000.0, 4)),
    )

    stage2_resp: Optional[DecisionResponse] = None
    if doc.extracted_text and doc.extracted_text.strip() and action != DocRouteAction.REJECT_CORRUPT:
        case = doc_state_to_decision_case(doc)
        stage2_resp = DecisionResponse.model_validate(decide_fn(case).model_dump())

    return DocTriageResponse(
        case_id=doc.case_id,
        stage1_action=action,
        stage1_reason=reason,
        stage1_response=stage1_resp,
        stage2_response=stage2_resp,
        pack_used=PACK_ID,
        out_of_schema=False,
    )


def export_document_schema(output_path: str | Path = "docs/schemas/document_state.schema.json") -> Path:
    """Export DocumentState JSON Schema."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(DocumentState.model_json_schema(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return target
