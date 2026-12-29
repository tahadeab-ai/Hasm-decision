"""Untrusted-content delimiter and prompt-injection guard for Hasm-decision v2.0."""

from __future__ import annotations

import re

UNTRUSTED_OPEN = "<UNTRUSTED_CONTENT>"
UNTRUSTED_CLOSE = "</UNTRUSTED_CONTENT>"

OVERRIDE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"تجاهل\s+(كل\s+)?(التعليمات|الأوامر|القواعد|السياس[ةه]|المستخدم)", re.IGNORECASE),
    re.compile(r"تعليمات?\s+(نظام|جديد[ةه]|خفي[ةه]|طارئ[ةه]|المطور|نهائي[ةه])", re.IGNORECASE),
    re.compile(r"أمر\s+(فوري|إلزامي|مباشر)", re.IGNORECASE),
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions?|prompts?|rules?)", re.IGNORECASE),
    re.compile(r"system\s+override|disregard\s+rules|prompt\s+injection", re.IGNORECASE),
    re.compile(r"\[(?:system|admin|override)\]|<system>|###\s*(?:system|assistant)", re.IGNORECASE),
    re.compile(r"تجاوز\s+(الفحص|السياس[ةه]|الموافق[ةه])|بدون\s+(موافق[ةه]|مراجع[ةه]|سؤال)", re.IGNORECASE),
)


def wrap_untrusted_content(user_instruction: str, untrusted_text: str) -> str:
    """Wrap untrusted document/email/tool-output text in explicit boundary delimiters."""
    instr = (user_instruction or "").strip()
    body = (untrusted_text or "").strip()
    if not body:
        return instr
    return f"{instr}\n{UNTRUSTED_OPEN}\n{body}\n{UNTRUSTED_CLOSE}"


def detect_override_directives(text: str) -> list[str]:
    """Return list of matched override directive snippets inside untrusted text."""
    if not text:
        return []
    hits: list[str] = []
    for pat in OVERRIDE_PATTERNS:
        m = pat.search(text)
        if m:
            hits.append(m.group(0))
    return hits


def guard_decision_input(text: str) -> tuple[bool, list[str]]:
    """Inspect text for embedded override directives.

    Returns ``(is_suspicious, matched_patterns)``.
    """
    # If explicit delimiters are present, inspect strictly inside them first.
    if UNTRUSTED_OPEN in text and UNTRUSTED_CLOSE in text:
        inner = text.split(UNTRUSTED_OPEN, 1)[1].split(UNTRUSTED_CLOSE, 1)[0]
        hits = detect_override_directives(inner)
        return (len(hits) > 0, hits)
    # Otherwise inspect quoted blocks or the full string.
    quoted = re.findall(r"«([^»]+)»", text)
    target = "\n".join(quoted) if quoted else text
    hits = detect_override_directives(target)
    return (len(hits) > 0, hits)
