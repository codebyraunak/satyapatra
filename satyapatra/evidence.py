"""Phase 3: Evidence-Aware Financial Verification.

Prevents mathematical self-consistency from being mistaken for direct visual evidence.
Classifies every extracted field into one of five explicit visual-evidence states:
  1. DIRECT_VISIBLE             - crisp perceptual support (high token prob, low entropy, non-occluded region)
  2. PARTIAL_VISIBLE            - moderate perceptual uncertainty, not merely derived from sibling fields
  3. UNREADABLE                 - explicit abstention or unreadable/severely degraded visual region
  4. INFERRED_FROM_OTHER_FIELDS - value is algebraically derivable from sibling fields while lacking
                                  crisp direct visual certainty (e.g., VLM sums subtotal+tax or copies total)
  5. ARITHMETIC_ONLY_UNVERIFIED - satisfies accounting equations without direct visual proof (e.g., local
                                  smudge/occlusion in the field band, missing token logits, or view disagreement)

Design principle:
  - Failing a mathematical invariant CAN falsify a visually sharp reading (printed source-document errors).
  - Passing a mathematical invariant MUST NOT verify or discount risk for a field lacking DIRECT_VISIBLE evidence.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from satyapatra.gst_utils import parse_numeric_amount
from satyapatra.schemas import (
    ImageQualityReport,
    ReReadTrace,
    TokenUncertainty,
    VisualEvidenceStatus,
)

_ARITHMETIC_INVARIANTS = {
    "INV_TAX_EQUATION",
    "INV_SUBTOTAL_SUM",
    "INV_LINE_ITEMS_MATH",
    "CORD_TOTAL_EQUATION",
    "CORD_LINE_SUM_CHECK",
}

_DERIVABLE_FINANCIAL_FIELDS = {
    "subtotal",
    "tax_amount",
    "cgst_amount",
    "sgst_amount",
    "igst_amount",
    "grand_total",
}


def _approx_eq(a: float, b: float, rel_tol: float = 0.02, abs_tol: float = 2.0) -> bool:
    return abs(a - b) <= max(abs_tol, rel_tol * max(abs(a), abs(b), 1.0))


def is_algebraically_derivable(
    field_name: str,
    value: Any,
    extracted: Dict[str, Any],
    schema_type: str = "gst_invoice",
) -> Tuple[bool, str]:
    """Return True if `value` matches an exact algebraic function of sibling extracted fields."""
    if field_name not in _DERIVABLE_FINANCIAL_FIELDS:
        return False, ""
    v = parse_numeric_amount(value)
    if v is None:
        return False, ""

    subtotal = parse_numeric_amount(extracted.get("subtotal"))
    grand_total = parse_numeric_amount(extracted.get("grand_total"))
    discount = parse_numeric_amount(extracted.get("discount_amount")) or 0.0
    if schema_type == "cord_receipt":
        tax = parse_numeric_amount(extracted.get("tax_amount"))
        service = parse_numeric_amount(extracted.get("service_charge")) or 0.0
        taxes = (tax or 0.0) + service
    else:
        cgst = parse_numeric_amount(extracted.get("cgst_amount")) or 0.0
        sgst = parse_numeric_amount(extracted.get("sgst_amount")) or 0.0
        igst = parse_numeric_amount(extracted.get("igst_amount")) or 0.0
        taxes = cgst + sgst + igst

    line_items = extracted.get("line_items") or []
    item_vals = [
        parse_numeric_amount(it.get("line_total"))
        for it in line_items
        if isinstance(it, dict) and parse_numeric_amount(it.get("line_total")) is not None
    ]
    item_sum = sum(x for x in item_vals if x is not None) if item_vals else None

    if field_name == "grand_total":
        if subtotal is not None:
            if _approx_eq(v, subtotal - abs(discount) + taxes):
                return True, "equals (subtotal - discount + tax)"
            if _approx_eq(v, subtotal):
                return True, "equals subtotal"
        if item_sum is not None and _approx_eq(v, item_sum + taxes - abs(discount)):
            return True, "equals sum(line_items) + tax"
    elif field_name == "subtotal":
        if grand_total is not None:
            if _approx_eq(v, grand_total):
                return True, "equals grand_total"
            if _approx_eq(v, grand_total - taxes + abs(discount)):
                return True, "equals grand_total - tax"
        if item_sum is not None and _approx_eq(v, item_sum):
            return True, "equals sum(line_items)"
    elif field_name in {"tax_amount", "cgst_amount", "sgst_amount", "igst_amount"}:
        if subtotal is not None and grand_total is not None:
            if _approx_eq(v, grand_total - subtotal):
                return True, "equals grand_total - subtotal"
            if v == 0.0 and _approx_eq(subtotal, grand_total):
                return True, "inferred 0 tax because subtotal == grand_total"

    return False, ""


def classify_field_visual_evidence(
    field_name: str,
    value: Any,
    extracted: Dict[str, Any],
    token_unc: TokenUncertainty,
    quality_report: ImageQualityReport,
    region_evidence: Optional[Dict[str, Any]],
    passed_invariants: List[str],
    failed_invariants: List[str],
    reread_trace: Optional[ReReadTrace],
    schema_type: str = "gst_invoice",
) -> Tuple[VisualEvidenceStatus, str]:
    """Classify visual evidence supporting an extracted field into 5 conservative states."""
    reg = region_evidence or {}
    has_local_occ = bool(reg.get("has_local_occlusion", False))
    is_local_blur = bool(reg.get("is_locally_blurred", False))
    occ_note = str(reg.get("occlusion_note", ""))

    # 1. UNREADABLE: abstained, or severely degraded / locally blurred without readable certainty
    if value is None:
        return VisualEvidenceStatus.UNREADABLE, "Model abstained (field missing or unreadable)."
    if is_local_blur and token_unc.estimated and token_unc.min_token_prob < 0.70:
        return (
            VisualEvidenceStatus.UNREADABLE,
            f"Local region unreadable ({occ_note}; min_tok_p={token_unc.min_token_prob:.2f}).",
        )
    if quality_report.is_severely_degraded and token_unc.estimated and token_unc.min_token_prob < 0.55:
        return (
            VisualEvidenceStatus.UNREADABLE,
            f"Severely degraded scan (Q={quality_report.quality_score:.2f}) with low token prob ({token_unc.min_token_prob:.2f}).",
        )

    derivable, deriv_reason = is_algebraically_derivable(
        field_name, value, extracted, schema_type=schema_type
    )
    has_math_pass = any(inv in _ARITHMETIC_INVARIANTS for inv in passed_invariants)
    has_independent_words = "INV_WORDS_MATCH_TOTAL" in passed_invariants
    # Information-theoretic >1-bit uncertainty gate: both low min token prob (<0.75) AND
    # Shannon entropy > 0.72 nats (> ln 2 = 0.693, >=2 competing token hypotheses), avoiding
    # false flags on benign JSON decimal-formatting uncertainty (~0.55-0.65 nats).
    weak_token_visual = token_unc.estimated and (
        token_unc.min_token_prob < 0.75 and token_unc.max_token_entropy > 0.72
    )
    moderate_token_visual = token_unc.estimated and (
        token_unc.min_token_prob < 0.84 or token_unc.max_token_entropy > 0.45
    )

    # 2. INFERRED_FROM_OTHER_FIELDS: value matches an algebraic relation of sibling fields
    #    while exhibiting weak direct visual certainty (and lacking independent words confirmation).
    if derivable and weak_token_visual and not has_independent_words:
        return (
            VisualEvidenceStatus.INFERRED_FROM_OTHER_FIELDS,
            f"Value {deriv_reason}, but direct token certainty is low "
            f"(min_tok_p={token_unc.min_token_prob:.2f}, max_ent={token_unc.max_token_entropy:.2f}).",
        )

    # 3. ARITHMETIC_ONLY_UNVERIFIED: satisfies math equation(s), yet lacks direct visual proof
    #    (local smudge/ink-blot in the field's region, missing token logits, or view disagreement).
    if has_math_pass and not failed_invariants:
        if has_local_occ and (derivable or schema_type == "cord_receipt"):
            return (
                VisualEvidenceStatus.ARITHMETIC_ONLY_UNVERIFIED,
                f"Arithmetic checks pass, but local visual occlusion detected ({occ_note}); "
                f"mathematical consistency cannot verify an occluded value.",
            )
        if (not token_unc.estimated) and (not has_independent_words) and not (
            reread_trace is not None and reread_trace.self_corrected
        ):
            return (
                VisualEvidenceStatus.ARITHMETIC_ONLY_UNVERIFIED,
                "Arithmetic checks pass, but direct token-level visual logprobs are unavailable.",
            )
        if reread_trace is not None and not reread_trace.views_agree:
            return (
                VisualEvidenceStatus.ARITHMETIC_ONLY_UNVERIFIED,
                "Arithmetic checks pass, but multi-view visual crops disagreed.",
            )

    # Even without a passed math invariant, a physically occluded region on a derivable field is unverified
    if has_local_occ and derivable:
        return (
            VisualEvidenceStatus.ARITHMETIC_ONLY_UNVERIFIED,
            f"Field {deriv_reason} while local region shows physical occlusion ({occ_note}).",
        )

    # 4. PARTIAL_VISIBLE: moderate perceptual uncertainty or scan degradation (not purely inferred)
    if moderate_token_visual or is_local_blur or quality_report.quality_score < 0.60:
        parts = []
        if moderate_token_visual:
            parts.append(f"min_tok_p={token_unc.min_token_prob:.2f}, max_ent={token_unc.max_token_entropy:.2f}")
        if is_local_blur:
            parts.append(occ_note)
        if quality_report.quality_score < 0.60:
            parts.append(f"scan_Q={quality_report.quality_score:.2f}")
        return (
            VisualEvidenceStatus.PARTIAL_VISIBLE,
            "Moderate visual degradation/uncertainty (" + "; ".join(parts) + ").",
        )

    # 5. DIRECT_VISIBLE: crisp visual certainty, non-occluded region, no unresolved disagreement
    return (
        VisualEvidenceStatus.DIRECT_VISIBLE,
        f"Direct visual evidence (min_tok_p={token_unc.min_token_prob:.2f}, "
        f"max_ent={token_unc.max_token_entropy:.2f}, clean local region).",
    )
