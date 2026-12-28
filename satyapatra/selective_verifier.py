"""Layer 3: Selective Multi-View OCR 3.0 Self-Correction & Disagreement Verification.

Only invokes targeted Patram 1.5 re-reads when Layer 0/1/2 flags risk on a specific field:
  - Low field token log-probability or high Shannon entropy
  - Failed deterministic mathematical, GSTIN, date, or prompt-injection invariant
  - Severe scan degradation on a critical financial field

Uses two complementary views:
  1. Prompt-reformulated OCR 3.0 single-field query on the remediated full page
  2. Zoomed, contrast-enhanced semantic field crop (physically excludes footer prompt injections!)

Self-heals if a re-read repairs a violated invariant; escalates if views disagree.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from satyapatra.data.cord_loader import parse_cord_idr_amount
from satyapatra.invariants import verify_invariants
from satyapatra.patram_client import (
    BasePatramBackend,
    is_abstention_value,
    normalize_field_value,
)
from satyapatra.prompts import build_targeted_reread_prompt
from satyapatra.quality_gate import make_enhanced_field_view
from satyapatra.schemas import InvariantCheckResult, ReReadTrace, TokenUncertainty

_NUMERIC_FIELDS = {
    "subtotal",
    "discount_amount",
    "cgst_amount",
    "sgst_amount",
    "igst_amount",
    "grand_total",
    "tax_amount",
    "service_charge",
}


def _values_match(a: Any, b: Any, schema_type: str = "gst_invoice", scale_aware: bool = False) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        fa, fb = float(a), float(b)
        if abs(fa - fb) <= max(1.0, 0.005 * max(abs(fa), abs(fb))):
            return True
        if scale_aware and schema_type == "cord_receipt" and fa > 0 and fb > 0:
            if abs(fa * 1000.0 - fb) <= max(2.0, 0.005 * abs(fb)):
                return True
            if abs(fa - fb * 1000.0) <= max(2.0, 0.005 * abs(fa)):
                return True
        return False
    return str(a).strip().upper() == str(b).strip().upper()


def _count_failed_high_invariants(
    extracted: Dict[str, Any],
    schema_type: str,
    target_field: str,
    raw_response: str = "",
) -> int:
    invs = verify_invariants(extracted, schema_type=schema_type, raw_response=raw_response)
    return sum(
        1
        for r in invs
        if (r.passed is False)
        and (r.check_id != "INV_PROMPT_INJECTION_GUARD")
        and (target_field in r.involved_fields)
    )


def _extract_single_field(parsed: Dict[str, Any], field_name: str) -> Any:
    """Extract target field from single-field OCR 3.0 JSON, tolerating minor key casing shifts."""
    if field_name in parsed:
        return parsed[field_name]
    lower_map = {str(k).strip().lower(): v for k, v in parsed.items()}
    if field_name.lower() in lower_map:
        return lower_map[field_name.lower()]
    if len(parsed) == 1:
        return next(iter(parsed.values()))
    return None


def extract_scalar_or_field(
    raw_text: str,
    parsed: Dict[str, Any],
    field_name: str,
    schema_type: str = "gst_invoice",
) -> Tuple[Any, bool, bool]:
    """Parse single-field reread responses handling dict JSON AND bare JSON scalars.

    Live Patram 1.5 single-field crops return bare JSON scalars (e.g., `"21ABCFK1290E1ZW"`,
    `0`, `"Rs. 64,657.60"`, `"NOT_PRESENT"`) on ~83% of calls.

    Returns:
      (normalized_value, is_explicit_abstention, parsed_ok)
    """
    raw_val: Any = None
    found = False

    if isinstance(parsed, dict) and parsed:
        raw_val = _extract_single_field(parsed, field_name)
        found = (field_name in parsed) or (field_name.lower() in {str(k).strip().lower() for k in parsed}) or (len(parsed) == 1)

    if not found and raw_text:
        text = raw_text.strip()
        fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
        if fence:
            text = fence.group(1).strip()
        if text:
            try:
                obj = json.loads(text)
                if isinstance(obj, dict):
                    raw_val = _extract_single_field(obj, field_name)
                    found = len(obj) > 0
                elif isinstance(obj, (str, int, float)) or obj is None:
                    raw_val = obj
                    found = True
            except json.JSONDecodeError:
                # Single-line bare scalar fallback (e.g. unquoted GSTIN/number/sentinel)
                if "\n" not in text and len(text) <= 64 and not text.startswith("{") and not text.startswith("["):
                    raw_val = text.strip().strip('"').strip("'")
                    found = True

    if not found:
        return None, False, False

    if is_abstention_value(raw_val):
        # Distinguish explicit abstention sentinels ("NOT_PRESENT", "UNREADABLE") from empty/null parse drops
        explicit = isinstance(raw_val, str) and bool(raw_val.strip())
        return None, explicit, True

    if schema_type == "cord_receipt" and field_name in _NUMERIC_FIELDS:
        norm = parse_cord_idr_amount(raw_val)
    else:
        norm = normalize_field_value(field_name, raw_val)
    return norm, False, (norm is not None)


def selective_reread_field(
    backend: BasePatramBackend,
    remediated_image: Image.Image,
    field_name: str,
    primary_value: Any,
    current_extracted: Dict[str, Any],
    trigger_reasons: List[str],
    schema_type: str = "gst_invoice",
    use_two_views: bool = True,
    context_meta: Optional[Dict[str, Any]] = None,
    improved_mode: bool = False,
) -> Tuple[ReReadTrace, int, float]:
    """Perform crop-first targeted OCR 3.0 re-read on a flagged field with invariant-verified self-healing.

    When `improved_mode=False`, preserves historical M4 behavior verbatim for ablation parity.
    When `improved_mode=True`, parses bare JSON scalars (fixing the 83% live Patram response drop),
    applies CORD IDR scale-aware matching, prevents false abstention/disagreement, and requires
    independent invariant verification before claiming self-correction.
    """
    prompt = build_targeted_reread_prompt(field_name, schema_type=schema_type)
    calls = 0
    total_ms = 0.0
    meta_a = {**(context_meta or {}), "target_field": field_name}
    if improved_mode and schema_type == "cord_receipt" and field_name in _NUMERIC_FIELDS:
        primary_norm = parse_cord_idr_amount(primary_value)
    else:
        primary_norm = normalize_field_value(field_name, primary_value)
    base_fail_count = _count_failed_high_invariants(current_extracted, schema_type, field_name)

    # View B first: zoomed, contrast-enhanced semantic field crop (physically excludes footer injections)
    crop_img = make_enhanced_field_view(remediated_image, field_name, schema_type=schema_type)
    resp_b = backend.query(
        crop_img,
        prompt,
        max_new_tokens=64,
        tag=f"reread_enhanced_crop_{field_name}",
        context_meta=meta_a,
    )
    calls += 1
    total_ms += resp_b.latency_ms
    if improved_mode:
        val_b, explicit_abs_b, parsed_ok_b = extract_scalar_or_field(
            resp_b.raw_text, resp_b.parsed_json, field_name, schema_type=schema_type
        )
    else:
        val_b = normalize_field_value(field_name, _extract_single_field(resp_b.parsed_json, field_name))
        explicit_abs_b = False
        parsed_ok_b = bool(resp_b.parsed_json)
    unc_b: TokenUncertainty = resp_b.field_uncertainties.get(field_name, TokenUncertainty())

    # Early exit: if the zoomed crop repairs a failed mathematical/checksum invariant, stop immediately!
    if val_b is not None and base_fail_count > 0 and not _values_match(
        val_b, primary_norm, schema_type=schema_type, scale_aware=improved_mode
    ):
        candidate_dict = dict(current_extracted)
        candidate_dict[field_name] = val_b
        new_fail_count = _count_failed_high_invariants(candidate_dict, schema_type, field_name)
        if new_fail_count < base_fail_count:
            # When bare scalar lacks token span alignment, assign conservative invariant-verified confidence (0.88)
            conf_b = round(unc_b.min_token_prob, 4) if (unc_b.estimated or not improved_mode) else 0.88
            trace = ReReadTrace(
                field_name=field_name,
                trigger_reasons=trigger_reasons,
                primary_value=primary_norm,
                prompt_reread_value=val_b,
                enhanced_view_value=val_b,
                reread_confidence=conf_b,
                views_agree=True,
                self_corrected=True,
                resolved_value=val_b,
                resolution_note=(
                    f"Invariant-verified self-correction (1 crop call): '{primary_norm}' -> '{val_b}' "
                    f"(failed invariants {base_fail_count} -> {new_fail_count})"
                ),
            )
            return trace, calls, total_ms

    # Improved mode early exit for explicit abstention on format/checksum-invalid hallucinations
    # (e.g., primary hallucinated '998719' for a missing GSTIN, crop explicitly returned "NOT_PRESENT")
    if (
        improved_mode
        and (not use_two_views)
        and primary_norm is not None
        and base_fail_count > 0
        and val_b is None
        and explicit_abs_b
        and field_name in {"seller_gstin", "buyer_gstin"}
    ):
        trace = ReReadTrace(
            field_name=field_name,
            trigger_reasons=trigger_reasons,
            primary_value=primary_norm,
            prompt_reread_value=None,
            enhanced_view_value=None,
            reread_confidence=0.88,
            views_agree=True,
            self_corrected=True,
            resolved_value=None,
            resolution_note=(
                f"Invariant-backed abstention recovery: invalid primary '{primary_norm}' "
                f"explicitly reported missing/unreadable by crop"
            ),
        )
        return trace, calls, total_ms

    # View A: targeted single-field OCR 3.0 prompt on full remediated page (only when needed)
    val_a = val_b
    explicit_abs_a = explicit_abs_b
    parsed_ok_a = parsed_ok_b
    unc_a = unc_b
    if use_two_views:
        resp_a = backend.query(
            remediated_image,
            prompt,
            max_new_tokens=64,
            tag=f"reread_prompt_{field_name}",
            context_meta=meta_a,
        )
        calls += 1
        total_ms += resp_a.latency_ms
        if improved_mode:
            val_a, explicit_abs_a, parsed_ok_a = extract_scalar_or_field(
                resp_a.raw_text, resp_a.parsed_json, field_name, schema_type=schema_type
            )
        else:
            val_a = normalize_field_value(field_name, _extract_single_field(resp_a.parsed_json, field_name))
            explicit_abs_a = False
            parsed_ok_a = bool(resp_a.parsed_json)
        unc_a = resp_a.field_uncertainties.get(field_name, TokenUncertainty())

    reread_views_agree = _values_match(val_a, val_b, schema_type=schema_type, scale_aware=improved_mode)
    all_three_agree = reread_views_agree and _values_match(
        primary_norm, val_b, schema_type=schema_type, scale_aware=improved_mode
    )
    if improved_mode and not (unc_a.estimated or unc_b.estimated):
        reread_conf = 0.85 if all_three_agree else 0.50
    else:
        reread_conf = round(min(unc_a.min_token_prob, unc_b.min_token_prob), 4)

    self_corrected = False
    resolved_value = primary_norm
    note = ""

    # Case 0 (improved_mode): Never override a clean primary abstention unless an invariant strictly improves
    if improved_mode and primary_norm is None and (val_a is not None or val_b is not None):
        resolved_value = None
        self_corrected = False
        reread_views_agree = False
        note = (
            f"Preserved primary abstention (crop returned {val_b!r} without invariant proof); "
            f"avoiding false non-abstention"
        )
    # Case 1: Only convert a non-null primary reading into ABSTAIN when BOTH independent views
    # explicitly abstained (or parsed cleanly as abstention) AND no invariant violation needs review.
    elif val_a is None and val_b is None:
        if use_two_views and base_fail_count == 0 and (not improved_mode or (explicit_abs_a and explicit_abs_b)):
            resolved_value = None
            self_corrected = primary_norm is not None
            note = "Verified abstention: both OCR 3.0 targeted views confirmed missing/unreadable"
        elif primary_norm is None:
            resolved_value = None
            self_corrected = False
            note = "Confirmed abstention on unreadable/missing field"
        else:
            resolved_value = primary_norm
            reread_views_agree = False
            self_corrected = False
            note = (
                "Crop re-read unparseable/unreadable while primary had a reading -> keep for ESCALATE_REVIEW"
                if (not parsed_ok_b)
                else "Crop re-read unreadable while primary had a reading -> keep for ESCALATE_REVIEW"
            )
    # Case 2: View A repairs a failed invariant
    elif val_a is not None and base_fail_count > 0 and not _values_match(
        val_a, primary_norm, schema_type=schema_type, scale_aware=improved_mode
    ):
        candidate_dict = dict(current_extracted)
        candidate_dict[field_name] = val_a
        new_fail_count = _count_failed_high_invariants(candidate_dict, schema_type, field_name)
        if new_fail_count < base_fail_count:
            resolved_value = val_a
            self_corrected = True
            reread_views_agree = True
            note = (
                f"Invariant-verified self-correction (prompt re-read): '{primary_norm}' -> '{val_a}' "
                f"(failed invariants {base_fail_count} -> {new_fail_count})"
            )
        else:
            resolved_value = primary_norm
            note = f"Views disagreed: primary={primary_norm}, prompt_reread={val_a}, crop_reread={val_b}"
    elif (
        val_b is not None
        and not _values_match(val_b, primary_norm, schema_type=schema_type, scale_aware=improved_mode)
        and reread_views_agree
        and (unc_b.estimated if improved_mode else True)
        and unc_b.min_token_prob >= 0.85
        and (use_two_views if improved_mode else True)
    ):
        resolved_value = val_b
        self_corrected = True
        note = f"Dual-view OCR 3.0 consensus recovery: '{primary_norm}' -> '{val_b}'"
    elif all_three_agree:
        # On CORD IDR scale recovery (e.g., primary=21.0, crop=21000.0), adopt properly scaled value if it repairs invariants
        if improved_mode and val_b is not None and base_fail_count > 0 and val_b != primary_norm:
            cand = dict(current_extracted)
            cand[field_name] = val_b
            if _count_failed_high_invariants(cand, schema_type, field_name) < base_fail_count:
                resolved_value = val_b
                self_corrected = True
                note = f"Scale-normalized invariant repair: '{primary_norm}' -> '{val_b}'"
            else:
                resolved_value = primary_norm
                note = "All views confirmed primary reading"
        else:
            resolved_value = primary_norm
            note = "All views confirmed primary reading"
    else:
        resolved_value = primary_norm
        note = f"Partial disagreement: primary={primary_norm}, prompt_reread={val_a}, crop_reread={val_b}"

    trace = ReReadTrace(
        field_name=field_name,
        trigger_reasons=trigger_reasons,
        primary_value=primary_norm,
        prompt_reread_value=val_a,
        enhanced_view_value=val_b,
        reread_confidence=reread_conf,
        views_agree=all_three_agree or (self_corrected and reread_views_agree),
        self_corrected=self_corrected,
        resolved_value=resolved_value,
        resolution_note=note,
    )
    return trace, calls, total_ms
