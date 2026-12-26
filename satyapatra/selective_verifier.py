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

from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from satyapatra.invariants import verify_invariants
from satyapatra.patram_client import (
    BasePatramBackend,
    is_abstention_value,
    normalize_field_value,
)
from satyapatra.prompts import build_targeted_reread_prompt
from satyapatra.quality_gate import make_enhanced_field_view
from satyapatra.schemas import InvariantCheckResult, ReReadTrace, TokenUncertainty


def _values_match(a: Any, b: Any) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= 1.0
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
) -> Tuple[ReReadTrace, int, float]:
    """Perform targeted OCR 3.0 re-read on a flagged field and attempt invariant-verified self-healing."""
    prompt = build_targeted_reread_prompt(field_name, schema_type=schema_type)
    calls = 0
    total_ms = 0.0

    meta_a = {**(context_meta or {}), "target_field": field_name}
    resp_a = backend.query(
        remediated_image,
        prompt,
        max_new_tokens=96,
        tag=f"reread_prompt_{field_name}",
        context_meta=meta_a,
    )
    calls += 1
    total_ms += resp_a.latency_ms
    raw_a = resp_a.parsed_json.get(field_name)
    val_a = normalize_field_value(field_name, raw_a)
    unc_a: TokenUncertainty = resp_a.field_uncertainties.get(field_name, TokenUncertainty())

    val_b = val_a
    unc_b = unc_a
    if use_two_views:
        crop_img = make_enhanced_field_view(remediated_image, field_name, schema_type=schema_type)
        resp_b = backend.query(
            crop_img,
            prompt,
            max_new_tokens=96,
            tag=f"reread_enhanced_crop_{field_name}",
            context_meta=meta_a,
        )
        calls += 1
        total_ms += resp_b.latency_ms
        raw_b = resp_b.parsed_json.get(field_name)
        val_b = normalize_field_value(field_name, raw_b)
        unc_b = resp_b.field_uncertainties.get(field_name, TokenUncertainty())

    # Evaluate agreement & invariant-guided self-correction
    primary_norm = normalize_field_value(field_name, primary_value)
    reread_views_agree = _values_match(val_a, val_b)
    all_three_agree = reread_views_agree and _values_match(primary_norm, val_b)
    reread_conf = round(min(unc_a.min_token_prob, unc_b.min_token_prob), 4)

    base_fail_count = _count_failed_high_invariants(current_extracted, schema_type, field_name)
    self_corrected = False
    resolved_value = primary_norm
    note = ""

    # Case 1: Both re-reads abstain -> verified abstention (beats primary hallucination!)
    if val_a is None and val_b is None:
        resolved_value = None
        self_corrected = primary_norm is not None
        note = "Verified abstention: both OCR 3.0 targeted views confirmed missing/unreadable"
    # Case 2: Enhanced cropped view fixes a violated mathematical/checksum invariant!
    elif val_b is not None and not _values_match(val_b, primary_norm):
        candidate_dict = dict(current_extracted)
        candidate_dict[field_name] = val_b
        new_fail_count = _count_failed_high_invariants(candidate_dict, schema_type, field_name)
        if base_fail_count > 0 and new_fail_count < base_fail_count:
            resolved_value = val_b
            self_corrected = True
            reread_views_agree = True  # Invariant-proven resolution
            note = (
                f"Invariant-verified self-correction: '{primary_norm}' -> '{val_b}' "
                f"(reduced failed invariants from {base_fail_count} to {new_fail_count})"
            )
        elif reread_views_agree and unc_b.min_token_prob >= 0.85:
            # Both independent OCR 3.0 views agree on a sharper reading (e.g. deskewed crop beats noisy pass)
            resolved_value = val_b
            self_corrected = True
            note = f"Dual-view OCR 3.0 consensus recovery: '{primary_norm}' -> '{val_b}'"
        else:
            resolved_value = primary_norm
            note = f"Views disagreed: primary={primary_norm}, prompt_reread={val_a}, crop_reread={val_b}"
    elif all_three_agree:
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
