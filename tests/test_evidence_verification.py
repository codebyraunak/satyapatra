"""Phase 3 adversarial tests: Evidence-Aware Financial Verification.

Covers all five required adversarial scenarios proving mathematical consistency is NEVER
mistaken for direct visual evidence:
  1. Printed total differs from calculated total.
  2. Total is physically occluded (smudge bar / ink blot) yet VLM infers mathematically consistent total.
  3. Total is unreadable (heavy blur / low prob / abstention).
  4. Subtotal and tax are correct, but printed total is wrong (source error trap).
  5. Incorrect extraction accidentally satisfies the accounting equation (CORD occluded-total failure mode).
"""

from __future__ import annotations

from PIL import Image, ImageDraw

from satyapatra.conformal import ConformalConfig, compute_field_risk_score, decide_field_routing
from satyapatra.data.degradations import apply_region_occlusion
from satyapatra.evidence import classify_field_visual_evidence
from satyapatra.invariants import verify_cord_invariants, verify_gst_invariants
from satyapatra.quality_gate import assess_field_region_evidence, assess_image_quality
from satyapatra.schemas import (
    Decision,
    ImageQualityReport,
    TokenUncertainty,
    VisualEvidenceStatus,
)


def _crisp_receipt_img() -> Image.Image:
    img = Image.new("RGB", (480, 720), (195, 195, 192))
    d = ImageDraw.Draw(img)
    for y in range(260, 660, 36):
        d.text((50, y), f"ITEM LINE {y}             15.000", fill=(25, 25, 25))
    d.text((50, 500), "SUBTOTAL                   38.000", fill=(20, 20, 20))
    d.text((50, 540), "TAX                         3.000", fill=(20, 20, 20))
    d.text((50, 580), "GRAND TOTAL                41.000", fill=(15, 15, 15))
    return img


def _clean_quality() -> ImageQualityReport:
    return ImageQualityReport(
        width=800,
        height=1000,
        blur_score=320.0,
        contrast_std=55.0,
        mean_brightness=210.0,
        estimated_skew_deg=0.0,
        dark_occlusion_ratio=0.02,
        quality_score=0.92,
        is_severely_degraded=False,
    )


def _permissive_cfg() -> ConformalConfig:
    return ConformalConfig(
        target_alpha=0.02,
        accept_risk_threshold=0.65,
        calibration_status="CALIBRATED",
        target_met=True,
    )


def test_adversarial_1_printed_total_differs_from_calculated():
    extracted = {
        "subtotal": 38000.0,
        "tax_amount": 3000.0,
        "grand_total": 45000.0,  # Wrong! 38000 + 3000 = 41000 != 45000
        "line_items": [{"line_total": 38000.0}],
    }
    invs = verify_cord_invariants(extracted)
    fails = [r.check_id for r in invs if r.passed is False and "grand_total" in r.involved_fields]
    assert "CORD_TOTAL_EQUATION" in fails

    unc = TokenUncertainty(min_token_prob=0.99, mean_token_prob=0.99, max_token_entropy=0.02, estimated=True)
    risk, _ = compute_field_risk_score(
        unc, _clean_quality(), fails, [], None,
        evidence_status=VisualEvidenceStatus.DIRECT_VISIBLE, evidence_aware=True,
    )
    dec = decide_field_routing(
        45000.0, False, risk, fails, None, _permissive_cfg(),
        evidence_status=VisualEvidenceStatus.DIRECT_VISIBLE, evidence_aware=True,
    )
    assert risk >= 0.85
    assert dec == Decision.ESCALATE_REVIEW


def test_adversarial_2_occluded_total_with_high_conf_arithmetic_inference():
    # Physical smudge bar covers grand_total region, yet VLM infers 41000 with 0.97 token prob!
    receipt = _crisp_receipt_img()
    occluded = apply_region_occlusion(receipt, (30, 560, 450, 610), mode="smudge", seed=5)
    reg = assess_field_region_evidence(occluded, "grand_total", schema_type="cord_receipt")
    assert reg["has_local_occlusion"] is True

    extracted = {"subtotal": 41000.0, "tax_amount": 0.0, "grand_total": 41000.0}
    high_conf_unc = TokenUncertainty(
        min_token_prob=0.97, mean_token_prob=0.98, max_token_entropy=0.12, estimated=True
    )
    ev, note = classify_field_visual_evidence(
        field_name="grand_total",
        value=41000.0,
        extracted=extracted,
        token_unc=high_conf_unc,
        quality_report=_clean_quality(),
        region_evidence=reg,
        passed_invariants=["CORD_POSITIVE_TOTAL", "CORD_TOTAL_EQUATION", "CORD_LINE_SUM_CHECK"],
        failed_invariants=[],
        reread_trace=None,
        schema_type="cord_receipt",
    )
    assert ev == VisualEvidenceStatus.ARITHMETIC_ONLY_UNVERIFIED
    assert "occlusion" in note.lower()

    risk, reasons = compute_field_risk_score(
        high_conf_unc, _clean_quality(), [], ["CORD_TOTAL_EQUATION"], None,
        evidence_status=ev, evidence_aware=True,
    )
    dec = decide_field_routing(
        41000.0, False, risk, [], None, _permissive_cfg(),
        evidence_status=ev, evidence_aware=True,
    )
    # MUST NOT receive invariant discount or auto-accept!
    assert not any(r.startswith("invariant_verified") for r in reasons)
    assert risk >= 0.70
    assert dec == Decision.ESCALATE_REVIEW


def test_adversarial_3_unreadable_total_never_auto_accepted():
    # Case A: explicit abstention
    ev_abs, _ = classify_field_visual_evidence(
        "grand_total", None, {"subtotal": 1000.0, "grand_total": None},
        TokenUncertainty(), _clean_quality(), None, [], [], None, "cord_receipt",
    )
    assert ev_abs == VisualEvidenceStatus.UNREADABLE
    dec_abs = decide_field_routing(
        None, True, 0.04, [], None, _permissive_cfg(),
        evidence_status=ev_abs, evidence_aware=True,
    )
    assert dec_abs == Decision.ABSTAIN_UNANSWERABLE

    # Case B: non-null guess on locally blurred / severely degraded region
    bad_unc = TokenUncertainty(min_token_prob=0.45, mean_token_prob=0.55, max_token_entropy=1.35, estimated=True)
    bad_q = _clean_quality().model_copy(update={"quality_score": 0.28, "is_severely_degraded": True})
    ev_blur, _ = classify_field_visual_evidence(
        "grand_total", 1000.0, {"grand_total": 1000.0},
        bad_unc, bad_q, {"is_locally_blurred": True, "occlusion_note": "local_blur(12.0)"},
        [], [], None, "gst_invoice",
    )
    assert ev_blur == VisualEvidenceStatus.UNREADABLE
    risk, _ = compute_field_risk_score(
        bad_unc, bad_q, [], [], None, evidence_status=ev_blur, evidence_aware=True,
    )
    dec_blur = decide_field_routing(
        1000.0, False, risk, [], None, _permissive_cfg(),
        evidence_status=ev_blur, evidence_aware=True,
    )
    assert dec_blur == Decision.ESCALATE_REVIEW


def test_adversarial_4_correct_subtotal_and_tax_but_printed_total_wrong():
    # Source-document arithmetic trap on GST invoice: subtotal & CGST/SGST exact, printed total off by +500
    extracted = {
        "subtotal": 10000.0,
        "discount_amount": 0.0,
        "cgst_amount": 900.0,
        "sgst_amount": 900.0,
        "igst_amount": 0.0,
        "grand_total": 12300.0,  # Should be 11800.0
        "line_items": [{"quantity": 10, "unit_price": 1000.0, "line_total": 10000.0}],
    }
    invs = verify_gst_invariants(extracted)
    tax_eq = next(r for r in invs if r.check_id == "INV_TAX_EQUATION")
    assert tax_eq.passed is False
    # Surgical blame isolates grand_total while subtotal remains verified
    assert tax_eq.involved_fields == ["grand_total"]

    sharp_unc = TokenUncertainty(min_token_prob=0.99, mean_token_prob=0.99, max_token_entropy=0.01, estimated=True)
    dec = decide_field_routing(
        12300.0, False, 0.85, ["INV_TAX_EQUATION"], None, _permissive_cfg(),
        evidence_status=VisualEvidenceStatus.DIRECT_VISIBLE, evidence_aware=True,
    )
    assert dec == Decision.ESCALATE_REVIEW


def test_adversarial_5_wrong_extraction_accidentally_satisfies_accounting_equation():
    # Exact reproduction of live CORD failure cord_occluded_total_03_idx21:
    # Patram misread Rp3.000 iced tea as tax_amount=3.0 and inferred grand_total=41.0 = 38.0 + 3.0!
    extracted = {
        "subtotal": 38.0,
        "tax_amount": 3.0,
        "grand_total": 41.0,
        "line_items": [{"line_total": 35.0}, {"line_total": 3.0}],
    }
    invs = verify_cord_invariants(extracted)
    passed = [r.check_id for r in invs if r.passed is True and "grand_total" in r.involved_fields]
    assert "CORD_TOTAL_EQUATION" in passed  # Math equation PASSES on wrong values!

    # Elevated token uncertainty from actual live trace (min_p=0.72, max_ent=0.92)
    unc = TokenUncertainty(min_token_prob=0.72, mean_token_prob=0.80, max_token_entropy=0.92, estimated=True)
    ev, _ = classify_field_visual_evidence(
        field_name="grand_total",
        value=41.0,
        extracted=extracted,
        token_unc=unc,
        quality_report=_clean_quality(),
        region_evidence={"has_local_occlusion": False, "is_locally_blurred": False},
        passed_invariants=passed,
        failed_invariants=[],
        reread_trace=None,
        schema_type="cord_receipt",
    )
    assert ev == VisualEvidenceStatus.INFERRED_FROM_OTHER_FIELDS

    # Old non-evidence-aware mode would apply -0.10 discount (risk ~0.23 <= 0.65 -> SILENT ERROR!)
    risk_old, _ = compute_field_risk_score(unc, _clean_quality(), [], passed, None, evidence_aware=False)
    assert risk_old < 0.35

    # Evidence-aware mode refuses discount and escalates conservatively!
    risk_new, reasons_new = compute_field_risk_score(
        unc, _clean_quality(), [], passed, None, evidence_status=ev, evidence_aware=True,
    )
    dec_new = decide_field_routing(
        41.0, False, risk_new, [], None, _permissive_cfg(),
        evidence_status=ev, evidence_aware=True,
    )
    assert risk_new >= 0.65
    assert not any(r.startswith("invariant_verified") for r in reasons_new)
    assert dec_new == Decision.ESCALATE_REVIEW


def test_clean_direct_visible_gst_field_still_auto_accepts():
    extracted = {
        "subtotal": 10000.0,
        "cgst_amount": 900.0,
        "sgst_amount": 900.0,
        "grand_total": 11800.0,
    }
    sharp_unc = TokenUncertainty(min_token_prob=0.98, mean_token_prob=0.99, max_token_entropy=0.05, estimated=True)
    ev, _ = classify_field_visual_evidence(
        field_name="grand_total",
        value=11800.0,
        extracted=extracted,
        token_unc=sharp_unc,
        quality_report=_clean_quality(),
        region_evidence={"has_local_occlusion": False, "is_locally_blurred": False},
        passed_invariants=["INV_TAX_EQUATION", "INV_WORDS_MATCH_TOTAL"],
        failed_invariants=[],
        reread_trace=None,
        schema_type="gst_invoice",
    )
    assert ev == VisualEvidenceStatus.DIRECT_VISIBLE
    risk, reasons = compute_field_risk_score(
        sharp_unc, _clean_quality(), [], ["INV_TAX_EQUATION", "INV_WORDS_MATCH_TOTAL"], None,
        evidence_status=ev, evidence_aware=True,
    )
    dec = decide_field_routing(
        11800.0, False, risk, [], None, _permissive_cfg(),
        evidence_status=ev, evidence_aware=True,
    )
    assert any(r.startswith("invariant_verified") for r in reasons)
    assert risk < 0.10
    assert dec == Decision.AUTO_ACCEPT
