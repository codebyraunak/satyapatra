"""Phase 2 unit tests: every rereading failure mode discovered across 107 live Patram 1.5 traces."""

from __future__ import annotations

from typing import Any, Dict, Optional

from PIL import Image

from satyapatra.gst_utils import make_valid_gstin
from satyapatra.patram_client import BasePatramBackend, PatramResponse, extract_json_from_response
from satyapatra.selective_verifier import extract_scalar_or_field, selective_reread_field


class _StubBackend(BasePatramBackend):
    name = "stub"

    def __init__(self, raw_text: str, parsed_json: Optional[Dict[str, Any]] = None) -> None:
        self._raw = raw_text
        self._parsed = parsed_json if parsed_json is not None else extract_json_from_response(raw_text)

    def query(self, image, prompt, max_new_tokens=64, tag="", context_meta=None) -> PatramResponse:
        return PatramResponse(
            raw_text=self._raw,
            parsed_json=self._parsed,
            field_uncertainties={},
            latency_ms=10.0,
            backend_name=self.name,
        )


def _blank_img() -> Image.Image:
    return Image.new("RGB", (600, 800), (255, 255, 255))


def test_bare_scalar_parser_handles_all_live_patram_shapes():
    # Live Patram returned bare JSON strings, bare ints, currency strings, IDR amounts, and sentinels
    v1, abs1, ok1 = extract_scalar_or_field('"21ABCFK1290E1ZW"', {}, "buyer_gstin", "gst_invoice")
    assert v1 == "21ABCFK1290E1ZW" and abs1 is False and ok1 is True

    v2, abs2, ok2 = extract_scalar_or_field("0", {}, "discount_amount", "gst_invoice")
    assert v2 == 0.0 and abs2 is False and ok2 is True

    v3, abs3, ok3 = extract_scalar_or_field('"Rs. 64,657.60"', {}, "grand_total", "gst_invoice")
    assert v3 == 64657.6 and abs3 is False and ok3 is True

    v4, abs4, ok4 = extract_scalar_or_field('"8.181"', {}, "subtotal", "cord_receipt")
    assert v4 == 8181.0 and abs4 is False and ok4 is True

    v5, abs5, ok5 = extract_scalar_or_field('"NOT_PRESENT"', {}, "seller_gstin", "gst_invoice")
    assert v5 is None and abs5 is True and ok5 is True

    v6, abs6, ok6 = extract_scalar_or_field("", {}, "grand_total", "gst_invoice")
    assert v6 is None and abs6 is False and ok6 is False


def test_improved_reread_recovers_bare_scalar_gstin_and_preserves_legacy():
    # Mirrors live gst_bilingual_hi_en_06: primary '21ABCFCK1290E1ZW' fails Mod-36; crop returns bare '"21ABCFK1290E1ZW"'
    valid_gstin = make_valid_gstin("21", "ABCFK1290E")
    bad_primary = valid_gstin[:5] + "C" + valid_gstin[5:]  # 16 chars -> fails Mod-36
    extracted = {"buyer_gstin": bad_primary}
    backend = _StubBackend(f'"{valid_gstin}"')

    # Historical M4 (improved_mode=False) drops bare scalar -> 0 recovery
    tr_old, _, _ = selective_reread_field(
        backend, _blank_img(), "buyer_gstin", bad_primary, extracted, ["invariant_fail"],
        schema_type="gst_invoice", use_two_views=False, improved_mode=False,
    )
    assert tr_old.self_corrected is False
    assert tr_old.enhanced_view_value is None

    # Improved mode parses bare scalar & independently verifies Mod-36 pass -> real self-correction!
    tr_new, _, _ = selective_reread_field(
        backend, _blank_img(), "buyer_gstin", bad_primary, extracted, ["invariant_fail"],
        schema_type="gst_invoice", use_two_views=False, improved_mode=True,
    )
    assert tr_new.self_corrected is True
    assert tr_new.resolved_value == valid_gstin
    assert tr_new.views_agree is True


def test_improved_reread_eliminates_false_multiview_disagreement_on_bare_confirmation():
    # Mirrors live gst_degraded_scan_07.invoice_number and gst_source_error_trap_04.discount_amount
    backend = _StubBackend('"SP/26-27/1037"')
    tr, _, _ = selective_reread_field(
        backend, _blank_img(), "invoice_number", "SP/26-27/1037", {"invoice_number": "SP/26-27/1037"},
        ["low_token_prob:0.73"], schema_type="gst_invoice", use_two_views=False, improved_mode=True,
    )
    assert tr.views_agree is True
    assert tr.self_corrected is False
    assert tr.resolved_value == "SP/26-27/1037"


def test_improved_reread_does_not_falsely_correct_printed_source_trap():
    # Mirrors live gst_source_error_trap_05: printed GSTIN has bad Mod-36 checksum -> crop reads same bad checksum
    bad_gstin = "29AAKCK1042M1Z6"
    backend = _StubBackend(f'"{bad_gstin}"')
    tr, _, _ = selective_reread_field(
        backend, _blank_img(), "seller_gstin", "29AAACK1042M1Z6", {"seller_gstin": "29AAACK1042M1Z6"},
        ["invariant_fail"], schema_type="gst_invoice", use_two_views=False, improved_mode=True,
    )
    assert tr.self_corrected is False


def test_improved_reread_recovers_missing_gstin_abstention_on_hallucination():
    # Mirrors live gst_missing_fields_07: primary hallucinated '998719', crop returned '"NOT_PRESENT"'
    backend = _StubBackend('"NOT_PRESENT"')
    tr, _, _ = selective_reread_field(
        backend, _blank_img(), "seller_gstin", "998719", {"seller_gstin": "998719"},
        ["invariant_fail"], schema_type="gst_invoice", use_two_views=False, improved_mode=True,
    )
    assert tr.self_corrected is True
    assert tr.resolved_value is None


def test_improved_reread_never_overrides_clean_primary_abstention():
    # Mirrors live cord_occluded_total_06_idx80.tax_amount: primary=None, crop returned '"0"'
    backend = _StubBackend('"0"')
    tr, _, _ = selective_reread_field(
        backend, _blank_img(), "tax_amount", None, {"tax_amount": None, "grand_total": 25.0},
        ["low_token_prob"], schema_type="cord_receipt", use_two_views=False, improved_mode=True,
    )
    assert tr.self_corrected is False
    assert tr.resolved_value is None


def test_improved_reread_handles_cord_idr_1000x_scale_without_false_disagreement():
    # Mirrors live cord_clean_03_idx91.grand_total: primary=21.0, crop='{"grand_total": "21,000"}'
    backend = _StubBackend('{"grand_total": "21,000"}')
    extracted = {"grand_total": 21.0, "line_items": [{"line_total": 21000.0}]}
    tr, _, _ = selective_reread_field(
        backend, _blank_img(), "grand_total", 21.0, extracted,
        ["invariant_fail:CORD_LINE_SUM_CHECK"], schema_type="cord_receipt",
        use_two_views=False, improved_mode=True,
    )
    assert tr.views_agree is True
    assert tr.self_corrected is True
    assert tr.resolved_value == 21000.0


def test_empty_unparseable_crop_never_causes_false_abstention():
    backend = _StubBackend("")
    tr, _, _ = selective_reread_field(
        backend, _blank_img(), "grand_total", 14850.0, {"grand_total": 14850.0},
        ["low_token_prob"], schema_type="gst_invoice", use_two_views=True, improved_mode=True,
    )
    assert tr.resolved_value == 14850.0
    assert tr.self_corrected is False
    assert tr.views_agree is False
