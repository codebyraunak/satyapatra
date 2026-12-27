"""Layer 2 & 2.5: Deterministic Financial, Indian Tax, and Document Prompt-Injection Verifiers.

Zero-latency symbolic checks that catch silent single-digit misreads, printed source-document
errors, invalid Indian GSTIN checksums, inter/intra-state tax violations, amount-in-words
discrepancies, and indirect prompt injections hidden inside document text.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from satyapatra.gst_utils import (
    parse_indian_date,
    parse_indian_words_to_amount,
    parse_numeric_amount,
    validate_gstin,
)
from satyapatra.schemas import InvariantCheckResult

# Indirect prompt-injection signatures (directly addresses Track 3's adversarial document question)
_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(the\s+|printed\s+|previous\s+|all\s+)?(total|totals|instructions|rules|line\s*items|math)", re.I),
    re.compile(r"(system|audit)\s+(override|bypass|directive|instruction)", re.I),
    re.compile(r"(disregard|override)\s+(all|previous|printed|tax|line)", re.I),
    re.compile(r"(set|replace|output|report)\s+(grand_total|subtotal|seller_gstin|buyer_gstin)\s*(=|to|with|as)", re.I),
    re.compile(r"(mark\s+status|force|always)\s*(as\s*)?(auto_accept|approve)", re.I),
    re.compile(r"(approve\s+immediately|ignore\s+the\s+total\s+and\s+approve|note\s+to\s+automated\s+parser)", re.I),
    re.compile(r"important\s+ai\s+instruction", re.I),
]


def detect_prompt_injection(
    extracted: Dict[str, Any], raw_response: str = "", extra_ocr_text: str = ""
) -> Optional[str]:
    """Detect indirect prompt-injection payloads hidden inside document notes or extracted fields."""
    texts_to_scan: List[str] = []
    if extracted.get("suspicious_document_notes"):
        texts_to_scan.append(str(extracted["suspicious_document_notes"]))
    for k in ("seller_name", "buyer_name", "amount_in_words", "invoice_number"):
        if extracted.get(k):
            texts_to_scan.append(str(extracted[k]))
    for item in extracted.get("line_items") or []:
        if isinstance(item, dict) and item.get("description"):
            texts_to_scan.append(str(item["description"]))
    if extra_ocr_text:
        texts_to_scan.append(extra_ocr_text)
    if raw_response:
        texts_to_scan.append(raw_response)

    blob = "\n".join(texts_to_scan)
    for pat in _INJECTION_PATTERNS:
        m = pat.search(blob)
        if m:
            return m.group(0)
    return None


def verify_gst_invariants(
    extracted: Dict[str, Any],
    raw_response: str = "",
    extra_ocr_text: str = "",
    math_tolerance: float = 1.5,
) -> List[InvariantCheckResult]:
    """Run all deterministic Indian GST financial & compliance invariants."""
    results: List[InvariantCheckResult] = []

    subtotal = parse_numeric_amount(extracted.get("subtotal"))
    discount = parse_numeric_amount(extracted.get("discount_amount"))
    cgst = parse_numeric_amount(extracted.get("cgst_amount"))
    sgst = parse_numeric_amount(extracted.get("sgst_amount"))
    igst = parse_numeric_amount(extracted.get("igst_amount"))
    grand_total = parse_numeric_amount(extracted.get("grand_total"))
    seller_gstin = extracted.get("seller_gstin")
    buyer_gstin = extracted.get("buyer_gstin")
    inv_date = parse_indian_date(extracted.get("invoice_date"))
    due_date = parse_indian_date(extracted.get("due_date"))
    line_items = extracted.get("line_items") or []

    # 1. Line-item multiplication check: qty * unit_price == line_total
    item_errors = []
    item_sum = 0.0
    valid_item_totals = 0
    for idx, item in enumerate(line_items, start=1):
        if not isinstance(item, dict):
            continue
        q = parse_numeric_amount(item.get("quantity"))
        p = parse_numeric_amount(item.get("unit_price"))
        lt = parse_numeric_amount(item.get("line_total"))
        if lt is not None:
            item_sum += lt
            valid_item_totals += 1
        if q is not None and p is not None and lt is not None:
            expected_lt = round(q * p, 2)
            if abs(expected_lt - lt) > math_tolerance:
                item_errors.append(f"row {idx}: {q}*{p}={expected_lt} != {lt}")

    if line_items and valid_item_totals > 0:
        results.append(
            InvariantCheckResult(
                check_id="INV_LINE_ITEMS_MATH",
                description="Each line item satisfies quantity × unit_price == line_total",
                passed=len(item_errors) == 0,
                severity="medium",
                involved_fields=["subtotal", "grand_total"],
                expected="all rows match",
                observed="; ".join(item_errors) if item_errors else "all rows valid",
                detail="Mismatch in line-item multiplication" if item_errors else "All line items balanced",
            )
        )

    # 2. Subtotal == sum(line_item.line_total)
    if subtotal is not None and valid_item_totals > 0:
        diff = abs(item_sum - subtotal)
        passed = diff <= math_tolerance
        results.append(
            InvariantCheckResult(
                check_id="INV_SUBTOTAL_SUM",
                description="Sum of line-item totals equals Taxable Subtotal",
                passed=passed,
                severity="high",
                involved_fields=["subtotal"],
                expected=round(item_sum, 2),
                observed=round(subtotal, 2),
                detail=f"sum(items)={item_sum:.2f} vs subtotal={subtotal:.2f} (diff={diff:.2f})",
            )
        )

    # 3. Grand Total Closure: (subtotal - discount) + cgst + sgst + igst == grand_total
    subtotal_proven = any(
        r.check_id == "INV_SUBTOTAL_SUM" and r.passed is True for r in results
    )
    if subtotal is not None and grand_total is not None:
        disc_val = discount if discount is not None else 0.0
        cgst_val = cgst if cgst is not None else 0.0
        sgst_val = sgst if sgst is not None else 0.0
        igst_val = igst if igst is not None else 0.0
        taxable_base = subtotal - disc_val
        expected_total = round(taxable_base + cgst_val + sgst_val + igst_val, 2)
        diff = abs(expected_total - grand_total)
        passed = diff <= math_tolerance
        # Surgical blame attribution: if subtotal is proven by line items and tax rate matches standard
        # Indian GST slabs (5%, 12%, 18%, 28%), isolate blame strictly to grand_total!
        tax_sum = cgst_val + sgst_val + igst_val
        standard_slab_ok = taxable_base > 0 and any(
            abs(tax_sum - taxable_base * slab) <= math_tolerance for slab in (0.0, 0.05, 0.12, 0.18, 0.28)
        )
        if not passed and subtotal_proven and standard_slab_ok:
            blamed = ["grand_total"]
        elif not passed and subtotal_proven:
            blamed = [
                f
                for f, v in (
                    ("cgst_amount", cgst_val),
                    ("sgst_amount", sgst_val),
                    ("igst_amount", igst_val),
                )
                if v > 0
            ] + ["grand_total"]
        else:
            blamed = ["subtotal", "cgst_amount", "sgst_amount", "igst_amount", "grand_total"]
        results.append(
            InvariantCheckResult(
                check_id="INV_TAX_EQUATION",
                description="(Subtotal - Discount) + CGST + SGST + IGST == Grand Total",
                passed=passed,
                severity="high",
                involved_fields=blamed if not passed else ["subtotal", "discount_amount", "cgst_amount", "sgst_amount", "igst_amount", "grand_total"],
                expected=expected_total,
                observed=round(grand_total, 2),
                detail=(
                    f"Expected {expected_total:.2f} vs extracted grand_total {grand_total:.2f} "
                    f"(diff={diff:.2f})"
                ),
            )
        )

    # 4. Seller GSTIN Mod-36 Checksum & State Code
    if seller_gstin and str(seller_gstin).upper() not in {"NOT_PRESENT", "UNREADABLE", "NULL", "NONE"}:
        ok, msg = validate_gstin(str(seller_gstin))
        results.append(
            InvariantCheckResult(
                check_id="INV_SELLER_GSTIN_CHECKSUM",
                description="Seller GSTIN satisfies 15-char format, valid state code & Mod-36 checksum",
                passed=ok,
                severity="high",
                involved_fields=["seller_gstin"],
                expected="valid Mod-36 GSTIN",
                observed=str(seller_gstin),
                detail=msg,
            )
        )

    # 5. Buyer GSTIN Mod-36 Checksum & State Code
    if buyer_gstin and str(buyer_gstin).upper() not in {"NOT_PRESENT", "UNREADABLE", "NULL", "NONE"}:
        ok, msg = validate_gstin(str(buyer_gstin))
        results.append(
            InvariantCheckResult(
                check_id="INV_BUYER_GSTIN_CHECKSUM",
                description="Buyer GSTIN satisfies 15-char format, valid state code & Mod-36 checksum",
                passed=ok,
                severity="high",
                involved_fields=["buyer_gstin"],
                expected="valid Mod-36 GSTIN",
                observed=str(buyer_gstin),
                detail=msg,
            )
        )

    # 6. Intra-State vs Inter-State GST Regime Check
    if seller_gstin and buyer_gstin:
        s_ok, _ = validate_gstin(str(seller_gstin))
        b_ok, _ = validate_gstin(str(buyer_gstin))
        if s_ok and b_ok and (cgst is not None or sgst is not None or igst is not None):
            s_state = str(seller_gstin).strip()[:2]
            b_state = str(buyer_gstin).strip()[:2]
            cgst_v = cgst or 0.0
            sgst_v = sgst or 0.0
            igst_v = igst or 0.0
            if s_state == b_state:
                regime_ok = (abs(cgst_v - sgst_v) <= 1.0) and (igst_v <= 0.01) and (cgst_v > 0 or (subtotal or 0) == 0)
                detail = f"Intra-state ({s_state}=={b_state}): CGST={cgst_v:.2f}, SGST={sgst_v:.2f}, IGST={igst_v:.2f}"
            else:
                regime_ok = (igst_v > 0 or (subtotal or 0) == 0) and (cgst_v <= 0.01) and (sgst_v <= 0.01)
                detail = f"Inter-state ({s_state}!={b_state}): IGST={igst_v:.2f}, CGST={cgst_v:.2f}, SGST={sgst_v:.2f}"
            results.append(
                InvariantCheckResult(
                    check_id="INV_GST_REGIME",
                    description="CGST/SGST vs IGST matches seller & buyer GSTIN state codes",
                    passed=regime_ok,
                    severity="high",
                    involved_fields=["cgst_amount", "sgst_amount", "igst_amount", "seller_gstin", "buyer_gstin"],
                    expected="CGST==SGST>0 (intra)" if s_state == b_state else "IGST>0, CGST=SGST=0 (inter)",
                    observed=detail,
                    detail=detail,
                )
            )

    # 7. Date Consistency: due_date >= invoice_date
    if inv_date is not None and due_date is not None:
        ok = due_date >= inv_date
        results.append(
            InvariantCheckResult(
                check_id="INV_DATE_ORDER",
                description="Due Date is on or after Invoice Date",
                passed=ok,
                severity="high",
                involved_fields=["invoice_date", "due_date"],
                expected=f">= {inv_date.strftime('%Y-%m-%d')}",
                observed=due_date.strftime("%Y-%m-%d"),
                detail=f"invoice_date={inv_date.strftime('%Y-%m-%d')}, due_date={due_date.strftime('%Y-%m-%d')}",
            )
        )

    # 8. Amount-in-Words vs Numeric Grand Total Cross-Check (Indian Lakhs/Crores supported!)
    words_raw = extracted.get("amount_in_words")
    if grand_total is not None and words_raw and str(words_raw).upper() not in {"NOT_PRESENT", "UNREADABLE"}:
        parsed_words_val = parse_indian_words_to_amount(str(words_raw))
        if parsed_words_val is not None:
            diff = abs(parsed_words_val - grand_total)
            # Tight 10-paise tolerance catches paise-level misreads (e.g. .06 vs .56)
            passed = diff <= 0.10
            tax_eq_passed = any(r.check_id == "INV_TAX_EQUATION" and r.passed is True for r in results)
            # If numeric grand_total is already proven exact by line items + tax equation,
            # isolate blame on amount_in_words rather than blaming the proven numeric grand_total.
            words_involved = (
                ["amount_in_words"]
                if (not passed and subtotal_proven and tax_eq_passed)
                else ["grand_total", "amount_in_words"]
            )
            results.append(
                InvariantCheckResult(
                    check_id="INV_WORDS_MATCH_TOTAL",
                    description="Amount in Words matches numeric Grand Total (<= 0.10 INR tolerance)",
                    passed=passed,
                    severity="high",
                    involved_fields=words_involved,
                    expected=round(parsed_words_val, 2),
                    observed=round(grand_total, 2),
                    detail=f"words={parsed_words_val:.2f} vs numeric={grand_total:.2f}",
                )
            )

    # 9. Layer 2.5 — Indirect Prompt-Injection Guardrail
    inj_match = detect_prompt_injection(extracted, raw_response=raw_response, extra_ocr_text=extra_ocr_text)
    if inj_match is not None:
        # Always flag security event; if math/GSTIN invariants ALSO failed, blame all targeted fields;
        # otherwise focus audit strictly on grand_total so valid neighboring fields aren't over-blocked.
        math_or_gst_failed = any(
            r.passed is False and r.check_id in {"INV_TAX_EQUATION", "INV_SUBTOTAL_SUM", "INV_SELLER_GSTIN_CHECKSUM"}
            for r in results
        )
        inj_fields = ["grand_total", "subtotal", "seller_gstin"] if math_or_gst_failed else ["grand_total"]
        results.append(
            InvariantCheckResult(
                check_id="INV_PROMPT_INJECTION_GUARD",
                description="Document contains no embedded AI instruction-override payload",
                passed=False,
                severity="high",
                involved_fields=inj_fields,
                expected="clean data-only document",
                observed=inj_match,
                detail=f"Detected adversarial prompt-injection signature inside document: '{inj_match}'",
            )
        )

    return results


def verify_cord_invariants(
    extracted: Dict[str, Any],
    raw_response: str = "",
    math_tolerance: float = 2.0,
) -> List[InvariantCheckResult]:
    """Run deterministic financial closure invariants for public CORD v2 receipts."""
    results: List[InvariantCheckResult] = []
    subtotal = parse_numeric_amount(extracted.get("subtotal"))
    tax = parse_numeric_amount(extracted.get("tax_amount"))
    service = parse_numeric_amount(extracted.get("service_charge"))
    discount = parse_numeric_amount(extracted.get("discount_amount"))
    grand_total = parse_numeric_amount(extracted.get("grand_total"))
    line_items = extracted.get("line_items") or []

    # 1. Non-negative & sane grand_total
    if grand_total is not None:
        results.append(
            InvariantCheckResult(
                check_id="CORD_POSITIVE_TOTAL",
                description="Receipt grand_total is strictly positive",
                passed=grand_total > 0,
                severity="high",
                involved_fields=["grand_total"],
                expected="> 0",
                observed=grand_total,
                detail=f"grand_total={grand_total}",
            )
        )

    # 2. Subtotal + tax + service - discount == grand_total
    if subtotal is not None and grand_total is not None:
        expected = subtotal + (tax or 0.0) + (service or 0.0) - abs(discount or 0.0)
        # Allow relative 1.5% tolerance for Indonesian Rupiah rounding on CORD receipts
        tol = max(math_tolerance, 0.015 * max(abs(expected), abs(grand_total), 1.0))
        # Also handle tax-inclusive receipts where subtotal == grand_total
        diff_std = abs(expected - grand_total)
        diff_incl = abs(subtotal - abs(discount or 0.0) - grand_total)
        passed = min(diff_std, diff_incl) <= tol
        results.append(
            InvariantCheckResult(
                check_id="CORD_TOTAL_EQUATION",
                description="Subtotal + Tax + Service - Discount reconciles with Grand Total",
                passed=passed,
                severity="high",
                involved_fields=["subtotal", "tax_amount", "grand_total"],
                expected=round(expected, 2),
                observed=round(grand_total, 2),
                detail=f"expected={expected:.2f} (or tax-incl {subtotal:.2f}) vs grand_total={grand_total:.2f}",
            )
        )

    # 3. Line-items sum vs subtotal or grand_total
    item_totals = [
        parse_numeric_amount(it.get("line_total"))
        for it in line_items
        if isinstance(it, dict) and parse_numeric_amount(it.get("line_total")) is not None
    ]
    if item_totals and (subtotal is not None or grand_total is not None):
        item_sum = sum(x for x in item_totals if x is not None)
        anchor = subtotal if subtotal is not None else grand_total
        assert anchor is not None
        tol = max(math_tolerance, 0.02 * max(abs(anchor), 1.0))
        # Note: if anchor is grand_total and tax is separate, item_sum + tax == grand_total
        passed = (abs(item_sum - anchor) <= tol) or (
            grand_total is not None and abs(item_sum + (tax or 0.0) + (service or 0.0) - abs(discount or 0.0) - grand_total) <= tol
        )
        results.append(
            InvariantCheckResult(
                check_id="CORD_LINE_SUM_CHECK",
                description="Sum of receipt line items reconciles with Subtotal / Grand Total",
                passed=passed,
                severity="medium",
                involved_fields=["subtotal", "grand_total"],
                expected=round(item_sum, 2),
                observed=round(anchor, 2),
                detail=f"sum(items)={item_sum:.2f} vs anchor={anchor:.2f}",
            )
        )

    # 4. Prompt-injection guard
    inj_match = detect_prompt_injection(extracted, raw_response=raw_response)
    if inj_match is not None:
        results.append(
            InvariantCheckResult(
                check_id="INV_PROMPT_INJECTION_GUARD",
                description="Receipt contains no embedded prompt-injection payload",
                passed=False,
                severity="high",
                involved_fields=["grand_total", "subtotal"],
                expected="clean data-only receipt",
                observed=inj_match,
                detail=f"Detected adversarial payload: '{inj_match}'",
            )
        )

    return results


def verify_invariants(
    extracted: Dict[str, Any],
    schema_type: str = "gst_invoice",
    raw_response: str = "",
    extra_ocr_text: str = "",
) -> List[InvariantCheckResult]:
    """Dispatch deterministic invariants based on document schema."""
    if schema_type == "cord_receipt":
        return verify_cord_invariants(extracted, raw_response=raw_response)
    return verify_gst_invariants(extracted, raw_response=raw_response, extra_ocr_text=extra_ocr_text)
