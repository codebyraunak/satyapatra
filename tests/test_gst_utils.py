"""Unit tests for Indian GSTIN Mod-36 checksums, dates, and Indian Lakhs/Crores amount-in-words."""

import pytest

from satyapatra.gst_utils import (
    amount_to_indian_words,
    compute_gstin_checksum,
    format_inr,
    make_valid_gstin,
    parse_indian_date,
    parse_indian_words_to_amount,
    parse_numeric_amount,
    validate_gstin,
)


def test_gstin_generation_and_mod36_validation():
    gstin = make_valid_gstin("27", "AAKCK1042M")
    assert len(gstin) == 15
    ok, msg = validate_gstin(gstin)
    assert ok, msg

    # Corrupt checksum digit -> must fail!
    bad_last = "0" if gstin[-1] != "0" else "1"
    bad_gstin = gstin[:-1] + bad_last
    ok_bad, msg_bad = validate_gstin(bad_gstin)
    assert not ok_bad
    assert "checksum" in msg_bad.lower()

    # Invalid Indian state code '99' -> must fail!
    bad_state_prefix = "99AAKCK1042M1Z"
    bad_state = bad_state_prefix + compute_gstin_checksum(bad_state_prefix)
    ok_state, msg_state = validate_gstin(bad_state)
    assert not ok_state
    assert "state code" in msg_state.lower()


def test_indian_numbering_roundtrip():
    for amt in [14850.0, 124500.50, 1525000.0, 20400010.25]:
        words = amount_to_indian_words(amt)
        parsed = parse_indian_words_to_amount(words)
        assert parsed is not None
        assert abs(parsed - amt) < 0.02, f"Mismatch for {amt}: {words} -> {parsed}"


def test_numeric_and_date_parsers():
    assert parse_numeric_amount("₹1,24,500.50/-") == 124500.5
    assert parse_numeric_amount("Rs. 14,850.00") == 14850.0
    assert parse_numeric_amount("UNREADABLE") is None
    assert format_inr(124500.5) == "1,24,500.50"

    d1 = parse_indian_date("2026-04-15")
    d2 = parse_indian_date("15-04-2026")
    assert d1 is not None and d2 is not None and d1 == d2
