"""Authentic Indian GSTIN (Mod-36), PAN, HSN/SAC, date, and Indian-numbering utilities.

All synthetic identifiers produced here use deterministic, fictional company codes
and never reference real taxpayers or PII.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Optional, Tuple

# Official Indian GST State/UT codes (01 through 38)
INDIAN_GST_STATE_CODES = {
    "01": "Jammu & Kashmir",
    "02": "Himachal Pradesh",
    "03": "Punjab",
    "04": "Chandigarh",
    "05": "Uttarakhand",
    "06": "Haryana",
    "07": "Delhi",
    "08": "Rajasthan",
    "09": "Uttar Pradesh",
    "10": "Bihar",
    "11": "Sikkim",
    "12": "Arunachal Pradesh",
    "13": "Nagaland",
    "14": "Manipur",
    "15": "Mizoram",
    "16": "Tripura",
    "17": "Meghalaya",
    "18": "Assam",
    "19": "West Bengal",
    "20": "Jharkhand",
    "21": "Odisha",
    "22": "Chhattisgarh",
    "23": "Madhya Pradesh",
    "24": "Gujarat",
    "26": "Dadra & Nagar Haveli and Daman & Diu",
    "27": "Maharashtra",
    "28": "Andhra Pradesh (Old)",
    "29": "Karnataka",
    "30": "Goa",
    "31": "Lakshadweep",
    "32": "Kerala",
    "33": "Tamil Nadu",
    "34": "Puducherry",
    "35": "Andaman & Nicobar Islands",
    "36": "Telangana",
    "37": "Andhra Pradesh",
    "38": "Ladakh",
}

_GSTIN_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_GSTIN_REGEX = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z]{1}[1-9A-Z]{1}Z[0-9A-Z]{1}$")
_HSN_REGEX = re.compile(r"^\d{4}(\d{2})?(\d{2})?$")


def compute_gstin_checksum(first_14: str) -> str:
    """Compute the official 15th-character Mod-36 GSTIN check digit."""
    s = first_14.strip().upper()
    if len(s) != 14:
        raise ValueError(f"GSTIN prefix must be 14 characters, got {len(s)}: {first_14!r}")
    total = 0
    for idx, ch in enumerate(s):
        code_point = _GSTIN_CHARS.index(ch)
        factor = 1 if idx % 2 == 0 else 2
        product = code_point * factor
        quotient, remainder = divmod(product, 36)
        total += quotient + remainder
    check_code = (36 - (total % 36)) % 36
    return _GSTIN_CHARS[check_code]


def make_valid_gstin(state_code: str, pan_10: str, entity_num: str = "1") -> str:
    """Construct a syntactically and checksum-valid 15-character synthetic GSTIN."""
    prefix = f"{state_code}{pan_10.upper()}{entity_num.upper()}Z"
    return prefix + compute_gstin_checksum(prefix)


def validate_gstin(gstin: Optional[str]) -> Tuple[bool, str]:
    """Validate structure, state code, embedded PAN, and Mod-36 checksum of an Indian GSTIN."""
    if not gstin or not isinstance(gstin, str):
        return False, "Missing or non-string GSTIN"
    cleaned = re.sub(r"[\s\-]", "", gstin.strip().upper())
    if len(cleaned) != 15:
        return False, f"Invalid GSTIN length ({len(cleaned)} != 15): {cleaned}"
    state_code = cleaned[:2]
    if state_code not in INDIAN_GST_STATE_CODES:
        return False, f"Invalid Indian GST state code '{state_code}'"
    if not _GSTIN_REGEX.match(cleaned):
        return False, f"GSTIN does not match Indian PAN/entity format: {cleaned}"
    expected_check = compute_gstin_checksum(cleaned[:14])
    if cleaned[14] != expected_check:
        return (
            False,
            f"GSTIN Mod-36 checksum mismatch: observed '{cleaned[14]}', expected '{expected_check}'",
        )
    return True, f"Valid GSTIN ({INDIAN_GST_STATE_CODES[state_code]})"


def validate_hsn_sac(code: Optional[str]) -> bool:
    """Validate 4-, 6-, or 8-digit Indian HSN/SAC code."""
    if not code:
        return False
    return bool(_HSN_REGEX.match(str(code).strip()))


def parse_indian_date(date_str: Optional[str]) -> Optional[datetime]:
    """Parse common Indian & ISO invoice date formats into datetime."""
    if not date_str or not isinstance(date_str, str):
        return None
    s = date_str.strip()
    formats = [
        "%Y-%m-%d",
        "%d-%m-%Y",
        "%d/%m/%Y",
        "%d.%m.%Y",
        "%d %b %Y",
        "%d %B %Y",
        "%d-%b-%Y",
        "%b %d, %Y",
        "%Y/%m/%d",
    ]
    for fmt in formats:
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def parse_numeric_amount(value: object) -> Optional[float]:
    """Parse Indian or standard formatted currency strings (e.g. '₹1,24,500.50') to float."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    if not s or s.upper() in {"NULL", "NONE", "N/A", "NA", "UNREADABLE", "NOT_PRESENT", "ABSTAIN"}:
        return None
    # Remove currency symbols, commas, spaces, trailing '/-'
    s = s.replace("₹", "").replace("Rs.", "").replace("Rs", "").replace("INR", "")
    s = s.replace("/-", "").replace(",", "").strip()
    match = re.search(r"-?\d+(?:\.\d+)?", s)
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


_ONES = [
    "",
    "One",
    "Two",
    "Three",
    "Four",
    "Five",
    "Six",
    "Seven",
    "Eight",
    "Nine",
    "Ten",
    "Eleven",
    "Twelve",
    "Thirteen",
    "Fourteen",
    "Fifteen",
    "Sixteen",
    "Seventeen",
    "Eighteen",
    "Nineteen",
]
_TENS = [
    "",
    "",
    "Twenty",
    "Thirty",
    "Forty",
    "Fifty",
    "Sixty",
    "Seventy",
    "Eighty",
    "Ninety",
]


def _two_digit_words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    t, o = divmod(n, 10)
    return f"{_TENS[t]} {_ONES[o]}".strip()


def _three_digit_words(n: int) -> str:
    h, rem = divmod(n, 100)
    parts = []
    if h:
        parts.append(f"{_ONES[h]} Hundred")
    if rem:
        parts.append(_two_digit_words(rem))
    return " ".join(parts)


def amount_to_indian_words(amount: float) -> str:
    """Convert a rupee amount into standard Indian English words (Lakhs/Crores + Paise)."""
    rupees = int(round(amount * 100)) // 100
    paise = int(round(amount * 100)) % 100

    if rupees == 0:
        rupee_str = "Zero"
    else:
        parts = []
        crore, rem = divmod(rupees, 10_000_000)
        lakh, rem = divmod(rem, 100_000)
        thousand, rem = divmod(rem, 1_000)
        if crore:
            parts.append(f"{_three_digit_words(crore)} Crore")
        if lakh:
            parts.append(f"{_two_digit_words(lakh)} Lakh")
        if thousand:
            parts.append(f"{_two_digit_words(thousand)} Thousand")
        if rem:
            parts.append(_three_digit_words(rem))
        rupee_str = " ".join(parts)

    if paise > 0:
        return f"Rupees {rupee_str} and {_two_digit_words(paise)} Paise Only"
    return f"Rupees {rupee_str} Only"


_WORD_TO_NUM = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_SCALES = {
    "hundred": 100,
    "thousand": 1_000,
    "lakh": 100_000,
    "lakhs": 100_000,
    "lac": 100_000,
    "lacs": 100_000,
    "million": 1_000_000,
    "crore": 10_000_000,
    "crores": 10_000_000,
}


def parse_indian_words_to_amount(text: Optional[str]) -> Optional[float]:
    """Parse Indian English amount-in-words (including Lakhs/Crores and Paise) into a float."""
    if not text or not isinstance(text, str):
        return None
    cleaned = re.sub(r"[^a-zA-Z\s]", " ", text.lower())
    tokens = [
        t for t in cleaned.split() if t not in {"rupees", "rupee", "inr", "only", "and", "rs"}
    ]
    if not tokens:
        return None

    def _parse_group(words: list[str]) -> Optional[int]:
        if not words:
            return 0
        total = 0
        current = 0
        matched_any = False
        for w in words:
            if w in _WORD_TO_NUM:
                current += _WORD_TO_NUM[w]
                matched_any = True
            elif w == "hundred":
                current = (current or 1) * 100
                matched_any = True
            elif w in _SCALES:
                scale = _SCALES[w]
                total += (current or 1) * scale
                current = 0
                matched_any = True
            else:
                # Unknown token makes parsing unreliable — return None to avoid false mismatch
                return None
        return (total + current) if matched_any else None

    if "paise" in tokens or "paisa" in tokens:
        idx = tokens.index("paise") if "paise" in tokens else tokens.index("paisa")
        rupee_tokens = tokens[:idx]
        # Paise words sit immediately before "paise" (up to 2 tokens)
        # Split if there's a clear boundary (e.g. "Rupees Ten Thousand Fifty Paise" -> tricky without 'and').
        # Better: split on raw 'and' before stripping!
        raw_parts = re.split(r"\band\b", cleaned)
        if len(raw_parts) >= 2 and ("paise" in raw_parts[-1] or "paisa" in raw_parts[-1]):
            r_toks = [
                t
                for t in " ".join(raw_parts[:-1]).split()
                if t not in {"rupees", "rupee", "inr", "only", "rs"}
            ]
            p_toks = [
                t
                for t in raw_parts[-1].split()
                if t not in {"paise", "paisa", "only"}
            ]
            r_val = _parse_group(r_toks)
            p_val = _parse_group(p_toks)
            if r_val is None or p_val is None:
                return None
            return round(r_val + p_val / 100.0, 2)
        _ = rupee_tokens  # fallback below
    val = _parse_group(tokens)
    return float(val) if val is not None else None


def format_inr(amount: float) -> str:
    """Format a float in Indian grouping style (e.g. 1,24,500.00)."""
    neg = amount < 0
    amount = abs(amount)
    int_part, dec_part = f"{amount:.2f}".split(".")
    if len(int_part) <= 3:
        grouped = int_part
    else:
        last3 = int_part[-3:]
        rest = int_part[:-3]
        chunks = []
        while len(rest) > 2:
            chunks.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            chunks.append(rest)
        grouped = ",".join(reversed(chunks)) + "," + last3
    return f"-{grouped}.{dec_part}" if neg else f"{grouped}.{dec_part}"
