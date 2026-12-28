"""Layer 0: Fast Deterministic Image Quality Gate, Auto-Remediation, and Smart Field Cropping.

Quantifies document scan quality (blur, skew, contrast, exposure, occlusion) in ~5ms on CPU,
automatically repairs correctable degradations (deskew, CLAHE, gentle unsharp) before Patram 1.5
reads the page, and generates targeted zoomed/enhanced crops for Layer 3 OCR 3.0 re-reading.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from satyapatra.schemas import ImageQualityReport


def _estimate_skew_angle(gray: np.ndarray) -> float:
    """Estimate small document skew angle in degrees via probabilistic Hough lines."""
    h, w = gray.shape[:2]
    if w > 640:
        scale = 640.0 / w
        gray = cv2.resize(gray, (640, max(64, int(h * scale))), interpolation=cv2.INTER_AREA)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=80,
        minLineLength=max(32, gray.shape[1] // 8),
        maxLineGap=12,
    )
    if lines is None or len(lines) == 0:
        return 0.0

    angles: List[float] = []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        dx, dy = int(x2) - int(x1), int(y2) - int(y1)
        if abs(dx) < 10:
            continue
        ang = math.degrees(math.atan2(dy, dx))
        # Keep near-horizontal text/table lines only
        if -18.0 <= ang <= 18.0:
            angles.append(ang)
    if not angles:
        return 0.0
    return float(np.median(angles))


def assess_image_quality(img: Image.Image) -> ImageQualityReport:
    """Assess image readability using deterministic computer vision signals."""
    rgb = np.array(img.convert("RGB"))
    h, w, _ = rgb.shape
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # 1. Sharpness via Variance of Laplacian
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # 2. Contrast & Exposure
    contrast_std = float(gray.std())
    mean_brightness = float(gray.mean())
    # 3. Skew angle
    skew_deg = _estimate_skew_angle(gray)
    # 4. Dark occlusion ratio (ink blots / heavy black shadows)
    dark_occlusion_ratio = float((gray < 35).mean())

    flags: List[str] = []
    # Normalize each component to [0, 1] quality contribution
    # Typical crisp document: blur_score > 180; moderate blur: 40-120; severe: < 30
    sharpness_q = min(1.0, blur_score / 220.0)
    if blur_score < 35.0:
        flags.append("SEVERE_BLUR")
    elif blur_score < 110.0:
        flags.append("MODERATE_BLUR")

    contrast_q = min(1.0, contrast_std / 48.0)
    if contrast_std < 22.0:
        flags.append("LOW_CONTRAST")

    # Ideal scanned page brightness ~170-245
    if mean_brightness < 95.0:
        brightness_q = max(0.2, mean_brightness / 130.0)
        flags.append("UNDEREXPOSED_DARK")
    elif mean_brightness > 250.0:
        brightness_q = 0.5
        flags.append("OVEREXPOSED_WASHED")
    else:
        brightness_q = 1.0

    skew_q = max(0.3, 1.0 - abs(skew_deg) / 15.0)
    if abs(skew_deg) >= 1.5:
        flags.append(f"SKEWED({skew_deg:+.1f}deg)")

    res_q = 1.0 if min(w, h) >= 600 else max(0.3, min(w, h) / 600.0)
    if min(w, h) < 500:
        flags.append("LOW_RESOLUTION")

    if dark_occlusion_ratio > 0.14:
        flags.append("HEAVY_DARK_OCCLUSION")

    quality_score = float(
        np.clip(
            0.40 * sharpness_q
            + 0.20 * contrast_q
            + 0.15 * brightness_q
            + 0.15 * skew_q
            + 0.10 * res_q,
            0.0,
            1.0,
        )
    )
    is_severely_degraded = (blur_score < 28.0) or (quality_score < 0.38)

    return ImageQualityReport(
        width=w,
        height=h,
        blur_score=round(blur_score, 2),
        contrast_std=round(contrast_std, 2),
        mean_brightness=round(mean_brightness, 2),
        estimated_skew_deg=round(skew_deg, 2),
        dark_occlusion_ratio=round(dark_occlusion_ratio, 4),
        quality_score=round(quality_score, 4),
        is_severely_degraded=is_severely_degraded,
        flags=flags,
    )


def remediate_image(
    img: Image.Image, report: Optional[ImageQualityReport] = None
) -> Tuple[Image.Image, ImageQualityReport]:
    """Auto-repair correctable scan degradations (deskew, CLAHE, gentle unsharp) before Patram 1.5."""
    rep = report or assess_image_quality(img)
    out = img.convert("RGB")
    applied: List[str] = []

    # 1. Deskew if significant tilt detected
    if abs(rep.estimated_skew_deg) >= 1.3 and abs(rep.estimated_skew_deg) <= 15.0:
        # Rotate opposite to detected skew
        out = out.rotate(
            rep.estimated_skew_deg,
            resample=Image.BICUBIC,
            expand=True,
            fillcolor=(250, 250, 250),
        )
        applied.append(f"auto_deskew({rep.estimated_skew_deg:+.1f}deg)")

    # 2. CLAHE illumination & contrast normalization if dark/uneven/low contrast
    if rep.mean_brightness < 175.0 or rep.contrast_std < 38.0 or "MODERATE_BLUR" in rep.flags or "SEVERE_BLUR" in rep.flags:
        bgr = cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR)
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_ch)
        merged = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2RGB)
        out = Image.fromarray(merged)
        applied.append("clahe_lighting_norm")

    # 3. Gentle unsharp mask for mild/moderate blur (leave crisp scans untouched)
    if rep.blur_score < 115.0:
        out = out.filter(ImageFilter.UnsharpMask(radius=1.4, percent=135, threshold=3))
        applied.append("unsharp_mask")

    updated = rep.model_copy(update={"remediation_applied": applied})
    return out, updated


def get_field_region_box(
    field_name: str, schema_type: str = "gst_invoice"
) -> Tuple[float, float, float, float]:
    """Return normalized (x1, y1, x2, y2) expected region for a field."""
    if schema_type == "gst_invoice":
        region_map = {
            "seller_gstin": (0.0, 0.05, 0.65, 0.38),
            "seller_name": (0.0, 0.05, 0.65, 0.35),
            "invoice_number": (0.45, 0.05, 1.0, 0.35),
            "invoice_date": (0.45, 0.05, 1.0, 0.35),
            "due_date": (0.45, 0.05, 1.0, 0.38),
            "buyer_gstin": (0.0, 0.18, 0.72, 0.48),
            "buyer_name": (0.0, 0.18, 0.75, 0.45),
            "subtotal": (0.40, 0.42, 1.0, 0.92),
            "cgst_amount": (0.40, 0.42, 1.0, 0.92),
            "sgst_amount": (0.40, 0.42, 1.0, 0.92),
            "igst_amount": (0.40, 0.42, 1.0, 0.92),
            "discount_amount": (0.40, 0.42, 1.0, 0.92),
            "grand_total": (0.40, 0.45, 1.0, 0.94),
            "amount_in_words": (0.0, 0.45, 0.62, 0.90),
        }
        return region_map.get(field_name, (0.0, 0.0, 1.0, 1.0))
    if field_name in {"subtotal", "tax_amount", "service_charge", "discount_amount", "grand_total"}:
        return (0.0, 0.35, 1.0, 1.0)
    return (0.0, 0.0, 1.0, 1.0)


def assess_field_region_evidence(
    img: Image.Image, field_name: str, schema_type: str = "gst_invoice"
) -> dict:
    """Assess physical visual quality & local occlusion (smudge strip / ink blot / local blur) in a field region.

    Uses zero extra VLM calls; inspects only physical pixel structure inside the expected field band.
    """
    rx1, ry1, rx2, ry2 = get_field_region_box(field_name, schema_type=schema_type)
    rgb = np.array(img.convert("RGB"))
    h, w, _ = rgb.shape
    x1, y1 = max(0, int(w * rx1)), max(0, int(h * ry1))
    x2, y2 = min(w, int(w * rx2)), min(h, int(h * ry2))
    if x2 <= x1 + 16 or y2 <= y1 + 16:
        return {
            "has_ink_blot": False,
            "has_smudge_strip": False,
            "is_locally_blurred": False,
            "has_local_occlusion": False,
            "local_blur_score": 0.0,
            "occlusion_note": "",
        }

    roi = rgb[y1:y2, x1:x2]
    gray_full = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    local_blur = float(cv2.Laplacian(gray_full, cv2.CV_64F).var())
    local_contrast = float(gray_full.std())
    is_locally_blurred = (local_blur < 25.0) or (local_contrast < 14.0)

    # Downscale to <=320px width for fast O(HW) macro-occlusion detection (~2 ms/image)
    fh, fw = gray_full.shape
    if fw > 320:
        scale = 320.0 / fw
        gray = cv2.resize(
            gray_full, (320, max(32, int(fh * scale))), interpolation=cv2.INTER_AREA
        )
    else:
        gray = gray_full
    rh, rw = gray.shape

    # 1. Interior dark ink-blot / redaction block check (restrict horizontally so dark tabletops don't fire)
    x_pad_l = int(rw * (0.25 if schema_type == "cord_receipt" else 0.08))
    x_pad_r = int(rw * (0.75 if schema_type == "cord_receipt" else 0.92))
    inner = gray[:, x_pad_l:x_pad_r]
    has_ink_blot = False
    if inner.size > 0 and float(np.percentile(inner, 75)) > 110.0:
        dark = (inner < 38).astype(np.uint8)
        k_ink = cv2.getStructuringElement(
            cv2.MORPH_RECT, (max(8, inner.shape[1] // 10), max(8, rh // 14))
        )
        ink_frac = float(cv2.morphologyEx(dark, cv2.MORPH_OPEN, k_ink).mean())
        has_ink_blot = ink_frac > 0.04

    # 2. Horizontal smudge / whiteout / overexposed occlusion strip bounded by sharp step edges
    central = gray[:, int(rw * 0.18) : int(rw * 0.82)]
    has_smudge_strip = False
    if central.shape[0] > 32 and central.shape[1] > 20:
        row_mean = central.mean(axis=1)
        row_p05 = np.percentile(central, 5, axis=1)
        diff = np.diff(row_mean)
        min_h = max(8, int(rh * 0.03))
        max_h = max(24, int(rh * 0.22))
        for y_top in range(3, len(diff) - min_h - 3):
            if diff[y_top] < 14.0:
                continue
            y_end_max = min(len(diff) - 2, y_top + max_h)
            sub_d = diff[y_top + min_h : y_end_max]
            if len(sub_d) == 0:
                continue
            rel_bot = int(np.argmin(sub_d))
            if sub_d[rel_bot] > -14.0:
                continue
            y_bot = y_top + min_h + rel_bot
            if y_bot - 1 <= y_top + 2:
                continue
            above = float(row_mean[max(0, y_top - 8) : y_top].mean())
            below = float(row_mean[y_bot + 2 : min(rh, y_bot + 10)].mean())
            strip_m = float(row_mean[y_top + 2 : y_bot - 1].mean())
            strip_p05 = float(row_p05[y_top + 2 : y_bot - 1].min())
            col_top_jump = (
                central[min(rh - 1, y_top + 2), :].astype(float)
                - central[max(0, y_top - 2), :].astype(float)
            ) > 15.0
            col_bot_jump = (
                central[max(0, y_bot - 1), :].astype(float)
                - central[min(rh - 1, y_bot + 3), :].astype(float)
            ) > 15.0
            horiz_cov = float((col_top_jump & col_bot_jump).mean())
            if strip_p05 > 135.0 and strip_m > max(above, below) + 18.0 and horiz_cov >= 0.45:
                has_smudge_strip = True
                break

    notes = []
    if has_smudge_strip:
        notes.append("local_smudge_or_whiteout_strip")
    if has_ink_blot:
        notes.append("local_dark_ink_blot")
    if is_locally_blurred:
        notes.append(f"local_blur({local_blur:.1f})")

    return {
        "has_ink_blot": has_ink_blot,
        "has_smudge_strip": has_smudge_strip,
        "is_locally_blurred": is_locally_blurred,
        "has_local_occlusion": bool(has_ink_blot or has_smudge_strip),
        "local_blur_score": round(local_blur, 2),
        "occlusion_note": ", ".join(notes),
    }


def make_enhanced_field_view(
    img: Image.Image, field_name: str, schema_type: str = "gst_invoice"
) -> Image.Image:
    """Create a zoomed, high-contrast crop centered on the expected region for Layer 3 OCR 3.0 re-read.

    For unseen arbitrary layouts, we use generous overlapping semantic quadrants (55-65% of page)
    so the target field stays inside the crop while cutting out adversarial footers/clutter.
    """
    w, h = img.size
    rx1, ry1, rx2, ry2 = get_field_region_box(field_name, schema_type=schema_type)

    crop = img.crop((int(w * rx1), int(h * ry1), int(w * rx2), int(h * ry2))).convert("RGB")
    # Upscale 1.35x + boost contrast & sharpness for crisp digit disambiguation
    crop = crop.resize((int(crop.width * 1.35), int(crop.height * 1.35)), Image.BICUBIC)
    crop = ImageEnhance.Contrast(crop).enhance(1.25)
    crop = crop.filter(ImageFilter.UnsharpMask(radius=1.2, percent=150, threshold=2))
    return crop
