"""Unit tests for Layer 0 scan quality gate & auto-remediation."""

from PIL import Image, ImageDraw

from satyapatra.data.degradations import degrade_mobile_scan
from satyapatra.quality_gate import assess_image_quality, make_enhanced_field_view, remediate_image


def _sample_text_page() -> Image.Image:
    img = Image.new("RGB", (900, 1200), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.rectangle([40, 40, 860, 1160], outline=(20, 20, 20), width=4)
    for y in range(100, 1000, 45):
        d.line([(80, y), (820, y)], fill=(40, 40, 40), width=2)
        d.text((90, y - 20), f"INVOICE LINE ITEM {y}  QTY 5  TOTAL 14850.00", fill=(10, 10, 10))
    return img


def test_quality_gate_distinguishes_clean_vs_extreme_degraded():
    clean = _sample_text_page()
    q_clean = assess_image_quality(clean)
    assert q_clean.quality_score > 0.65
    assert not q_clean.is_severely_degraded

    extreme, _ = degrade_mobile_scan(clean, severity="extreme", seed=7)
    q_ext = assess_image_quality(extreme)
    assert q_ext.quality_score < q_clean.quality_score
    assert q_ext.blur_score < q_clean.blur_score

    rem_img, rep_after = remediate_image(extreme, q_ext)
    assert rem_img.size[0] > 0 and rem_img.size[1] > 0
    assert len(rep_after.remediation_applied) >= 1

    crop = make_enhanced_field_view(clean, "grand_total", schema_type="gst_invoice")
    assert crop.width > 0 and crop.height > 0
