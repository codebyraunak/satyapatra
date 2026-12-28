"""Phase 5 unit tests: Streamlit dashboard upload validation, error formatting, and JSON audit export."""

from __future__ import annotations

import io
import json
from pathlib import Path

from PIL import Image

from app import (
    build_audit_export_json,
    format_backend_error,
    load_calibration_safe,
    load_uploaded_image,
)
from satyapatra.schemas import (
    Decision,
    DocumentAudit,
    FieldAudit,
    ImageQualityReport,
    VisualEvidenceStatus,
)


def _sample_audit() -> DocumentAudit:
    q = ImageQualityReport(
        width=800,
        height=1000,
        blur_score=240.0,
        contrast_std=52.0,
        mean_brightness=210.0,
        estimated_skew_deg=0.0,
        dark_occlusion_ratio=0.01,
        quality_score=0.92,
    )
    return DocumentAudit(
        doc_id="demo_doc_01",
        schema_type="gst_invoice",
        document_decision=Decision.AUTO_ACCEPT,
        document_risk_score=0.05,
        quality_report=q,
        extracted_fields={"grand_total": 11800.0},
        field_audits={
            "grand_total": FieldAudit(
                field_name="grand_total",
                value=11800.0,
                raw_primary_value=11800.0,
                decision=Decision.AUTO_ACCEPT,
                risk_score=0.05,
                confidence=0.95,
                evidence_status=VisualEvidenceStatus.DIRECT_VISIBLE,
                evidence_note="Direct visual evidence.",
            )
        },
        patram_calls=1,
        latency_ms=420.0,
    )


def test_load_uploaded_image_handles_valid_corrupt_empty_and_tiny():
    # Empty bytes
    img, err = load_uploaded_image(b"", "empty.png")
    assert img is None and "empty" in (err or "").lower()

    # Corrupt bytes
    img, err = load_uploaded_image(b"not-a-valid-image-stream", "corrupt.png")
    assert img is None and "could not decode" in (err or "").lower()

    # Tiny image (< 32px)
    tiny_buf = io.BytesIO()
    Image.new("RGB", (10, 10), (255, 255, 255)).save(tiny_buf, format="PNG")
    img, err = load_uploaded_image(tiny_buf.getvalue(), "tiny.png")
    assert img is None and "too small" in (err or "").lower()

    # Valid PNG
    ok_buf = io.BytesIO()
    Image.new("RGB", (128, 128), (240, 240, 240)).save(ok_buf, format="PNG")
    img, err = load_uploaded_image(ok_buf.getvalue(), "valid.png")
    assert img is not None and err is None and img.size == (128, 128)


def test_format_backend_error_gives_actionable_diagnostics():
    assert "HF_TOKEN" in format_backend_error(RuntimeError("401 Unauthorized: gated repo"), "HF GPU")
    assert "vllm serve" in format_backend_error(ConnectionError("Connection refused"), "vLLM")
    assert "4-bit" in format_backend_error(RuntimeError("CUDA out of memory"), "HF GPU")
    assert "requirements-gpu.txt" in format_backend_error(ImportError("No module named 'torch'"), "HF GPU")


def test_load_calibration_safe_handles_missing_and_corrupt(tmp_path: Path):
    cfg_miss, warn_miss = load_calibration_safe(str(tmp_path / "does_not_exist.json"))
    assert warn_miss is not None and "not found" in warn_miss.lower()
    assert cfg_miss.accept_risk_threshold == 0.24

    bad = tmp_path / "bad.json"
    bad.write_text("{corrupt json", encoding="utf-8")
    _, warn_bad = load_calibration_safe(str(bad))
    assert warn_bad is not None and "failed to parse" in warn_bad.lower()


def test_build_audit_export_json_includes_provenance_and_evidence():
    raw = build_audit_export_json(
        _sample_audit(),
        execution_mode="LIVE_INFERENCE",
        calibration_info={"calibration_status": "CALIBRATED", "target_met": True},
    )
    parsed = json.loads(raw)
    assert parsed["execution_provenance"] == "LIVE_INFERENCE"
    assert parsed["calibration_metadata"]["calibration_status"] == "CALIBRATED"
    assert parsed["audit"]["field_audits"]["grand_total"]["evidence_status"] == "DIRECT_VISIBLE"
