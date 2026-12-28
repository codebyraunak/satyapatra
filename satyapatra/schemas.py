"""Core Pydantic data models for SatyaPatra extraction, invariants, and audit decisions."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class Decision(str, Enum):
    """Three-state routing decision for Track 3 Zero-Silent-Error pipelines."""

    AUTO_ACCEPT = "AUTO_ACCEPT"
    ABSTAIN_UNANSWERABLE = "ABSTAIN_UNANSWERABLE"
    ESCALATE_REVIEW = "ESCALATE_REVIEW"


class VisualEvidenceStatus(str, Enum):
    """Distinguishes direct visual proof from algebraic inference or unverified arithmetic closure."""

    DIRECT_VISIBLE = "DIRECT_VISIBLE"
    PARTIAL_VISIBLE = "PARTIAL_VISIBLE"
    UNREADABLE = "UNREADABLE"
    INFERRED_FROM_OTHER_FIELDS = "INFERRED_FROM_OTHER_FIELDS"
    ARITHMETIC_ONLY_UNVERIFIED = "ARITHMETIC_ONLY_UNVERIFIED"


class ImageQualityReport(BaseModel):
    """Layer 0 deterministic pre-read image quality assessment."""

    width: int
    height: int
    blur_score: float = Field(..., description="Variance of Laplacian (higher = sharper)")
    contrast_std: float = Field(..., description="Grayscale intensity std dev")
    mean_brightness: float = Field(..., description="Mean grayscale intensity [0, 255]")
    estimated_skew_deg: float = Field(..., description="Estimated skew angle in degrees")
    dark_occlusion_ratio: float = Field(..., description="Fraction of near-black pixels")
    quality_score: float = Field(..., ge=0.0, le=1.0, description="Composite image quality [0, 1]")
    is_severely_degraded: bool = False
    remediation_applied: List[str] = Field(default_factory=list)
    flags: List[str] = Field(default_factory=list)


class LineItem(BaseModel):
    """Single invoice or receipt line item."""

    description: Optional[str] = None
    hsn_sac: Optional[str] = None
    quantity: Optional[float] = None
    unit_price: Optional[float] = None
    line_total: Optional[float] = None


class GSTInvoiceExtraction(BaseModel):
    """Structured extraction schema for Indian GST tax invoices."""

    invoice_number: Optional[str] = None
    invoice_date: Optional[str] = None
    due_date: Optional[str] = None
    seller_name: Optional[str] = None
    seller_gstin: Optional[str] = None
    buyer_name: Optional[str] = None
    buyer_gstin: Optional[str] = None
    subtotal: Optional[float] = None
    cgst_amount: Optional[float] = None
    sgst_amount: Optional[float] = None
    igst_amount: Optional[float] = None
    discount_amount: Optional[float] = None
    grand_total: Optional[float] = None
    amount_in_words: Optional[str] = None
    line_items: List[LineItem] = Field(default_factory=list)


class CORDReceiptExtraction(BaseModel):
    """Structured extraction schema for public CORD v2 receipts."""

    subtotal: Optional[float] = None
    tax_amount: Optional[float] = None
    service_charge: Optional[float] = None
    discount_amount: Optional[float] = None
    grand_total: Optional[float] = None
    line_items: List[LineItem] = Field(default_factory=list)


class TokenUncertainty(BaseModel):
    """Per-field token-level uncertainty computed directly from Patram 1.5 logits."""

    min_token_prob: float = Field(1.0, ge=0.0, le=1.0)
    mean_token_prob: float = Field(1.0, ge=0.0, le=1.0)
    mean_logprob: float = 0.0
    max_token_entropy: float = Field(0.0, ge=0.0)
    token_count: int = 0
    estimated: bool = Field(
        False, description="True if logprobs came from exact logits; False if unavailable/fallback"
    )


class InvariantCheckResult(BaseModel):
    """Outcome of a single deterministic mathematical or domain check."""

    check_id: str
    description: str
    passed: Optional[bool] = Field(
        None, description="True=passed, False=violated, None=skipped due to missing operands"
    )
    severity: str = Field("high", description="high | medium | low")
    involved_fields: List[str] = Field(default_factory=list)
    expected: Optional[Any] = None
    observed: Optional[Any] = None
    detail: str = ""


class ReReadTrace(BaseModel):
    """Trace of Layer 3 selective multi-view OCR 3.0 re-reading for a flagged field."""

    field_name: str
    trigger_reasons: List[str] = Field(default_factory=list)
    primary_value: Any = None
    prompt_reread_value: Any = None
    enhanced_view_value: Any = None
    reread_confidence: float = 0.0
    views_agree: bool = False
    self_corrected: bool = False
    resolved_value: Any = None
    resolution_note: str = ""


class FieldAudit(BaseModel):
    """Complete verification audit for a single extracted field."""

    field_name: str
    value: Any = None
    raw_primary_value: Any = None
    decision: Decision
    risk_score: float = Field(..., ge=0.0, le=1.0, description="Calibrated probability of error [0, 1]")
    confidence: float = Field(..., ge=0.0, le=1.0, description="1 - risk_score")
    native_abstained: bool = False
    token_uncertainty: TokenUncertainty = Field(default_factory=TokenUncertainty)
    failed_invariants: List[str] = Field(default_factory=list)
    passed_invariants: List[str] = Field(default_factory=list)
    reread_trace: Optional[ReReadTrace] = None
    evidence_status: VisualEvidenceStatus = VisualEvidenceStatus.DIRECT_VISIBLE
    evidence_note: str = ""
    reasons: List[str] = Field(default_factory=list)


class DocumentAudit(BaseModel):
    """Top-level SatyaPatra verification output for a document."""

    doc_id: str
    schema_type: str = "gst_invoice"
    document_decision: Decision
    document_risk_score: float = Field(..., ge=0.0, le=1.0)
    quality_report: ImageQualityReport
    extracted_fields: Dict[str, Any] = Field(default_factory=dict)
    field_audits: Dict[str, FieldAudit] = Field(default_factory=dict)
    invariant_results: List[InvariantCheckResult] = Field(default_factory=list)
    patram_calls: int = 1
    latency_ms: float = 0.0
    self_corrected_fields: List[str] = Field(default_factory=list)
    summary_reasons: List[str] = Field(default_factory=list)
    raw_primary_response: str = ""
