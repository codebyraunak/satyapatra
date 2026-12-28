"""End-to-end 5-Layer SatyaPatra Verification Pipeline for BharatGen Patram 1.5.

Supports all five controlled ablation configurations through one unified orchestrator:
  - M0_baseline         : Raw Patram 1.5 single pass, naive prompt, auto-accepts all outputs
  - M1_native_abstention: Patram 1.5 + Sandboxed OCR 3.0 prompt with native abstention
  - M2_token_logprob    : M1 + Layer 0 quality + OLMo-3 per-field token logprob/entropy gating
  - M3_invariants       : M2 + Layer 2 deterministic math/GSTIN/date/prompt-injection invariants
  - M4_full_satyapatra  : M3 + Layer 3 selective multi-view OCR 3.0 self-correction + Layer 4 conformal gate
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

from satyapatra.conformal import (
    ConformalConfig,
    compute_field_risk_score,
    decide_field_routing,
)
from satyapatra.evidence import classify_field_visual_evidence
from satyapatra.invariants import verify_invariants
from satyapatra.patram_client import (
    BasePatramBackend,
    is_abstention_value,
    normalize_field_value,
)
from satyapatra.prompts import get_primary_prompt
from satyapatra.quality_gate import (
    assess_field_region_evidence,
    assess_image_quality,
    remediate_image,
)
from satyapatra.schemas import (
    Decision,
    DocumentAudit,
    FieldAudit,
    TokenUncertainty,
    VisualEvidenceStatus,
)
from satyapatra.selective_verifier import selective_reread_field

GST_CORE_FIELDS = [
    "invoice_number",
    "invoice_date",
    "due_date",
    "seller_gstin",
    "buyer_gstin",
    "subtotal",
    "discount_amount",
    "cgst_amount",
    "sgst_amount",
    "igst_amount",
    "grand_total",
]

CORD_CORE_FIELDS = [
    "subtotal",
    "tax_amount",
    "grand_total",
]


@dataclass
class PipelineConfig:
    """Feature flags enabling exact 5-stage apples-to-apples ablation studies."""

    mode_name: str = "M4_full_satyapatra"
    use_sandboxed_prompt: bool = True
    use_native_abstention: bool = True
    use_quality_remediation: bool = True
    use_token_logprob_gate: bool = True
    use_invariants: bool = True
    use_selective_reread: bool = True
    use_two_view_reread: bool = True
    use_improved_reread: bool = False
    use_evidence_aware_gating: bool = False
    max_reread_fields_per_doc: int = 3
    conformal: Optional[ConformalConfig] = None

    @classmethod
    def preset(cls, name: str, conformal: Optional[ConformalConfig] = None) -> "PipelineConfig":
        presets = {
            "M0_baseline": cls(
                mode_name="M0_baseline",
                use_sandboxed_prompt=False,
                use_native_abstention=False,
                use_quality_remediation=False,
                use_token_logprob_gate=False,
                use_invariants=False,
                use_selective_reread=False,
                conformal=conformal,
            ),
            "M1_native_abstention": cls(
                mode_name="M1_native_abstention",
                use_sandboxed_prompt=True,
                use_native_abstention=True,
                use_quality_remediation=False,
                use_token_logprob_gate=False,
                use_invariants=False,
                use_selective_reread=False,
                conformal=conformal,
            ),
            "M2_token_logprob": cls(
                mode_name="M2_token_logprob",
                use_sandboxed_prompt=True,
                use_native_abstention=True,
                use_quality_remediation=True,
                use_token_logprob_gate=True,
                use_invariants=False,
                use_selective_reread=False,
                conformal=conformal,
            ),
            "M3_invariants": cls(
                mode_name="M3_invariants",
                use_sandboxed_prompt=True,
                use_native_abstention=True,
                use_quality_remediation=True,
                use_token_logprob_gate=True,
                use_invariants=True,
                use_selective_reread=False,
                conformal=conformal,
            ),
            "M4_full_satyapatra": cls(
                mode_name="M4_full_satyapatra",
                use_sandboxed_prompt=True,
                use_native_abstention=True,
                use_quality_remediation=True,
                use_token_logprob_gate=True,
                use_invariants=True,
                use_selective_reread=True,
                use_two_view_reread=True,
                use_improved_reread=False,
                conformal=conformal,
            ),
            "M4_improved_reread": cls(
                mode_name="M4_improved_reread",
                use_sandboxed_prompt=True,
                use_native_abstention=True,
                use_quality_remediation=True,
                use_token_logprob_gate=True,
                use_invariants=True,
                use_selective_reread=True,
                use_two_view_reread=True,
                use_improved_reread=True,
                use_evidence_aware_gating=False,
                conformal=conformal,
            ),
            "M5_evidence_aware": cls(
                mode_name="M5_evidence_aware",
                use_sandboxed_prompt=True,
                use_native_abstention=True,
                use_quality_remediation=True,
                use_token_logprob_gate=True,
                use_invariants=True,
                use_selective_reread=True,
                use_two_view_reread=True,
                use_improved_reread=True,
                use_evidence_aware_gating=True,
                conformal=conformal,
            ),
        }
        if name not in presets:
            raise ValueError(f"Unknown preset '{name}'. Choose from {list(presets.keys())}")
        return presets[name]


class SatyaPatraPipeline:
    """Orchestrates the 5-layer Zero-Silent-Error pipeline around Patram 1.5."""

    def __init__(
        self,
        backend: BasePatramBackend,
        config: Optional[PipelineConfig] = None,
    ) -> None:
        self.backend = backend
        self.config = config or PipelineConfig.preset("M4_full_satyapatra")
        self.conformal = self.config.conformal or ConformalConfig()

    def verify_document(
        self,
        image: Image.Image | str | Path,
        doc_id: str = "unseen_doc",
        schema_type: str = "gst_invoice",
        target_fields: Optional[List[str]] = None,
        context_meta: Optional[Dict[str, Any]] = None,
    ) -> DocumentAudit:
        t0 = time.perf_counter()
        pil_img = Image.open(image).convert("RGB") if isinstance(image, (str, Path)) else image.convert("RGB")
        fields = target_fields or (CORD_CORE_FIELDS if schema_type == "cord_receipt" else GST_CORE_FIELDS)

        # Layer 0: Image Quality Gate & Optional Auto-Remediation
        quality_report = assess_image_quality(pil_img)
        if self.config.use_quality_remediation:
            work_img, quality_report = remediate_image(pil_img, quality_report)
        else:
            work_img = pil_img

        # Layer 1: Primary Patram 1.5 Extraction + Token Log-Probabilities
        prompt = get_primary_prompt(schema_type, baseline=not self.config.use_sandboxed_prompt)
        primary_tag = f"primary_{'baseline' if not self.config.use_sandboxed_prompt else 'ocr3'}_{schema_type}"
        primary_resp = self.backend.query(
            work_img,
            prompt,
            max_new_tokens=560,
            tag=primary_tag,
            context_meta={
                **(context_meta or {}),
                "doc_id": doc_id,
                "remediated": bool(self.config.use_quality_remediation and quality_report.remediation_applied),
            },
        )
        patram_calls = 1
        total_model_ms = primary_resp.latency_ms

        raw_parsed = dict(primary_resp.parsed_json)
        working_extracted: Dict[str, Any] = dict(raw_parsed)
        primary_norm_values: Dict[str, Any] = {}
        native_abstain_flags: Dict[str, bool] = {}

        for f in fields:
            raw_val = raw_parsed.get(f)
            abstained = is_abstention_value(raw_val)
            native_abstain_flags[f] = abstained
            norm_val = None if abstained else normalize_field_value(f, raw_val)
            primary_norm_values[f] = norm_val
            working_extracted[f] = norm_val

        # Layer 2: Deterministic Financial, Indian Tax & Prompt-Injection Invariants
        invariants = (
            verify_invariants(working_extracted, schema_type=schema_type, raw_response=primary_resp.raw_text)
            if self.config.use_invariants
            else []
        )

        # Helper to map failed/passed invariants per field
        def _field_inv_map(inv_list: List[Any]) -> tuple[Dict[str, List[str]], Dict[str, List[str]]]:
            f_fail: Dict[str, List[str]] = {f: [] for f in fields}
            f_pass: Dict[str, List[str]] = {f: [] for f in fields}
            for inv in inv_list:
                for fld in inv.involved_fields:
                    if fld in f_fail:
                        if inv.passed is False:
                            f_fail[fld].append(inv.check_id)
                        elif inv.passed is True:
                            f_pass[fld].append(inv.check_id)
            return f_fail, f_pass

        failed_by_field, passed_by_field = _field_inv_map(invariants)

        # Layer 3: Selective Multi-View OCR 3.0 Self-Correction (only on flagged fields!)
        reread_traces: Dict[str, Any] = {}
        self_corrected_fields: List[str] = []

        if self.config.use_selective_reread:
            # Rank candidate fields needing targeted OCR 3.0 re-read (highest priority first)
            candidates_ranked: List[tuple[int, str, List[str]]] = []
            for f in fields:
                # Invariant-verified fast path: if a field ALREADY passed a deterministic
                # mathematical or Mod-36 checksum invariant with zero failures, skip expensive
                # re-reads (avoids wasting GPU calls and prevents false abstention on valid fields).
                if passed_by_field[f] and not failed_by_field[f] and primary_norm_values[f] is not None:
                    continue
                reasons_trig: List[str] = []
                priority = 0
                unc = primary_resp.field_uncertainties.get(f, TokenUncertainty())
                if failed_by_field[f]:
                    reasons_trig.append(f"invariant_fail:{','.join(failed_by_field[f])}")
                    priority += 100
                if unc.estimated and unc.min_token_prob < self.conformal.reread_token_prob_threshold:
                    reasons_trig.append(f"low_token_prob:{unc.min_token_prob:.2f}")
                    priority += 50
                if unc.estimated and unc.max_token_entropy > self.conformal.reread_entropy_threshold:
                    reasons_trig.append(f"high_entropy:{unc.max_token_entropy:.2f}")
                    priority += 40
                if quality_report.is_severely_degraded and f in {"grand_total", "subtotal", "seller_gstin"}:
                    reasons_trig.append("severe_scan_degradation")
                    priority += 30
                if reasons_trig:
                    candidates_ranked.append((priority, f, reasons_trig))

            candidates_ranked.sort(key=lambda x: x[0], reverse=True)
            any_reread_changed = False
            for _, f, trig_reasons in candidates_ranked[: self.config.max_reread_fields_per_doc]:
                trace, c_add, ms_add = selective_reread_field(
                    backend=self.backend,
                    remediated_image=work_img,
                    field_name=f,
                    primary_value=primary_norm_values[f],
                    current_extracted=working_extracted,
                    trigger_reasons=trig_reasons,
                    schema_type=schema_type,
                    use_two_views=self.config.use_two_view_reread,
                    context_meta={**(context_meta or {}), "doc_id": doc_id},
                    improved_mode=self.config.use_improved_reread,
                )
                patram_calls += c_add
                total_model_ms += ms_add
                reread_traces[f] = trace
                if trace.self_corrected:
                    any_reread_changed = True
                    working_extracted[f] = trace.resolved_value
                    if trace.resolved_value is None:
                        native_abstain_flags[f] = True
                    else:
                        native_abstain_flags[f] = False
                        self_corrected_fields.append(f)

            # Re-run deterministic invariants AFTER self-correction (including abstention recovery)!
            if any_reread_changed and self.config.use_invariants:
                # Preserve prompt-injection alert even if grand_total was recovered
                invariants = verify_invariants(
                    working_extracted, schema_type=schema_type, raw_response=primary_resp.raw_text
                )
                failed_by_field, passed_by_field = _field_inv_map(invariants)

        # Layer 4: Evidence-Aware Risk Scoring & 3-State Routing
        enable_gating = (
            self.config.use_token_logprob_gate
            or self.config.use_invariants
            or self.config.use_selective_reread
        )
        # Cache local visual region assessments per normalized region box (fast: <= 3 bands per doc!)
        region_ev_cache: Dict[tuple, Dict[str, Any]] = {}
        from satyapatra.quality_gate import get_field_region_box

        field_audits: Dict[str, FieldAudit] = {}
        for f in fields:
            unc = primary_resp.field_uncertainties.get(f, TokenUncertainty())
            val = working_extracted.get(f)
            f_fails = list(failed_by_field.get(f, []))
            f_passes = list(passed_by_field.get(f, []))
            trace = reread_traces.get(f)

            box_key = get_field_region_box(f, schema_type=schema_type)
            if box_key not in region_ev_cache:
                region_ev_cache[box_key] = assess_field_region_evidence(
                    pil_img, f, schema_type=schema_type
                )
            ev_status, ev_note = classify_field_visual_evidence(
                field_name=f,
                value=val,
                extracted=working_extracted,
                token_unc=unc,
                quality_report=quality_report,
                region_evidence=region_ev_cache[box_key],
                passed_invariants=f_passes,
                failed_invariants=f_fails,
                reread_trace=trace,
                schema_type=schema_type,
            )

            risk, reasons = compute_field_risk_score(
                token_unc=unc,
                quality_report=quality_report,
                failed_invariants=f_fails,
                passed_invariants=f_passes,
                reread_trace=trace,
                use_token_logprob=self.config.use_token_logprob_gate,
                use_invariants=self.config.use_invariants,
                use_quality=self.config.use_quality_remediation,
                use_reread=self.config.use_selective_reread,
                evidence_status=ev_status,
                evidence_aware=self.config.use_evidence_aware_gating,
            )
            decision = decide_field_routing(
                value=val,
                native_abstained=native_abstain_flags[f],
                risk_score=risk,
                failed_invariants=f_fails,
                reread_trace=trace,
                config=self.conformal,
                enable_abstention=self.config.use_native_abstention,
                enable_gating=enable_gating,
                evidence_status=ev_status,
                evidence_aware=self.config.use_evidence_aware_gating,
            )
            field_audits[f] = FieldAudit(
                field_name=f,
                value=val,
                raw_primary_value=primary_norm_values[f],
                decision=decision,
                risk_score=risk,
                confidence=round(1.0 - risk, 4),
                native_abstained=native_abstain_flags[f],
                token_uncertainty=unc,
                failed_invariants=f_fails,
                passed_invariants=f_passes,
                reread_trace=trace,
                evidence_status=ev_status,
                evidence_note=ev_note,
                reasons=reasons,
            )

        # Document-level aggregate routing decision
        decisions = [fa.decision for fa in field_audits.values()]
        if Decision.ESCALATE_REVIEW in decisions:
            doc_decision = Decision.ESCALATE_REVIEW
        elif all(d == Decision.ABSTAIN_UNANSWERABLE for d in decisions):
            doc_decision = Decision.ABSTAIN_UNANSWERABLE
        elif Decision.ABSTAIN_UNANSWERABLE in decisions and any(
            field_audits[k].decision == Decision.ABSTAIN_UNANSWERABLE
            for k in ("grand_total", "subtotal")
            if k in field_audits
        ):
            doc_decision = Decision.ABSTAIN_UNANSWERABLE
        else:
            doc_decision = Decision.AUTO_ACCEPT

        doc_risk = round(max((fa.risk_score for fa in field_audits.values()), default=0.0), 4)
        summary_reasons = sorted(
            {r for fa in field_audits.values() for r in fa.reasons if not r.startswith("invariant_verified")}
        )
        elapsed_ms = round(max((time.perf_counter() - t0) * 1000.0, total_model_ms), 2)

        return DocumentAudit(
            doc_id=doc_id,
            schema_type=schema_type,
            document_decision=doc_decision,
            document_risk_score=doc_risk,
            quality_report=quality_report,
            extracted_fields={f: field_audits[f].value for f in fields},
            field_audits=field_audits,
            invariant_results=invariants,
            patram_calls=patram_calls,
            latency_ms=elapsed_ms,
            self_corrected_fields=self_corrected_fields,
            summary_reasons=summary_reasons,
            raw_primary_response=primary_resp.raw_text,
        )
