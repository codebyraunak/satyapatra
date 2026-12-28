#!/usr/bin/env python3
"""Single-command unseen document verifier for judges' independent test documents.

Usage:
  python verify_doc.py --image path/to/unseen_invoice.png --mode live
  python verify_doc.py --image path/to/unseen_invoice.png --mode live --load-in-4bit
  python verify_doc.py --image path/to/unseen_receipt.png --schema cord_receipt --mode vllm
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from satyapatra.conformal import ConformalConfig
from satyapatra.patram_client import HuggingFacePatramBackend, VLLMPatramBackend
from satyapatra.pipeline import PipelineConfig, SatyaPatraPipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SatyaPatra: Verify any unseen document with Patram 1.5 and 3-state routing"
    )
    parser.add_argument("--image", required=True, help="Path to unseen document image (PNG/JPG)")
    parser.add_argument("--schema", choices=["gst_invoice", "cord_receipt"], default="gst_invoice")
    parser.add_argument("--mode", choices=["live", "vllm"], default="live")
    parser.add_argument("--model-id", default="bharatgenai/Patram1.5-7B")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--vllm-url", default="http://localhost:8000/v1")
    parser.add_argument(
        "--preset",
        choices=["M3_invariants", "M4_full_satyapatra", "M4_improved_reread", "M5_evidence_aware"],
        default="M5_evidence_aware",
    )
    parser.add_argument(
        "--calibration",
        default="",
        help="Optional path to conformal_calibration.json produced by run_eval.py",
    )
    parser.add_argument("--json-out", default="", help="Optional path to write full JSON audit")
    args = parser.parse_args()

    img_path = Path(args.image)
    if not img_path.exists():
        raise FileNotFoundError(f"Image not found: {img_path}")

    conformal = ConformalConfig.load(args.calibration) if args.calibration and Path(args.calibration).exists() else ConformalConfig()
    if args.mode == "live":
        backend = HuggingFacePatramBackend(model_id=args.model_id, load_in_4bit=args.load_in_4bit)
    else:
        backend = VLLMPatramBackend(base_url=args.vllm_url, model_id=args.model_id)

    pipeline = SatyaPatraPipeline(
        backend=backend,
        config=PipelineConfig.preset(args.preset, conformal=conformal),
    )
    audit = pipeline.verify_document(image=img_path, doc_id=img_path.stem, schema_type=args.schema)

    print("\n" + "=" * 96)
    print(f"SATYAPATRA AUDIT REPORT | doc={audit.doc_id} | schema={audit.schema_type} | preset={args.preset}")
    print(f"OVERALL DECISION : {audit.document_decision.value}")
    print(f"MAX FIELD RISK   : {audit.document_risk_score:.3f}  |  PATRAM CALLS: {audit.patram_calls}  |  LATENCY: {audit.latency_ms:.0f} ms")
    print(f"IMAGE QUALITY    : {audit.quality_report.quality_score:.2f} (blur={audit.quality_report.blur_score}, skew={audit.quality_report.estimated_skew_deg:+.1f}deg)")
    if audit.quality_report.remediation_applied:
        print(f"AUTO-REMEDIATION : {', '.join(audit.quality_report.remediation_applied)}")
    if audit.self_corrected_fields:
        print(f"SELF-CORRECTED   : {', '.join(audit.self_corrected_fields)}")
    print("-" * 96)
    print(f"{'FIELD':<18} {'STATUS':<22} {'EVIDENCE':<26} {'RISK':>6}  {'VALUE':<20}")
    print("-" * 96)
    for fname, fa in audit.field_audits.items():
        val_str = str(fa.value) if fa.value is not None else "<ABSTAIN>"
        print(f"{fname:<18} {fa.decision.value:<22} {fa.evidence_status.value:<26} {fa.risk_score:>6.3f}  {val_str:<20}")
    print("=" * 96)

    if audit.invariant_results:
        print("\nDETERMINISTIC INVARIANT CHECKS:")
        for inv in audit.invariant_results:
            badge = "PASS" if inv.passed else ("FAIL" if inv.passed is False else "SKIP")
            print(f"  [{badge}] {inv.check_id}: {inv.detail}")

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(audit.model_dump(), f, indent=2, ensure_ascii=False)
        print(f"\nSaved full JSON audit to: {out_p.resolve()}")


if __name__ == "__main__":
    main()
