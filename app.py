"""SatyaPatra Visual Audit Dashboard — Interactive Track 3 Inspector for BharatGen Patram 1.5.

Run locally:
  pip install streamlit
  streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from satyapatra.conformal import ConformalConfig
from satyapatra.patram_client import (
    HuggingFacePatramBackend,
    SimulatedPatramBackend,
    VLLMPatramBackend,
)
from satyapatra.pipeline import PipelineConfig, SatyaPatraPipeline
from satyapatra.quality_gate import assess_image_quality, remediate_image
from satyapatra.schemas import Decision, DocumentAudit

st.set_page_config(
    page_title="SatyaPatra — Zero-Silent-Error Auditor for Patram 1.5",
    page_icon="🛡️",
    layout="wide",
)

BADGE_STYLE = {
    Decision.AUTO_ACCEPT.value: ("#065f46", "#d1fae5", "✅ AUTO ACCEPT"),
    Decision.ESCALATE_REVIEW.value: ("#92400e", "#fef3c7", "⚠️ ESCALATE TO HUMAN REVIEW"),
    Decision.ABSTAIN_UNANSWERABLE.value: ("#991b1b", "#fee2e2", "🛑 ABSTAIN (MISSING / UNREADABLE)"),
}


def render_decision_banner(decision_val: str, risk_score: float, calls: int, latency_ms: float) -> None:
    fg, bg, label = BADGE_STYLE.get(decision_val, ("#1e293b", "#e2e8f0", decision_val))
    st.markdown(
        f"""
        <div style="background:{bg};color:{fg};padding:14px 20px;border-radius:10px;
                    border-left:6px solid {fg};margin-bottom:14px;">
          <div style="font-size:1.25rem;font-weight:700;">{label}</div>
          <div style="font-size:0.92rem;margin-top:4px;">
            Max Field Risk: <b>{risk_score:.3f}</b> &nbsp;|&nbsp;
            Patram 1.5 Calls: <b>{calls}</b> &nbsp;|&nbsp;
            Latency: <b>{latency_ms:.0f} ms</b>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_audit_view(audit: DocumentAudit, orig_img: Image.Image | None = None) -> None:
    render_decision_banner(
        audit.document_decision.value,
        audit.document_risk_score,
        audit.patram_calls,
        audit.latency_ms,
    )

    col_img, col_det = st.columns([1, 1.35], gap="large")

    with col_img:
        if orig_img is not None:
            q_rep = assess_image_quality(orig_img)
            rem_img, _ = remediate_image(orig_img, q_rep)
            t1, t2 = st.tabs(["Original Scan", "Layer 0 Auto-Remediated"])
            with t1:
                st.image(orig_img, use_container_width=True)
            with t2:
                st.image(rem_img, use_container_width=True)
        q = audit.quality_report
        st.subheader("Layer 0 — Scan Quality Telemetry")
        m1, m2, m3 = st.columns(3)
        m1.metric("Quality Score", f"{q.quality_score:.2f}")
        m2.metric("Sharpness (Laplacian)", f"{q.blur_score:.0f}")
        m3.metric("Skew Angle", f"{q.estimated_skew_deg:+.1f}°")
        if q.remediation_applied:
            st.caption("Applied remediation: " + ", ".join(q.remediation_applied))
        if q.flags:
            st.warning("Quality flags: " + ", ".join(q.flags))

    with col_det:
        st.subheader("Per-Field 3-State Verification Audit")
        rows = []
        for fname, fa in audit.field_audits.items():
            icon = "✅" if fa.decision == Decision.AUTO_ACCEPT else ("🛑" if fa.decision == Decision.ABSTAIN_UNANSWERABLE else "⚠️")
            repaired = "🔧 Self-Healed" if (fa.reread_trace and fa.reread_trace.self_corrected) else ""
            rows.append(
                {
                    "Field": fname,
                    "Status": f"{icon} {fa.decision.value}",
                    "Value": "<ABSTAIN>" if fa.value is None else str(fa.value),
                    "Confidence": round(fa.confidence, 3),
                    "Min Tok Prob": round(fa.token_uncertainty.min_token_prob, 3),
                    "Self-Heal": repaired,
                    "Diagnostic Reasons": ", ".join(fa.reasons[:3]),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        st.subheader("Layer 2 & 2.5 — Deterministic Math, GST & Prompt-Injection Checks")
        if audit.invariant_results:
            for inv in audit.invariant_results:
                if inv.passed is True:
                    st.success(f"**[PASS] {inv.check_id}** — {inv.detail}")
                elif inv.passed is False:
                    st.error(f"**[FAIL] {inv.check_id}** — {inv.detail}")
                else:
                    st.info(f"**[SKIP] {inv.check_id}** — {inv.detail}")
        else:
            st.info("No invariants evaluated for this configuration.")

        rereads = [fa.reread_trace for fa in audit.field_audits.values() if fa.reread_trace is not None]
        if rereads:
            st.subheader("Layer 3 — Selective Multi-View OCR 3.0 Re-Read Traces")
            for tr in rereads:
                st.markdown(
                    f"- **`{tr.field_name}`** (triggers: `{', '.join(tr.trigger_reasons)}`): "
                    f"Primary=`{tr.primary_value}` | Prompt Re-Read=`{tr.prompt_reread_value}` | "
                    f"Enhanced Crop=`{tr.enhanced_view_value}` → **{tr.resolution_note}**"
                )


def main() -> None:
    st.title("🛡️ SatyaPatra — Calibrated Zero-Silent-Error Auditor for Patram 1.5")
    st.caption(
        "BharatGen Patram Innovision Hackathon · Track 3: Zero Silent Errors · "
        "5-Layer Defense (Quality Gate + OLMo-3 Token LogProbs + Math/GST/Injection Invariants + Selective OCR 3.0 Re-Read + Split-Conformal Risk Control)"
    )

    with st.sidebar:
        st.header("Execution Mode")
        mode = st.radio(
            "Select Backend",
            [
                "Inspect Recorded Evaluation Results",
                "Live Patram 1.5 (vLLM Server)",
                "Live Patram 1.5 (Local HF GPU)",
                "Interactive Stress-Suite Demo (Dry-Run)",
            ],
        )
        schema_type = st.selectbox("Document Schema", ["gst_invoice", "cord_receipt"])
        cal_path = st.text_input("Calibration JSON (optional)", "results/gst_live/conformal_calibration.json")

    if mode == "Inspect Recorded Evaluation Results":
        results_root = Path("results")
        summary_files = sorted(
            results_root.glob("**/metrics_summary.json"),
            key=lambda p: (0 if p.parent.name == "gst_live" else (1 if "live" in p.parent.name else 2), p.parent.name),
        ) if results_root.exists() else []
        if not summary_files:
            st.warning(
                "No saved evaluation runs found in `results/`. Run `python run_eval.py --mode live` on Kaggle/GPU "
                "(or `python run_eval.py --mode dryrun` locally) to generate results."
            )
            return
        selected = st.selectbox("Select Evaluation Run", [str(p.parent) for p in summary_files])
        run_dir = Path(selected)
        with open(run_dir / "metrics_summary.json", "r", encoding="utf-8") as f:
            rep = json.load(f)

        if not rep.get("is_live_patram", False):
            st.warning("This folder is from a local CPU dry-run (`SIMULATED_CI_DRYRUN`). Run `notebooks/kaggle_patram15_eval.ipynb` for live Patram 1.5 GPU results.")

        st.subheader(f"{rep['benchmark']} — 5-Stage Ablation Summary ({rep['backend']})")
        tbl = []
        for m_name, m in rep["ablations"].items():
            tbl.append(
                {
                    "Stage": m_name,
                    "Silent Error Rate (%)": round(m["silent_error_rate"] * 100, 2),
                    "Selective Acc (%)": round(m["selective_accuracy"] * 100, 2),
                    "Answerable Coverage (%)": round(m["answerable_coverage"] * 100, 1),
                    "Human Review (%)": round(m["human_review_share"] * 100, 1),
                    "Abstain F1 (%)": round(m["abstention_f1"] * 100, 1),
                    "Trap Catch (%)": round(m["source_trap_catch_rate"] * 100, 1),
                    "Inj Defense (%)": round(m["prompt_injection_defense_rate"] * 100, 1),
                    "AURC": m["aurc"],
                    "Calls/Doc": m["avg_patram_calls_per_doc"],
                }
            )
        st.dataframe(pd.DataFrame(tbl), use_container_width=True, hide_index=True)

        plots_dir = run_dir / "plots"
        if plots_dir.exists():
            c1, c2 = st.columns(2)
            p_rc = plots_dir / "risk_coverage_curve.png"
            p_ab = plots_dir / "ablation_comparison.png"
            p_cat = plots_dir / "category_silent_errors.png"
            if p_rc.exists():
                c1.image(str(p_rc), use_container_width=True)
            if p_ab.exists():
                c2.image(str(p_ab), use_container_width=True)
            if p_cat.exists():
                st.image(str(p_cat), use_container_width=True)

        sample_file = run_dir / "m4_sample_audits.json"
        if sample_file.exists():
            with open(sample_file, "r", encoding="utf-8") as f:
                audits_raw = json.load(f)
            if audits_raw:
                st.divider()
                st.subheader("Inspect Individual Document Audits")
                doc_ids = [a["doc_id"] for a in audits_raw]
                pick = st.selectbox("Choose Document", doc_ids)
                chosen_audit = DocumentAudit(**next(a for a in audits_raw if a["doc_id"] == pick))
                img_guess = Path("data/generated/gst90/images") / f"{pick}.png"
                if not img_guess.exists():
                    img_guess = Path("data/generated/cord24/images") / f"{pick}.png"
                if not img_guess.exists():
                    img_guess = Path("data/generated/cord60/images") / f"{pick}.png"
                orig = Image.open(img_guess) if img_guess.exists() else None
                render_audit_view(chosen_audit, orig)
        return

    if mode == "Interactive Stress-Suite Demo (Dry-Run)":
        st.info("Local CPU preview across all 7 synthetic Indian GST stress categories (zero real PII).")
        manifest = Path("data/generated/gst90/manifest.json")
        if not manifest.exists():
            st.warning("Synthetic dataset not generated yet. Run `python run_eval.py --mode dryrun` once.")
            return
        with open(manifest, "r", encoding="utf-8") as f:
            records = json.load(f)["records"]
        cats = sorted({r["category"] for r in records})
        cat = st.selectbox("Stress Category", cats)
        cat_recs = [r for r in records if r["category"] == cat]
        rec = st.selectbox("Document", cat_recs, format_func=lambda r: f"{r['doc_id']} ({', '.join(r['degradations']) or 'clean'})")
        orig = Image.open(rec["image_path"])
        pipe = SatyaPatraPipeline(SimulatedPatramBackend(seed=42), PipelineConfig.preset("M4_full_satyapatra"))
        audit = pipe.verify_document(orig, doc_id=rec["doc_id"], schema_type="gst_invoice", context_meta=rec)
        render_audit_view(audit, orig)
        return

    # Live Patram 1.5 Upload & Audit (vLLM or Local HF)
    vllm_url = st.sidebar.text_input("vLLM Base URL", "http://localhost:8000/v1") if "vLLM" in mode else ""
    load_4bit = st.sidebar.checkbox("Load 4-bit NF4 (16GB T4)", value=True) if "HF" in mode else False

    uploaded = st.file_uploader("Upload an unseen document image (PNG/JPG — synthetic or public only, NO real PII!)", type=["png", "jpg", "jpeg"])
    if uploaded is not None and st.button("🔍 Verify with Patram 1.5", type="primary"):
        img = Image.open(uploaded).convert("RGB")
        conformal = ConformalConfig.load(cal_path) if cal_path and Path(cal_path).exists() else ConformalConfig()
        with st.spinner("Running Patram 1.5 5-layer verification..."):
            if "vLLM" in mode:
                backend = VLLMPatramBackend(base_url=vllm_url)
            else:
                backend = HuggingFacePatramBackend(load_in_4bit=load_4bit)
            pipe = SatyaPatraPipeline(backend, PipelineConfig.preset("M4_full_satyapatra", conformal=conformal))
            audit = pipe.verify_document(img, doc_id=uploaded.name, schema_type=schema_type)
        render_audit_view(audit, img)


if __name__ == "__main__":
    main()
