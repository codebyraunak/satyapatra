"""SatyaPatra Visual Audit Dashboard — Interactive Track 3 Inspector for BharatGen Patram 1.5.

Run locally:
  pip install streamlit
  streamlit run app.py
"""

from __future__ import annotations

import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

from satyapatra.conformal import ConformalConfig
from satyapatra.patram_client import (
    HuggingFacePatramBackend,
    SimulatedPatramBackend,
    VLLMPatramBackend,
)
from satyapatra.pipeline import PipelineConfig, SatyaPatraPipeline
from satyapatra.quality_gate import assess_image_quality, remediate_image
from satyapatra.schemas import Decision, DocumentAudit

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB safety limit
MIN_IMAGE_DIM = 32

BADGE_STYLE = {
    Decision.AUTO_ACCEPT.value: ("#065f46", "#d1fae5", "✅ AUTO ACCEPT"),
    Decision.ESCALATE_REVIEW.value: ("#92400e", "#fef3c7", "⚠️ ESCALATE TO HUMAN REVIEW"),
    Decision.ABSTAIN_UNANSWERABLE.value: ("#991b1b", "#fee2e2", "🛑 ABSTAIN (MISSING / UNREADABLE)"),
}

DECISION_EXPLANATIONS = {
    Decision.AUTO_ACCEPT.value: (
        "Direct visual support + passed deterministic checks + calibrated risk <= tau. "
        "Safe for automated downstream ingestion."
    ),
    Decision.ESCALATE_REVIEW.value: (
        "Invariant violation, low visual certainty, arithmetic-only inference without visual proof, "
        "prompt injection, view disagreement, or uncalibrated regime. Sent to human auditor."
    ),
    Decision.ABSTAIN_UNANSWERABLE.value: (
        "Field is physically missing, smudged, or illegible on the scan. Explicitly withheld "
        "rather than hallucinated."
    ),
}

EVIDENCE_BADGE = {
    "DIRECT_VISIBLE": "🟢 DIRECT_VISIBLE",
    "PARTIAL_VISIBLE": "🟡 PARTIAL_VISIBLE",
    "UNREADABLE": "🔴 UNREADABLE",
    "INFERRED_FROM_OTHER_FIELDS": "🟠 INFERRED_FROM_OTHER_FIELDS",
    "ARITHMETIC_ONLY_UNVERIFIED": "🟣 ARITHMETIC_ONLY_UNVERIFIED",
}


def load_uploaded_image(raw_bytes: bytes, filename: str = "upload.png") -> Tuple[Optional[Image.Image], Optional[str]]:
    """Validate and decode uploaded image bytes safely without crashing the UI."""
    if not raw_bytes:
        return None, f"Uploaded file '{filename}' is empty."
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        mb = len(raw_bytes) / (1024 * 1024)
        return None, f"Uploaded file '{filename}' is too large ({mb:.1f} MB > 25 MB limit)."
    try:
        img = Image.open(io.BytesIO(raw_bytes))
        img.load()
        rgb = img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return None, f"Could not decode '{filename}' as a valid PNG/JPG image: {exc}"
    if rgb.width < MIN_IMAGE_DIM or rgb.height < MIN_IMAGE_DIM:
        return None, f"Image '{filename}' is too small ({rgb.width}x{rgb.height}px; minimum {MIN_IMAGE_DIM}x{MIN_IMAGE_DIM}px)."
    return rgb, None


def load_calibration_safe(cal_path: str) -> Tuple[ConformalConfig, Optional[str]]:
    """Load calibration JSON safely, returning an explicit diagnostic warning on missing/corrupt files."""
    if not cal_path or not cal_path.strip():
        return ConformalConfig(), "No calibration JSON specified — using default uncalibrated risk threshold."
    p = Path(cal_path.strip())
    if not p.exists():
        return ConformalConfig(), f"Calibration file not found at '{p}' — using default uncalibrated threshold."
    try:
        cfg = ConformalConfig.load(p)
        return cfg, None
    except Exception as exc:
        return ConformalConfig(), f"Failed to parse calibration JSON '{p}' ({exc}) — falling back to default config."


def format_backend_error(exc: Exception, mode_label: str) -> str:
    """Convert raw backend/CUDA/auth/network exceptions into clear, actionable guidance."""
    msg = str(exc)
    low = msg.lower()
    if "401" in low or "403" in low or "gated" in low or "token" in low or "unauthorized" in low:
        return (
            "Hugging Face authentication failed for gated model `bharatgenai/Patram1.5-7B`. "
            "Accept model terms on Hugging Face and set `HF_TOKEN` in your environment before retrying."
        )
    if "connection" in low or "refused" in low or "timed out" in low or "timeout" in low:
        return (
            f"Could not reach the {mode_label} endpoint ({msg}). "
            "Verify your server is running (`vllm serve bharatgenai/Patram1.5-7B --trust-remote-code`) "
            "and check the Base URL in the sidebar."
        )
    if "out of memory" in low or "cuda" in low or "oom" in low:
        return (
            f"GPU memory error while running Patram 1.5 ({msg}). "
            "Enable `Load 4-bit NF4` in the sidebar, use a 20GB+ GPU / vLLM server, or switch to Recorded Evaluation Results."
        )
    if "no module named" in low or isinstance(exc, ImportError):
        return (
            f"Missing optional GPU/inference dependency ({msg}). "
            "Install `requirements-gpu.txt` for live inference, or inspect Recorded Evaluation Results on CPU."
        )
    return f"Inference error in {mode_label}: {msg}"


def build_audit_export_json(
    audit: DocumentAudit,
    execution_mode: str,
    calibration_info: Optional[Dict[str, Any]] = None,
) -> str:
    """Serialize a DocumentAudit with explicit live-vs-replay provenance and calibration metadata."""
    payload = {
        "satyapatra_export_version": "2.0",
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "execution_provenance": execution_mode,
        "calibration_metadata": calibration_info or {},
        "audit": audit.model_dump(mode="json"),
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


@st.cache_resource(show_spinner="Loading BharatGen Patram 1.5 weights (cached across runs)...")
def get_cached_hf_backend(model_id: str, load_in_4bit: bool) -> HuggingFacePatramBackend:
    """Cache the 7.8B Hugging Face Patram 1.5 model across Streamlit reruns to prevent OOM/reloads."""
    return HuggingFacePatramBackend(model_id=model_id, load_in_4bit=load_in_4bit)


def render_provenance_strip(execution_mode: str, detail: str) -> None:
    if execution_mode == "LIVE_INFERENCE":
        st.success(f"**Execution Source: LIVE PATRAM 1.5 INFERENCE** — {detail}")
    elif execution_mode == "RECORDED_LIVE_REPLAY":
        st.info(f"**Execution Source: RECORDED LIVE PATRAM 1.5 RESULTS (OFFLINE INSPECTION)** — {detail}")
    else:
        st.warning(f"**Execution Source: SIMULATED CPU DRY-RUN (NOT LIVE PATRAM 1.5)** — {detail}")


def render_three_state_guide() -> None:
    with st.expander("How to Read SatyaPatra's 3-State Routing & Visual Evidence Labels", expanded=False):
        c1, c2, c3 = st.columns(3)
        c1.markdown(f"**✅ AUTO_ACCEPT**\n\n{DECISION_EXPLANATIONS[Decision.AUTO_ACCEPT.value]}")
        c2.markdown(f"**⚠️ ESCALATE_REVIEW**\n\n{DECISION_EXPLANATIONS[Decision.ESCALATE_REVIEW.value]}")
        c3.markdown(f"**🛑 ABSTAIN_UNANSWERABLE**\n\n{DECISION_EXPLANATIONS[Decision.ABSTAIN_UNANSWERABLE.value]}")
        st.caption(
            "Visual Evidence States: `DIRECT_VISIBLE` (crisp direct reading), `PARTIAL_VISIBLE` (moderate blur/uncertainty), "
            "`UNREADABLE` (missing/obscured), `INFERRED_FROM_OTHER_FIELDS` (algebraically derived with >1-bit token uncertainty), "
            "`ARITHMETIC_ONLY_UNVERIFIED` (math closes despite local visual occlusion/missing logits — never auto-accepted in M5)."
        )


def render_calibration_panel(cal_cfg: Optional[ConformalConfig]) -> None:
    if cal_cfg is None:
        return
    status = cal_cfg.calibration_status
    formal_tag = "YES" if getattr(cal_cfg, "has_formal_guarantee", False) else "NO (empirical screening)"
    msg = (
        f"**Threshold Selection:** `{cal_cfg.calibration_method}` | Status: **`{status}`** | "
        f"Formal Guarantee: **`{formal_tag}`** | "
        f"$\\hat{{\\tau}}={cal_cfg.accept_risk_threshold:.2f}$ | Target $\\alpha={cal_cfg.target_alpha*100:.1f}\\%$ | "
        f"$n={cal_cfg.calibration_n}$ fields ({cal_cfg.calibration_docs} docs) | "
        f"Bonferroni Field UCB: `{cal_cfg.calibration_ucb_ser*100:.2f}%`"
        + (f" | Bonferroni Doc UCB: `{cal_cfg.doc_level_ucb_ser*100:.2f}%`" if cal_cfg.doc_level_ucb_ser is not None else "")
    )
    if status == "CALIBRATED" and cal_cfg.target_met:
        st.info(msg)
    elif status in ("INSUFFICIENT_DATA", "TARGET_UNATTAINABLE"):
        st.error(msg + (f" — {cal_cfg.diagnostic_note}" if cal_cfg.diagnostic_note else ""))
    else:
        st.warning(msg + (f" — {cal_cfg.diagnostic_note}" if cal_cfg.diagnostic_note else ""))


def render_decision_banner(decision_val: str, risk_score: float, calls: int, latency_ms: float) -> None:
    fg, bg, label = BADGE_STYLE.get(decision_val, ("#1e293b", "#e2e8f0", decision_val))
    explanation = DECISION_EXPLANATIONS.get(decision_val, "")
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
          <div style="font-size:0.84rem;margin-top:6px;opacity:0.92;">{explanation}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_audit_view(
    audit: DocumentAudit,
    orig_img: Image.Image | None = None,
    execution_mode: str = "RECORDED_LIVE_REPLAY",
    calibration_info: Optional[Dict[str, Any]] = None,
) -> None:
    render_decision_banner(
        audit.document_decision.value,
        audit.document_risk_score,
        audit.patram_calls,
        audit.latency_ms,
    )

    export_json = build_audit_export_json(
        audit, execution_mode=execution_mode, calibration_info=calibration_info
    )
    st.download_button(
        label="⬇️ Download JSON Audit Report",
        data=export_json,
        file_name=f"satyapatra_audit_{audit.doc_id}.json",
        mime="application/json",
        key=f"dl_{execution_mode}_{audit.doc_id}",
    )

    col_img, col_det = st.columns([1, 1.45], gap="large")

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
        st.subheader("Per-Field 3-State Verification & Visual Evidence Audit")
        rows = []
        for fname, fa in audit.field_audits.items():
            icon = (
                "✅"
                if fa.decision == Decision.AUTO_ACCEPT
                else ("🛑" if fa.decision == Decision.ABSTAIN_UNANSWERABLE else "⚠️")
            )
            repaired = "🔧 Self-Healed" if (fa.reread_trace and fa.reread_trace.self_corrected) else ""
            ev_val = fa.evidence_status.value if hasattr(fa, "evidence_status") else "DIRECT_VISIBLE"
            rows.append(
                {
                    "Field": fname,
                    "Decision": f"{icon} {fa.decision.value}",
                    "Value": "<ABSTAIN>" if fa.value is None else str(fa.value),
                    "Visual Evidence": EVIDENCE_BADGE.get(ev_val, ev_val),
                    "Risk": round(fa.risk_score, 3),
                    "Min Tok Prob": round(fa.token_uncertainty.min_token_prob, 3) if fa.token_uncertainty.estimated else "n/a",
                    "Max Entropy": round(fa.token_uncertainty.max_token_entropy, 2) if fa.token_uncertainty.estimated else "n/a",
                    "Self-Heal": repaired,
                    "Diagnostic Reasons": ", ".join(fa.reasons[:3]),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        with st.expander("Inspect Detailed Field-Level Evidence & Reasoning", expanded=False):
            for fname, fa in audit.field_audits.items():
                ev_val = fa.evidence_status.value if hasattr(fa, "evidence_status") else "DIRECT_VISIBLE"
                ev_note = getattr(fa, "evidence_note", "") or "Legacy recorded audit (predates evidence_note field)."
                st.markdown(
                    f"- **`{fname}`** → `{fa.decision.value}` | value=`{fa.value}` (primary=`{fa.raw_primary_value}`) | "
                    f"evidence=`{ev_val}` ({ev_note}) | risk=`{fa.risk_score:.4f}` | "
                    f"passed=`{fa.passed_invariants}` | failed=`{fa.failed_invariants}`"
                )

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
    st.set_page_config(
        page_title="SatyaPatra — Zero-Silent-Error Auditor for Patram 1.5",
        page_icon="🛡️",
        layout="wide",
    )
    st.title("🛡️ SatyaPatra — Calibrated Zero-Silent-Error Auditor for Patram 1.5")
    st.caption(
        "BharatGen Patram Innovision Hackathon · Track 3: Zero Silent Errors · "
        "5-Layer Defense (Quality Gate + OLMo-3 Token LogProbs + Math/GST/Injection Invariants + "
        "Evidence-Aware Verification + Selective OCR 3.0 Re-Read + Clopper-Pearson Risk Control)"
    )
    render_three_state_guide()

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
        preset_name = st.selectbox(
            "Pipeline Preset (Live / Dry-Run)",
            ["M5_evidence_aware", "M4_improved_reread", "M4_full_satyapatra", "M3_invariants"],
            index=0,
        )
        cal_path = st.text_input(
            "Calibration JSON (optional)",
            "results/phase3_evidence_eval/gst_cp/conformal_calibration.json",
        )

    if mode == "Inspect Recorded Evaluation Results":
        results_root = Path("results")
        summary_files = (
            sorted(
                results_root.glob("**/metrics_summary.json"),
                key=lambda p: (
                    0 if p.parent.name == "gst_live" else (1 if "live" in p.parent.name else 2),
                    str(p.parent),
                ),
            )
            if results_root.exists()
            else []
        )
        if not summary_files:
            st.warning(
                "No saved evaluation runs found in `results/`. Run `python run_eval.py --mode live` on Kaggle/GPU "
                "(or `python run_eval.py --mode replay --dataset gst` locally) to generate results."
            )
            return

        selected = st.selectbox("Select Evaluation Run", [str(p.parent) for p in summary_files])
        run_dir = Path(selected)
        try:
            with open(run_dir / "metrics_summary.json", "r", encoding="utf-8") as f:
                rep = json.load(f)
        except Exception as exc:
            st.error(f"Could not read metrics summary in `{run_dir}`: {exc}")
            return

        is_live = bool(rep.get("is_live_patram", False))
        exec_prov = "RECORDED_LIVE_REPLAY" if is_live else "SIMULATED_DRYRUN"
        render_provenance_strip(
            exec_prov,
            f"Run folder `{run_dir}` | Backend `{rep.get('backend', 'unknown')}` | "
            f"Calib docs: {rep.get('calib_docs', '?')} | Test docs: {rep.get('test_docs', '?')}",
        )

        cal_file = run_dir / "conformal_calibration.json"
        cal_cfg: Optional[ConformalConfig] = None
        if cal_file.exists():
            cal_cfg, cal_err = load_calibration_safe(str(cal_file))
            if cal_err:
                st.warning(cal_err)
            else:
                render_calibration_panel(cal_cfg)

        st.subheader(f"{rep['benchmark']} — Ablation Summary ({rep['backend']})")
        tbl = []
        for m_name, m in rep["ablations"].items():
            ci_ser = (m.get("confidence_intervals_95") or {}).get("silent_error_rate")
            ci_str = f"[{ci_ser['low']*100:.1f}, {ci_ser['high']*100:.1f}]%" if ci_ser else "—"
            tbl.append(
                {
                    "Stage": m_name,
                    "Calib Status": m.get("calibration_status", "LEGACY"),
                    "Silent Error Rate (%)": round(m["silent_error_rate"] * 100, 2),
                    "SER 95% CI": ci_str,
                    "Selective Acc (%)": round(m["selective_accuracy"] * 100, 2),
                    "Answerable Coverage (%)": round(m["answerable_coverage"] * 100, 1),
                    "Human Review (%)": round(m["human_review_share"] * 100, 1),
                    "Abstain F1 (%)": round(m["abstention_f1"] * 100, 1),
                    "AURC": m["aurc"],
                    "Calls/Doc": m["avg_patram_calls_per_doc"],
                    "Verified Corr": m.get("self_correction_recovered", 0),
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
            try:
                with open(sample_file, "r", encoding="utf-8") as f:
                    audits_raw = json.load(f)
            except Exception as exc:
                st.error(f"Could not parse sample audits file `{sample_file}`: {exc}")
                return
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
                render_audit_view(
                    chosen_audit,
                    orig,
                    execution_mode=exec_prov,
                    calibration_info=cal_cfg.__dict__ if cal_cfg else None,
                )
        return

    if mode == "Interactive Stress-Suite Demo (Dry-Run)":
        render_provenance_strip(
            "SIMULATED_DRYRUN",
            "Local CPU preview across 7 synthetic Indian GST stress categories (zero real PII; not live Patram 1.5).",
        )
        manifest = Path("data/generated/gst90/manifest.json")
        if not manifest.exists():
            st.warning("Synthetic dataset not generated yet. Run `python run_eval.py --mode replay --dataset gst` once.")
            return
        with open(manifest, "r", encoding="utf-8") as f:
            records = json.load(f)["records"]
        cats = sorted({r["category"] for r in records})
        cat = st.selectbox("Stress Category", cats)
        cat_recs = [r for r in records if r["category"] == cat]
        rec = st.selectbox(
            "Document",
            cat_recs,
            format_func=lambda r: f"{r['doc_id']} ({', '.join(r['degradations']) or 'clean'})",
        )
        try:
            orig = Image.open(rec["image_path"])
        except Exception as exc:
            st.error(f"Could not open synthetic image `{rec['image_path']}`: {exc}")
            return
        pipe = SatyaPatraPipeline(SimulatedPatramBackend(seed=42), PipelineConfig.preset(preset_name))
        audit = pipe.verify_document(orig, doc_id=rec["doc_id"], schema_type="gst_invoice", context_meta=rec)
        render_audit_view(audit, orig, execution_mode="SIMULATED_DRYRUN")
        return

    # Live Patram 1.5 Upload & Audit (vLLM or Local HF)
    render_provenance_strip(
        "LIVE_INFERENCE",
        f"Running live `bharatgenai/Patram1.5-7B` via `{mode}` with preset `{preset_name}`.",
    )
    vllm_url = st.sidebar.text_input("vLLM Base URL", "http://localhost:8000/v1") if "vLLM" in mode else ""
    model_id = st.sidebar.text_input("Model ID", "bharatgenai/Patram1.5-7B")
    load_4bit = st.sidebar.checkbox("Load 4-bit NF4 (16GB T4)", value=True) if "HF" in mode else False

    cal_cfg, cal_warn = load_calibration_safe(cal_path)
    if cal_warn:
        st.warning(cal_warn)
    else:
        render_calibration_panel(cal_cfg)

    uploaded = st.file_uploader(
        "Upload an unseen document image (PNG/JPG — synthetic or public only, NO real PII!)",
        type=["png", "jpg", "jpeg"],
    )
    if uploaded is not None:
        img, img_err = load_uploaded_image(uploaded.getvalue(), uploaded.name)
        if img_err:
            st.error(img_err)
            return
        assert img is not None

        if st.button("🔍 Verify with Patram 1.5", type="primary"):
            try:
                with st.spinner("Running Patram 1.5 multi-layer verification..."):
                    if "vLLM" in mode:
                        backend = VLLMPatramBackend(base_url=vllm_url, model_id=model_id)
                    else:
                        backend = get_cached_hf_backend(model_id=model_id, load_in_4bit=load_4bit)
                    pipe = SatyaPatraPipeline(
                        backend, PipelineConfig.preset(preset_name, conformal=cal_cfg)
                    )
                    audit = pipe.verify_document(img, doc_id=uploaded.name, schema_type=schema_type)
                render_audit_view(
                    audit,
                    img,
                    execution_mode="LIVE_INFERENCE",
                    calibration_info=cal_cfg.__dict__,
                )
            except Exception as exc:
                st.error(format_backend_error(exc, mode))


if __name__ == "__main__":
    main()
