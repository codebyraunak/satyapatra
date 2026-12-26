"""Controlled 5-Stage Ablation & Split-Conformal Calibration Evaluation Runner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from tqdm import tqdm

from satyapatra.conformal import ConformalConfig, fit_conformal_threshold
from satyapatra.eval.metrics import evaluate_audits, field_values_equal
from satyapatra.eval.plotting import generate_eval_plots
from satyapatra.patram_client import BasePatramBackend
from satyapatra.pipeline import PipelineConfig, SatyaPatraPipeline
from satyapatra.schemas import Decision, DocumentAudit

ABLATION_MODES = [
    "M0_baseline",
    "M1_native_abstention",
    "M2_token_logprob",
    "M3_invariants",
    "M4_full_satyapatra",
]


def _build_calib_samples(
    records: List[Dict[str, Any]], audits: List[DocumentAudit]
) -> List[Dict[str, object]]:
    rec_by_id = {r["doc_id"]: r for r in records}
    samples: List[Dict[str, object]] = []
    for audit in audits:
        rec = rec_by_id[audit.doc_id]
        gt = rec["ground_truth"]
        unans = set(rec.get("unanswerable_fields") or [])
        traps = set(rec.get("trap_fields") or [])
        for fname, fa in audit.field_audits.items():
            if fname not in gt:
                continue
            gt_val = gt[fname]
            is_unans = (fname in unans) or (gt_val is None)
            is_trap = fname in traps
            if is_trap:
                is_err = True
            elif is_unans:
                is_err = fa.value is not None
            else:
                is_err = not field_values_equal(
                    fname, fa.value, gt_val, schema_type=rec.get("schema_type", "gst_invoice")
                )
            samples.append(
                {
                    "risk_score": fa.risk_score,
                    "is_error": is_err,
                    "is_abstained": fa.decision == Decision.ABSTAIN_UNANSWERABLE,
                }
            )
    return samples


def run_benchmark_ablation(
    records: List[Dict[str, Any]],
    backend: BasePatramBackend,
    output_dir: str | Path,
    benchmark_name: str = "SatyaPatra-GST-90",
    target_alpha: float = 0.02,
    modes: Optional[List[str]] = None,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Run zero-leakage Split-Conformal calibration on `calib` split and evaluate all ablations on `test` split."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    run_modes = modes or ABLATION_MODES

    calib_records = [r for r in records if r.get("split") == "calib"]
    test_records = [r for r in records if r.get("split") != "calib"]
    if not test_records:
        test_records = records

    # Step 1: Fit Split-Conformal threshold strictly on `calib` split (zero test-set leakage!)
    conformal_by_mode: Dict[str, ConformalConfig] = {}
    for mode in run_modes:
        if mode in ("M0_baseline", "M1_native_abstention"):
            conformal_by_mode[mode] = ConformalConfig(target_alpha=target_alpha)
            continue
        if calib_records:
            base_cfg = PipelineConfig.preset(mode, conformal=ConformalConfig(target_alpha=target_alpha))
            pipe_cal = SatyaPatraPipeline(backend=backend, config=base_cfg)
            cal_audits: List[DocumentAudit] = []
            iterator = calib_records if quiet else tqdm(calib_records, desc=f"Calib [{mode}]", leave=False)
            for rec in iterator:
                cal_audits.append(
                    pipe_cal.verify_document(
                        image=rec["image_path"],
                        doc_id=rec["doc_id"],
                        schema_type=rec.get("schema_type", "gst_invoice"),
                        target_fields=list(rec["ground_truth"].keys()),
                        context_meta=rec,
                    )
                )
            samples = _build_calib_samples(calib_records, cal_audits)
            conformal_by_mode[mode] = fit_conformal_threshold(samples, target_alpha=target_alpha)
        else:
            conformal_by_mode[mode] = ConformalConfig(target_alpha=target_alpha)

    if "M4_full_satyapatra" in conformal_by_mode:
        conformal_by_mode["M4_full_satyapatra"].save(out_path / "conformal_calibration.json")

    # Step 2: Evaluate all modes strictly on held-out `test` split
    ablation_summary: Dict[str, Dict[str, Any]] = {}
    full_failures: List[Dict[str, Any]] = []
    full_audits_dump: List[Dict[str, Any]] = []

    for mode in run_modes:
        cfg = PipelineConfig.preset(mode, conformal=conformal_by_mode[mode])
        pipe = SatyaPatraPipeline(backend=backend, config=cfg)
        test_audits: List[DocumentAudit] = []
        iterator = test_records if quiet else tqdm(test_records, desc=f"Test  [{mode}]", leave=False)
        for rec in iterator:
            audit = pipe.verify_document(
                image=rec["image_path"],
                doc_id=rec["doc_id"],
                schema_type=rec.get("schema_type", "gst_invoice"),
                target_fields=list(rec["ground_truth"].keys()),
                context_meta=rec,
            )
            test_audits.append(audit)

        metrics, rows = evaluate_audits(test_records, test_audits)
        metrics["calibrated_tau"] = conformal_by_mode[mode].accept_risk_threshold
        ablation_summary[mode] = metrics

        if mode == "M4_full_satyapatra":
            full_audits_dump = [a.model_dump() for a in test_audits]
            for r in rows:
                if r.is_silent_error or (
                    (not r.is_unanswerable)
                    and (not r.is_trap)
                    and r.decision != Decision.AUTO_ACCEPT
                ):
                    full_failures.append(
                        {
                            "doc_id": r.doc_id,
                            "category": r.category,
                            "field_name": r.field_name,
                            "failure_type": "SILENT_ERROR" if r.is_silent_error else "FALSE_ESCALATION_OR_ABSTENTION",
                            "gt_value": r.gt_value,
                            "pred_value": r.pred_value,
                            "decision": r.decision.value,
                            "risk_score": r.risk_score,
                            "reasons": r.reasons,
                        }
                    )

    # Save structured artifacts & publication plots
    report = {
        "benchmark": benchmark_name,
        "backend": backend.name,
        "is_live_patram": not backend.name.startswith("SIMULATED"),
        "target_alpha": target_alpha,
        "calib_docs": len(calib_records),
        "test_docs": len(test_records),
        "ablations": ablation_summary,
    }
    with open(out_path / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    with open(out_path / "failure_cases.json", "w", encoding="utf-8") as f:
        json.dump(full_failures, f, indent=2, ensure_ascii=False)
    if full_audits_dump:
        with open(out_path / "m4_sample_audits.json", "w", encoding="utf-8") as f:
            json.dump(full_audits_dump[:15], f, indent=2, ensure_ascii=False)

    plot_paths = generate_eval_plots(ablation_summary, out_path / "plots", title_prefix=benchmark_name)
    report["plot_paths"] = [str(p) for p in plot_paths]
    return report


def format_ablation_markdown_table(report: Dict[str, Any]) -> str:
    """Render a judge-ready Markdown comparison table of all 5 ablation stages."""
    lines = [
        f"### {report['benchmark']} — Backend: `{report['backend']}` "
        f"(Test Docs: {report['test_docs']}, Calib Docs: {report['calib_docs']}, Target α={report['target_alpha']*100:.1f}%)",
        "",
        "| Stage | Silent Error Rate ↓ | Selective Acc ↑ | Answerable Coverage ↑ | Human Review Share | Abstain F1 ↑ | Trap Catch ↑ | Inj Defense ↑ | AURC ↓ | Calls/Doc |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, m in report["ablations"].items():
        lines.append(
            f"| `{mode}` "
            f"| **{m['silent_error_rate']*100:.2f}%** "
            f"| {m['selective_accuracy']*100:.2f}% "
            f"| {m['answerable_coverage']*100:.1f}% "
            f"| {m['human_review_share']*100:.1f}% "
            f"| {m['abstention_f1']*100:.1f}% "
            f"| {m['source_trap_catch_rate']*100:.1f}% "
            f"| {m['prompt_injection_defense_rate']*100:.1f}% "
            f"| {m['aurc']:.4f} "
            f"| {m['avg_patram_calls_per_doc']:.2f} |"
        )
    return "\n".join(lines)
