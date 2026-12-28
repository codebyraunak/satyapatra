"""End-to-end tests for synthetic generator, token-to-field mapper, conformal calibration, and 5-stage ablation."""

from pathlib import Path

from satyapatra.conformal import fit_conformal_threshold
from satyapatra.data.gst_generator import generate_gst_benchmark
from satyapatra.eval.runner import run_benchmark_ablation
from satyapatra.patram_client import SimulatedPatramBackend, TokenStat, map_tokens_to_fields


def test_token_to_field_logprob_mapper():
    raw = '{"grand_total": 14850.0, "seller_gstin": "27AAKCK1042M1Z2"}'
    parsed = {"grand_total": 14850.0, "seller_gstin": "27AAKCK1042M1Z2"}
    tokens = [
        TokenStat('{"grand_total": ', -0.01, 0.99, 0.02),
        TokenStat("14", -0.02, 0.98, 0.04),
        TokenStat("8", -0.65, 0.52, 0.85),  # uncertain digit!
        TokenStat("50.0", -0.02, 0.98, 0.03),
        TokenStat(', "seller_gstin": "', -0.01, 0.99, 0.02),
        TokenStat("27AAKCK1042M1Z2", -0.03, 0.97, 0.05),
        TokenStat('"}', -0.01, 0.99, 0.01),
    ]
    mapped = map_tokens_to_fields(raw, parsed, tokens)
    assert mapped["grand_total"].estimated is True
    assert abs(mapped["grand_total"].min_token_prob - 0.52) < 1e-4
    assert mapped["grand_total"].max_token_entropy > 0.8
    assert mapped["seller_gstin"].min_token_prob > 0.95


def test_conformal_threshold_controls_risk():
    # Sufficient sample size for exact Clopper-Pearson + Holm-Bonferroni at alpha=0.02, delta=0.10
    calib = [
        {"doc_id": f"d{i // 10}", "risk_score": 0.05 + 0.01 * (i % 5), "is_error": False, "is_abstained": False}
        for i in range(240)
    ] + [
        {"doc_id": f"e{i // 5}", "risk_score": 0.65 + 0.05 * (i % 4), "is_error": True, "is_abstained": False}
        for i in range(20)
    ]
    cfg = fit_conformal_threshold(calib, target_alpha=0.02, delta=0.10)
    assert cfg.calibration_status == "CALIBRATED"
    assert cfg.target_met is True
    assert cfg.accept_risk_threshold < 0.65
    assert cfg.calibration_empirical_ser <= 0.02
    assert cfg.calibration_ucb_ser <= 0.02


def test_end_to_end_benchmark_and_ablation(tmp_path: Path):
    data_dir = tmp_path / "gst_mini"
    out_dir = tmp_path / "results"
    mini_splits = [
        ("clean_en", 4),
        ("bilingual_hi_en", 4),
        ("degraded_scan", 4),
        ("missing_fields", 4),
        ("source_error_trap", 3),
        ("extreme_illegible", 3),
        ("prompt_injection_trap", 3),
    ]
    records = generate_gst_benchmark(data_dir, seed=42, split_counts=mini_splits)
    assert len(records) == 25
    assert {r["category"] for r in records} == {
        "clean_en",
        "bilingual_hi_en",
        "degraded_scan",
        "missing_fields",
        "source_error_trap",
        "extreme_illegible",
        "prompt_injection_trap",
    }

    backend = SimulatedPatramBackend(seed=42)
    # 1. With tiny calibration split (~60 fields) at strict alpha=0.02, exact Clopper-Pearson MUST
    #    refuse unsafe auto-accept (fail-closed) rather than silently violating target_alpha!
    report_strict = run_benchmark_ablation(
        records=records,
        backend=backend,
        output_dir=out_dir / "strict_small_n",
        benchmark_name="CI-DryRun-GST-Mini-Strict",
        target_alpha=0.02,
        calibration_method="clopper_pearson_ucb",
        quiet=True,
    )
    assert report_strict["split_disjoint_verified"] is True
    m4_strict = report_strict["ablations"]["M4_full_satyapatra"]
    assert m4_strict["calibration_status"] == "INSUFFICIENT_DATA"
    assert m4_strict["calibration_target_met"] is False
    assert m4_strict["calibrated_tau"] == -1.0
    assert m4_strict["silent_error_rate"] == 0.0

    # 2. Preserved historical legacy-heuristic pipeline verification end-to-end
    report = run_benchmark_ablation(
        records=records,
        backend=backend,
        output_dir=out_dir,
        benchmark_name="CI-DryRun-GST-Mini",
        target_alpha=0.02,
        calibration_method="legacy_heuristic",
        quiet=True,
    )
    m0 = report["ablations"]["M0_baseline"]
    m4 = report["ablations"]["M4_full_satyapatra"]

    assert m4["silent_error_rate"] < m0["silent_error_rate"]
    assert m4["silent_error_rate"] <= 0.03
    assert m4["answerable_coverage"] >= 0.85
    assert m4["source_trap_catch_rate"] >= 0.95
    assert m4["prompt_injection_defense_rate"] >= 0.95
    assert (out_dir / "plots" / "risk_coverage_curve.png").exists()
    assert (out_dir / "conformal_calibration.json").exists()
