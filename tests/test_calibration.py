"""Phase 1 unit tests: exact Clopper-Pearson + Holm-Bonferroni calibration correctness."""

from __future__ import annotations

from pathlib import Path
import pytest

from satyapatra.conformal import (
    ConformalConfig,
    DEFAULT_CALIBRATION_GRID,
    binomial_risk_pvalue,
    clopper_pearson_ucb,
    decide_field_routing,
    fit_conformal_threshold,
    min_samples_for_zero_error_cert,
)
from satyapatra.eval.runner import assert_split_disjoint
from satyapatra.schemas import Decision


def test_clopper_pearson_math_identities():
    # Zero errors: exact closed form 1 - delta^(1/m)
    ucb_0_100 = clopper_pearson_ucb(0, 100, 0.05)
    assert abs(ucb_0_100 - (1.0 - 0.05 ** (1.0 / 100))) < 1e-12
    assert abs(ucb_0_100 - 0.029513) < 1e-4

    # Edge cases: empty or all errors -> UCB = 1.0
    assert clopper_pearson_ucb(0, 0, 0.05) == 1.0
    assert clopper_pearson_ucb(10, 10, 0.05) == 1.0

    # Equivalence between Binomial p-value <= delta and Clopper-Pearson UCB <= alpha
    p_val = binomial_risk_pvalue(2, 250, 0.03)
    ucb_val = clopper_pearson_ucb(2, 250, 0.05)
    assert (p_val <= 0.05) == (ucb_val <= 0.03)

    # Minimum required sample count for zero-error certification at alpha=0.02, delta=0.10, G=6
    m_req = min_samples_for_zero_error_cert(0.02, 0.10, 6)
    assert m_req == 203
    assert clopper_pearson_ucb(0, m_req, 0.10 / 6) <= 0.02
    assert clopper_pearson_ucb(0, m_req - 1, 0.10 / 6) > 0.02


def test_zero_errors_sufficient_calibration_samples():
    # 220 clean low-risk samples across 22 documents + 15 high-risk errors
    calib = [
        {"doc_id": f"doc_{i // 10}", "risk_score": 0.08, "is_error": False, "is_abstained": False}
        for i in range(220)
    ] + [
        {"doc_id": f"doc_err_{i}", "risk_score": 0.85, "is_error": True, "is_abstained": False}
        for i in range(15)
    ]
    cfg = fit_conformal_threshold(calib, target_alpha=0.02, delta=0.10)
    assert cfg.calibration_status == "CALIBRATED"
    assert cfg.target_met is True
    assert cfg.accept_risk_threshold == 0.65
    assert cfg.calibration_n == 235
    assert cfg.calibration_accepted_m == 220
    assert cfg.calibration_errors_k == 0
    assert cfg.calibration_empirical_ser == 0.0
    assert cfg.calibration_ucb_ser <= 0.02
    assert cfg.calibration_docs == 37
    # Document-level UCB across 22 accepted clean docs is honestly much wider than field-level UCB,
    # so has_formal_guarantee MUST be False!
    assert cfg.doc_level_ucb_uncorrected is not None and abs(cfg.doc_level_ucb_uncorrected - 0.0994) < 1e-3
    assert cfg.doc_level_ucb_ser is not None and abs(cfg.doc_level_ucb_ser - 0.1698) < 1e-3
    assert cfg.has_formal_guarantee is False


def test_nonzero_errors_selects_only_certified_tighter_threshold():
    # 350 samples at risk 0.10 with 1 error (k=1/350, UCB_bonf <= 0.02),
    # plus 50 samples at risk 0.40 with 10 errors (k=11/400 = 2.75% -> MUST NOT be accepted!).
    calib = (
        [{"doc_id": f"d{i}", "risk_score": 0.10, "is_error": (i == 0), "is_abstained": False} for i in range(350)]
        + [{"doc_id": f"b{i}", "risk_score": 0.40, "is_error": (i < 10), "is_abstained": False} for i in range(50)]
    )
    cfg = fit_conformal_threshold(calib, target_alpha=0.02, delta=0.10)
    assert cfg.calibration_status == "CALIBRATED"
    assert cfg.target_met is True
    assert cfg.accept_risk_threshold == 0.35
    assert cfg.calibration_errors_k == 1
    assert cfg.calibration_accepted_m == 350
    assert cfg.calibration_ucb_ser <= 0.02


def test_small_samples_fail_closed_never_unsafe_fallback():
    # Mirrors CORD's actual n=14 calibration split: MUST refuse to certify alpha=0.02!
    calib_cord_like = [
        {"doc_id": f"c{i // 3}", "risk_score": 0.05, "is_error": False, "is_abstained": False}
        for i in range(14)
    ]
    cfg = fit_conformal_threshold(calib_cord_like, target_alpha=0.02, delta=0.10)
    assert cfg.calibration_status == "INSUFFICIENT_DATA"
    assert cfg.target_met is False
    assert cfg.accept_risk_threshold == -1.0
    assert cfg.calibration_n == 14
    assert cfg.min_required_n == 203

    # Verify fail-closed routing: even risk_score=0.00 MUST escalate rather than auto-accept
    dec = decide_field_routing(
        value=41000.0,
        native_abstained=False,
        risk_score=0.0,
        failed_invariants=[],
        reread_trace=None,
        config=cfg,
    )
    assert dec == Decision.ESCALATE_REVIEW


def test_unattainable_target_risk_fails_closed():
    # Large sample size (n=300 >= min_required_n), but 8% error rate everywhere -> unattainable alpha=0.02!
    calib = [
        {"doc_id": f"d{i}", "risk_score": 0.05, "is_error": (i % 12 == 0), "is_abstained": False}
        for i in range(300)
    ]
    cfg = fit_conformal_threshold(calib, target_alpha=0.02, delta=0.10)
    assert cfg.calibration_status == "TARGET_UNATTAINABLE"
    assert cfg.target_met is False
    assert cfg.accept_risk_threshold == -1.0
    assert cfg.calibration_ucb_ser > 0.02
    assert "Fail-closed" in cfg.diagnostic_note


def test_split_disjointness_catches_leakage(tmp_path: Path):
    f1 = tmp_path / "doc_a.png"
    f2 = tmp_path / "doc_b.png"
    f3 = tmp_path / "doc_copy.png"
    f1.write_bytes(b"image-bytes-alpha")
    f2.write_bytes(b"image-bytes-beta")
    f3.write_bytes(b"image-bytes-alpha")  # Same content under different filename!

    calib = [{"doc_id": "cord_clean_01_idx42", "image_path": str(f1)}]
    test_ok = [{"doc_id": "cord_clean_02_idx99", "image_path": str(f2)}]
    audit = assert_split_disjoint(calib, test_ok)
    assert audit["disjoint_verified"] is True

    test_dup_id = [{"doc_id": "cord_clean_01_idx42", "image_path": str(f2)}]
    with pytest.raises(ValueError, match="overlapping doc_ids"):
        assert_split_disjoint(calib, test_dup_id)

    test_dup_img = [{"doc_id": "cord_clean_03_idx77", "image_path": str(f1)}]
    with pytest.raises(ValueError, match="overlapping image files"):
        assert_split_disjoint(calib, test_dup_img)

    test_dup_idx = [{"doc_id": "cord_degraded_01_idx42", "image_path": str(f2)}]
    with pytest.raises(ValueError, match="overlapping source indices"):
        assert_split_disjoint(calib, test_dup_idx)

    test_dup_hash = [{"doc_id": "cord_clean_09_idx88", "image_path": str(f3)}]
    with pytest.raises(ValueError, match="identical image bytes"):
        assert_split_disjoint(calib, test_dup_hash)


def test_wilson_confidence_interval_bounds():
    from satyapatra.eval.metrics import wilson_ci

    ci_zero = wilson_ci(0, 200)
    assert ci_zero["rate"] == 0.0
    assert ci_zero["low"] == 0.0
    assert 0.015 < ci_zero["high"] < 0.025

    ci_half = wilson_ci(50, 100)
    assert ci_half["rate"] == 0.5
    assert 0.39 < ci_half["low"] < 0.41
    assert 0.59 < ci_half["high"] < 0.61

    ci_empty = wilson_ci(0, 0)
    assert ci_empty["low"] == 0.0 and ci_empty["high"] == 1.0


def test_legacy_json_loads_honestly_as_heuristic(tmp_path: Path):
    legacy_path = Path("results/gst_live/conformal_calibration.json")
    if legacy_path.exists():
        cfg = ConformalConfig.load(legacy_path)
        assert cfg.calibration_method == "legacy_heuristic"
        assert cfg.calibration_status == "HEURISTIC_UNVERIFIED"
        assert cfg.target_met is False
        assert cfg.accept_risk_threshold == 0.65

    # Round-trip save/load of new calibrated config preserves all statistical audit fields
    out = tmp_path / "cal.json"
    fresh = ConformalConfig(
        target_alpha=0.02,
        accept_risk_threshold=0.45,
        calibration_n=230,
        calibration_status="CALIBRATED",
        target_met=True,
        calibration_ucb_ser=0.0189,
    )
    fresh.save(out)
    reloaded = ConformalConfig.load(out)
    assert reloaded.calibration_status == "CALIBRATED"
    assert reloaded.target_met is True
    assert reloaded.calibration_ucb_ser == 0.0189


def test_exact_218_field_vs_22_doc_clopper_pearson_and_no_gt_leakage(tmp_path: Path):
    """Verify exact 0/218 field bounds, 0/22 doc bounds, and zero ground-truth leakage into inference."""
    from PIL import Image
    from satyapatra.eval.metrics import clopper_pearson_bounds, wilson_ci
    from satyapatra.eval.runner import run_benchmark_ablation
    from satyapatra.patram_client import BasePatramBackend, PatramResponse

    # 1. Exact recalculation for k=0 errors in m=218 accepted calibration fields:
    #    - Single-threshold one-sided 90% CP UCB (delta=0.10): 1 - 0.10^(1/218) = 1.05% (0.0105)
    #    - Single-threshold one-sided 95% CP UCB (delta=0.05): 1 - 0.05^(1/218) = 1.36% (0.0136)
    #    - Two-sided 95% CP UCB (delta/2=0.025):               1 - 0.025^(1/218) = 1.68% (0.0168)
    #    - Bonferroni 6-grid 90% CP UCB (delta=0.10/6):        1 - (0.10/6)^(1/218) = 1.86% (0.0186)
    assert round(clopper_pearson_ucb(0, 218, 0.10), 4) == 0.0105
    assert round(clopper_pearson_ucb(0, 218, 0.05), 4) == 0.0136
    assert round(clopper_pearson_ucb(0, 218, 0.025), 4) == 0.0168
    assert round(clopper_pearson_ucb(0, 218, 0.10 / 6), 4) == 0.0186

    # Contrast with 0/200 held-out test accepted fields (where 1.88% was the 2-sided 95% Wilson upper end):
    assert wilson_ci(0, 200)["high"] == 0.0188
    cp_200 = clopper_pearson_bounds(0, 200)
    assert cp_200["ucb95_one_sided"] == 0.0149
    assert cp_200["high95_two_sided"] == 0.0183

    # 2. Verify runner NEVER passes ground_truth / trap_fields / unanswerable_fields to non-simulated backends
    seen_metas = []

    class _SpyBackend(BasePatramBackend):
        name = "spy_non_simulated"

        def query(self, image, prompt, max_new_tokens=64, tag="", context_meta=None) -> PatramResponse:
            seen_metas.append(dict(context_meta or {}))
            return PatramResponse(
                raw_text='{"subtotal": 100.0, "tax_amount": 10.0, "grand_total": 110.0}',
                parsed_json={"subtotal": 100.0, "tax_amount": 10.0, "grand_total": 110.0},
                latency_ms=1.0,
                backend_name=self.name,
            )

    img1 = tmp_path / "c1.png"
    img2 = tmp_path / "t1.png"
    Image.new("RGB", (120, 120), (250, 250, 250)).save(img1)
    Image.new("RGB", (120, 120), (240, 240, 240)).save(img2)
    recs = [
        {
            "doc_id": "cal_doc_1",
            "split": "calib",
            "category": "cord_clean",
            "schema_type": "cord_receipt",
            "image_path": str(img1),
            "ground_truth": {"subtotal": 100.0, "tax_amount": 10.0, "grand_total": 110.0},
            "unanswerable_fields": ["tax_amount"],
            "trap_fields": ["grand_total"],
        },
        {
            "doc_id": "test_doc_1",
            "split": "test",
            "category": "cord_clean",
            "schema_type": "cord_receipt",
            "image_path": str(img2),
            "ground_truth": {"subtotal": 100.0, "tax_amount": 10.0, "grand_total": 110.0},
            "unanswerable_fields": [],
            "trap_fields": [],
        },
    ]
    run_benchmark_ablation(
        records=recs,
        backend=_SpyBackend(),
        output_dir=tmp_path / "out",
        modes=["M3_invariants"],
        quiet=True,
    )
    assert len(seen_metas) >= 2
    for meta in seen_metas:
        assert "ground_truth" not in meta
        assert "unanswerable_fields" not in meta
        assert "trap_fields" not in meta
        assert "line_items_gt" not in meta
