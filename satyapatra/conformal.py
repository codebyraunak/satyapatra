"""Layer 4: Multi-Signal Risk Scoring & Finite-Sample Selective Risk Calibration.

Combines Track 3 verification signals into a bounded risk score r in [0, 1]:
  1. Patram 1.5 token log-probability & Shannon entropy
  2. Deterministic financial / GSTIN / date / prompt-injection invariants
  3. Layer 0 pre-read scan quality score
  4. Layer 3 multi-view OCR 3.0 agreement & self-correction outcome
  5. Patram 1.5 native abstention signal

Calibration methods:
  - `clopper_pearson_ucb` (default, conservative empirical threshold selection):
      Evaluates exact one-sided Clopper-Pearson Binomial upper confidence bounds across a fixed,
      data-independent threshold grid with Bonferroni multiplicity adjustment (`delta / G`).
      Explicitly refuses unsafe fallbacks: if sample size is insufficient or no grid threshold
      meets `bonf_ucb <= alpha`, sets `target_met=False` and `accept_risk_threshold=-1.0`
      (fail-closed: escalate all non-abstained fields to human review).
      IMPORTANT STATISTICAL NOTE: Field-level bounds treat fields as i.i.d. Bernoulli trials.
      Because fields within the same document are correlated and small calibration splits may be
      reused across ablations, field-level UCB <= alpha is an empirical screening rule, NOT a
      formal real-world finite-sample SER guarantee unless `has_formal_guarantee=True` (which
      requires independent document-level UCB <= alpha on an untouched calibration split).
  - `legacy_heuristic` (historical M0-M4 replay parity ONLY):
      Preserves the original `(k + 0.5) / (m + 1)` Laplace-smoothed heuristic without claiming
      any statistical bound (`calibration_status="HEURISTIC_UNVERIFIED"`).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, fields as dc_fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import binom as binom_dist

from satyapatra.schemas import (
    Decision,
    ImageQualityReport,
    ReReadTrace,
    TokenUncertainty,
    VisualEvidenceStatus,
)

# Fixed, data-independent candidate threshold grid (chosen strictly before seeing calibration labels)
DEFAULT_CALIBRATION_GRID: Tuple[float, ...] = (0.15, 0.25, 0.35, 0.45, 0.55, 0.65)


def clopper_pearson_ucb(k: int, m: int, delta: float) -> float:
    """Exact one-sided (1 - delta) Clopper-Pearson upper confidence bound for Binomial(m, p).

    Returns u such that P_{K ~ Bin(m, p)}(K <= k) <= delta for all p > u.
    Edge cases:
      - m <= 0 or k >= m -> 1.0
      - k == 0, m > 0    -> 1 - delta**(1 / m)
    """
    if m <= 0 or k >= m:
        return 1.0
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {delta}")
    if k == 0:
        return float(1.0 - (delta ** (1.0 / m)))
    return float(beta_dist.ppf(1.0 - delta, k + 1, m - k))


def binomial_risk_pvalue(k: int, m: int, target_alpha: float) -> float:
    """Exact one-sided finite-sample p-value for H0: R(tau) > target_alpha vs H1: R(tau) <= target_alpha."""
    if m <= 0:
        return 1.0
    if target_alpha <= 0.0:
        return 1.0
    if target_alpha >= 1.0:
        return 0.0
    return float(binom_dist.cdf(k, m, target_alpha))


def min_samples_for_zero_error_cert(
    target_alpha: float, delta: float, grid_size: int = 1
) -> int:
    """Minimum accepted calibration count m needed to certify R(tau) <= target_alpha with k=0 errors.

    Solves (1 - target_alpha)^m <= delta / grid_size  =>  m >= ceil(ln(delta / grid_size) / ln(1 - target_alpha)).
    """
    if not (0.0 < target_alpha < 1.0):
        raise ValueError(f"target_alpha must be in (0, 1), got {target_alpha}")
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {delta}")
    eff_delta = delta / max(1, int(grid_size))
    return int(math.ceil(math.log(eff_delta) / math.log(1.0 - target_alpha)))


@dataclass
class ConformalConfig:
    """Calibrated thresholds and statistical audit metadata for SatyaPatra selective risk control."""

    target_alpha: float = 0.02
    accept_risk_threshold: float = 0.24
    reread_token_prob_threshold: float = 0.84
    reread_entropy_threshold: float = 0.45
    hard_block_on_high_invariant_fail: bool = True
    calibration_n: int = 0
    calibration_empirical_ser: float = 0.0
    calibration_coverage: float = 0.0
    # Phase 1 statistical audit fields (defaulted for full backward compatibility with saved JSONs)
    calibration_method: str = "clopper_pearson_ucb"
    delta: float = 0.10
    grid_size: int = len(DEFAULT_CALIBRATION_GRID)
    calibration_docs: int = 0
    calibration_accepted_m: int = 0
    calibration_errors_k: int = 0
    field_ucb_uncorrected: float = 1.0
    calibration_ucb_ser: float = 1.0
    calibration_accepted_docs: int = 0
    calibration_error_docs: int = 0
    doc_level_ucb_uncorrected: Optional[float] = None
    doc_level_ucb_ser: Optional[float] = None
    min_required_n: int = 0
    calibration_status: str = "UNCALIBRATED"
    target_met: bool = False
    has_formal_guarantee: bool = False
    calibration_reused: bool = True
    statistical_assumptions: str = (
        "Empirical threshold selection via Bonferroni-adjusted (delta / G) Clopper-Pearson field-level "
        "upper confidence bounds over a fixed threshold grid. Field-level bounds assume i.i.d. fields "
        "and DO NOT constitute a formal finite-sample SER guarantee when fields are clustered within "
        "documents or when the calibration split is reused across model ablations; document-level UCBs "
        "(uncorrected delta and Bonferroni delta / G) are reported separately."
    )
    diagnostic_note: str = ""

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.__dict__, f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "ConformalConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        valid_names = {f.name for f in dc_fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_names}
        # Legacy saved files lack calibration_method / calibration_status -> mark honestly
        if "calibration_method" not in data:
            filtered["calibration_method"] = "legacy_heuristic"
            filtered["calibration_status"] = "HEURISTIC_UNVERIFIED"
            filtered["target_met"] = False
            filtered["diagnostic_note"] = (
                "Loaded from legacy calibration JSON generated with unverified (k+0.5)/(m+1) heuristic."
            )
        return cls(**filtered)


def compute_field_risk_score(
    token_unc: TokenUncertainty,
    quality_report: ImageQualityReport,
    failed_invariants: List[str],
    passed_invariants: List[str],
    reread_trace: Optional[ReReadTrace],
    use_token_logprob: bool = True,
    use_invariants: bool = True,
    use_quality: bool = True,
    use_reread: bool = True,
    evidence_status: Optional[VisualEvidenceStatus] = None,
    evidence_aware: bool = False,
) -> Tuple[float, List[str]]:
    """Compute an interpretable composite non-conformity / silent-error risk score in [0, 1].

    When `evidence_aware=True`, passing deterministic math invariants NEVER discounts risk unless
    `evidence_status == VisualEvidenceStatus.DIRECT_VISIBLE`, and inferred/arithmetic-only values
    receive conservative risk floors so arithmetic consistency is never mistaken for visual proof.
    """
    risk = 0.04  # small irreducible base risk
    reasons: List[str] = []

    # Signal 1: Token-level probability & entropy from Patram 1.5 OLMo-3 logits
    if use_token_logprob and token_unc.estimated:
        prob_deficit = max(0.0, 1.0 - token_unc.min_token_prob)
        ent_norm = min(1.0, token_unc.max_token_entropy / 1.8)
        tok_risk = 0.52 * prob_deficit + 0.28 * ent_norm
        risk += tok_risk
        if token_unc.min_token_prob < 0.85:
            reasons.append(f"low_token_prob({token_unc.min_token_prob:.2f})")
        if token_unc.max_token_entropy > 0.45:
            reasons.append(f"high_token_entropy({token_unc.max_token_entropy:.2f})")

    # Signal 2: Deterministic financial / Indian GST / injection invariants
    if use_invariants:
        if failed_invariants:
            has_injection = "INV_PROMPT_INJECTION_GUARD" in failed_invariants
            if has_injection:
                risk = max(risk, 0.92)
                reasons.append("prompt_injection_detected")
            else:
                risk = max(risk, 0.85)
                reasons.append(f"invariant_failed({','.join(failed_invariants)})")
        elif passed_invariants:
            can_discount = (not evidence_aware) or (
                evidence_status == VisualEvidenceStatus.DIRECT_VISIBLE
            )
            if can_discount:
                risk = max(0.01, risk - 0.10)
                reasons.append(f"invariant_verified({len(passed_invariants)})")
            else:
                ev_lbl = evidence_status.value if evidence_status else "UNVERIFIED"
                reasons.append(f"arithmetic_consistent_not_visually_verified({ev_lbl})")

    # Signal 2b: Evidence-aware penalty when arithmetic/inference lacks direct visual evidence
    if evidence_aware and evidence_status is not None:
        if evidence_status == VisualEvidenceStatus.INFERRED_FROM_OTHER_FIELDS:
            risk = max(risk, 0.68)
            reasons.append("evidence_inferred_from_other_fields")
        elif evidence_status == VisualEvidenceStatus.ARITHMETIC_ONLY_UNVERIFIED:
            risk = max(risk, 0.74)
            reasons.append("evidence_arithmetic_only_unverified")
        elif evidence_status == VisualEvidenceStatus.UNREADABLE:
            risk = max(risk, 0.78)
            reasons.append("evidence_unreadable_region")

    # Signal 3: Pre-read scan quality (Layer 0)
    if use_quality:
        q_deficit = max(0.0, 0.85 - quality_report.quality_score)
        if q_deficit > 0:
            risk += 0.35 * q_deficit
            if quality_report.is_severely_degraded:
                risk = max(risk, 0.72)
                reasons.append(f"severe_scan_degradation(Q={quality_report.quality_score:.2f})")
            elif quality_report.quality_score < 0.65:
                reasons.append(f"moderate_scan_degradation(Q={quality_report.quality_score:.2f})")

    # Signal 4: Selective multi-view OCR 3.0 consensus / self-correction (Layer 3)
    if use_reread and reread_trace is not None:
        if reread_trace.self_corrected and not failed_invariants:
            # Invariant-proven or dual-view consensus recovery
            risk = min(risk, max(0.08, 1.0 - reread_trace.reread_confidence))
            reasons.append("self_corrected_by_ocr3_reread")
        elif not reread_trace.views_agree:
            risk = max(risk, 0.82)
            reasons.append("multiview_disagreement")
        elif reread_trace.views_agree and not failed_invariants:
            risk = max(0.02, risk * 0.68)
            reasons.append("multiview_confirmed")

    return round(float(np.clip(risk, 0.0, 1.0)), 4), reasons


def _compute_doc_level_ucb(
    eligible: List[Dict[str, object]],
    tau: float,
    delta: float,
    grid_size: int = 1,
) -> Tuple[int, int, int, Optional[float], Optional[float]]:
    """Compute document-level error counts and Clopper-Pearson UCBs (1 unit = 1 document with >=1 accepted field).

    Returns:
      (total_docs, accepted_docs_m, error_docs_k, doc_ucb_uncorrected, doc_ucb_bonferroni)
    """
    doc_has_id = any(s.get("doc_id") is not None for s in eligible)
    if not doc_has_id:
        return 0, 0, 0, None, None
    all_docs = {str(s["doc_id"]) for s in eligible if s.get("doc_id") is not None}
    doc_accepted_err: Dict[str, bool] = {}
    for s in eligible:
        did = s.get("doc_id")
        if did is None:
            continue
        if float(s["risk_score"]) <= tau:
            key = str(did)
            doc_accepted_err[key] = doc_accepted_err.get(key, False) or bool(s.get("is_error", False))
    m_docs = len(doc_accepted_err)
    k_docs = sum(1 for has_err in doc_accepted_err.values() if has_err)
    if m_docs == 0:
        return len(all_docs), 0, 0, 1.0, 1.0
    ucb_raw = round(clopper_pearson_ucb(k_docs, m_docs, delta), 4)
    ucb_bonf = round(clopper_pearson_ucb(k_docs, m_docs, delta / max(1, int(grid_size))), 4)
    return len(all_docs), m_docs, k_docs, ucb_raw, ucb_bonf


def _fit_legacy_heuristic(
    eligible: List[Dict[str, object]],
    target_alpha: float,
    min_threshold: float,
    max_threshold: float,
) -> ConformalConfig:
    """Historical `(k + 0.5) / (m + 1)` heuristic preserved strictly for M0-M4 replay parity.

    NOT a formal finite-sample risk guarantee. Always labeled `HEURISTIC_UNVERIFIED`.
    """
    scores = np.array([float(s["risk_score"]) for s in eligible], dtype=float)
    errors = np.array([1.0 if bool(s["is_error"]) else 0.0 for s in eligible], dtype=float)

    candidates = sorted(
        set(
            [round(float(x), 4) for x in np.linspace(min_threshold, max_threshold, 115)]
            + [round(float(s), 4) for s in scores if min_threshold <= s <= max_threshold]
        ),
        reverse=True,
    )

    best_tau = min_threshold
    best_cov = 0.0
    best_ser = 1.0
    best_m = 0
    best_k = 0

    min_accept = max(5, int(0.15 * len(eligible)))
    found = False
    for tau in candidates:
        mask = scores <= tau
        m = int(mask.sum())
        if m < min_accept:
            continue
        k = int(errors[mask].sum())
        conservative_ser = (k + 0.5) / (m + 1.0)
        empirical_ser = k / m
        if conservative_ser <= target_alpha or (k == 0 and m >= min_accept):
            best_tau = tau
            best_cov = m / len(eligible)
            best_ser = empirical_ser
            best_m = m
            best_k = k
            found = True
            break

    if not found:
        best_obj = (1e9, 0.0)
        for tau in candidates:
            mask = scores <= tau
            m = int(mask.sum())
            if m < min_accept:
                continue
            k = int(errors[mask].sum())
            ser = k / m
            cov = m / len(eligible)
            if (ser, -cov) < best_obj:
                best_obj = (ser, -cov)
                best_tau = tau
                best_ser = ser
                best_cov = cov
                best_m = m
                best_k = k

    n_docs, m_docs, k_docs, doc_ucb_raw, doc_ucb_bonf = _compute_doc_level_ucb(
        eligible, best_tau, delta=0.10, grid_size=len(candidates)
    )
    field_ucb = round(clopper_pearson_ucb(best_k, best_m, delta=0.10), 4) if best_m > 0 else 1.0
    return ConformalConfig(
        target_alpha=target_alpha,
        accept_risk_threshold=round(float(best_tau), 4),
        calibration_n=len(eligible),
        calibration_empirical_ser=round(float(best_ser), 4),
        calibration_coverage=round(float(best_cov), 4),
        calibration_method="legacy_heuristic",
        delta=0.10,
        grid_size=len(candidates),
        calibration_docs=n_docs,
        calibration_accepted_m=best_m,
        calibration_errors_k=best_k,
        field_ucb_uncorrected=field_ucb,
        calibration_ucb_ser=field_ucb,
        calibration_accepted_docs=m_docs,
        calibration_error_docs=k_docs,
        doc_level_ucb_uncorrected=doc_ucb_raw,
        doc_level_ucb_ser=doc_ucb_bonf,
        min_required_n=min_samples_for_zero_error_cert(target_alpha, 0.10, 1),
        calibration_status="HEURISTIC_UNVERIFIED",
        target_met=False,
        has_formal_guarantee=False,
        calibration_reused=True,
        statistical_assumptions="Legacy (k+0.5)/(m+1) smoothing heuristic; provides NO finite-sample risk guarantee.",
        diagnostic_note=(
            f"Legacy heuristic selected tau={best_tau:.4f} (k={best_k}/{best_m}, emp_ser={best_ser:.4f}, "
            f"uncorrected 90% field UCB={field_ucb:.4f})."
        ),
    )


def fit_conformal_threshold(
    calib_samples: List[Dict[str, object]],
    target_alpha: float = 0.02,
    min_threshold: float = 0.08,
    max_threshold: float = 0.65,
    method: str = "clopper_pearson_ucb",
    delta: float = 0.10,
    threshold_grid: Optional[Sequence[float]] = None,
    calibration_reused: bool = True,
) -> ConformalConfig:
    """Select empirical acceptance threshold tau_hat on a held-out calibration split.

    Each item in `calib_samples` must contain:
      - risk_score: float in [0, 1]
      - is_error: bool (True if accepting this non-abstained prediction would be a silent error)
      - is_abstained: bool
      - doc_id (optional): document identifier for document-level UCB reporting

    Methods:
      - `clopper_pearson_ucb` (default):
          Evaluates exact one-sided Clopper-Pearson upper confidence bounds at Bonferroni level
          `delta / G` across a fixed, data-independent threshold grid of size `G`.
          Selects the highest grid threshold satisfying `bonf_ucb <= target_alpha`.
          If calibration size is insufficient or no grid threshold satisfies the bound,
          sets `accept_risk_threshold = -1.0` (fail-closed: escalate all non-abstained fields)
          and `target_met = False` — NEVER silently falling back to an unsafe threshold.
          Sets `has_formal_guarantee = True` ONLY when independent document-level Bonferroni UCB
          also satisfies `<= target_alpha` and `calibration_reused` is False.
      - `legacy_heuristic`:
          Preserved strictly for historical M0-M4 baseline replay parity; labeled `HEURISTIC_UNVERIFIED`.
    """
    if not (0.0 < target_alpha < 1.0):
        raise ValueError(f"target_alpha must be in (0, 1), got {target_alpha}")
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {delta}")

    eligible = [s for s in calib_samples if not bool(s.get("is_abstained", False))]

    if method == "legacy_heuristic":
        if not eligible:
            return ConformalConfig(
                target_alpha=target_alpha,
                accept_risk_threshold=-1.0,
                calibration_method="legacy_heuristic",
                calibration_status="INSUFFICIENT_DATA",
                target_met=False,
                has_formal_guarantee=False,
                calibration_reused=calibration_reused,
                diagnostic_note="No eligible non-abstained calibration samples.",
            )
        return _fit_legacy_heuristic(eligible, target_alpha, min_threshold, max_threshold)

    if method != "clopper_pearson_ucb":
        raise ValueError(f"Unknown calibration method '{method}'. Choose 'clopper_pearson_ucb' or 'legacy_heuristic'.")

    grid = tuple(
        sorted(
            {
                round(float(t), 4)
                for t in (threshold_grid if threshold_grid is not None else DEFAULT_CALIBRATION_GRID)
                if min_threshold <= float(t) <= max_threshold
            }
        )
    )
    if not grid:
        grid = DEFAULT_CALIBRATION_GRID
    g_size = len(grid)
    min_req_n = min_samples_for_zero_error_cert(target_alpha, delta, g_size)
    n_docs_total = len({str(s["doc_id"]) for s in eligible if s.get("doc_id") is not None})

    if len(eligible) < min_req_n:
        return ConformalConfig(
            target_alpha=target_alpha,
            accept_risk_threshold=-1.0,  # Fail-closed: escalate all non-abstained fields
            calibration_n=len(eligible),
            calibration_empirical_ser=0.0,
            calibration_coverage=0.0,
            calibration_method="clopper_pearson_ucb",
            delta=delta,
            grid_size=g_size,
            calibration_docs=n_docs_total,
            calibration_accepted_m=0,
            calibration_errors_k=0,
            field_ucb_uncorrected=1.0,
            calibration_ucb_ser=1.0,
            calibration_accepted_docs=0,
            calibration_error_docs=0,
            doc_level_ucb_uncorrected=1.0 if n_docs_total > 0 else None,
            doc_level_ucb_ser=1.0 if n_docs_total > 0 else None,
            min_required_n=min_req_n,
            calibration_status="INSUFFICIENT_DATA",
            target_met=False,
            has_formal_guarantee=False,
            calibration_reused=calibration_reused,
            diagnostic_note=(
                f"Insufficient calibration samples (n={len(eligible)} < min_required_n={min_req_n} "
                f"for alpha={target_alpha:.3f}, delta={delta:.2f}, grid_size={g_size}). "
                f"Refusing unsafe fallback -> fail-closed (accept_risk_threshold=-1.0, escalate all)."
            ),
        )

    scores = np.array([float(s["risk_score"]) for s in eligible], dtype=float)
    errors = np.array([1 if bool(s["is_error"]) else 0 for s in eligible], dtype=int)
    bonf_delta = delta / g_size

    # Evaluate exact Clopper-Pearson UCBs at uniform Bonferroni level `delta / G` across the fixed grid
    grid_stats: List[Dict[str, Any]] = []
    for tau in grid:
        mask = scores <= tau
        m = int(mask.sum())
        k = int(errors[mask].sum())
        pval = binomial_risk_pvalue(k, m, target_alpha)
        raw_ucb = clopper_pearson_ucb(k, m, delta) if m > 0 else 1.0
        bonf_ucb = clopper_pearson_ucb(k, m, bonf_delta) if m > 0 else 1.0
        grid_stats.append(
            {
                "tau": tau,
                "m": m,
                "k": k,
                "emp_ser": (k / m) if m > 0 else 1.0,
                "cov": m / len(eligible),
                "pval": pval,
                "raw_ucb": raw_ucb,
                "bonf_ucb": bonf_ucb,
            }
        )

    # Uniform Bonferroni simultaneous UCB screening across all G grid points:
    # `bonf_ucb <= target_alpha` is mathematically equivalent to `pval <= delta / G`.
    passing = [item for item in grid_stats if item["m"] > 0 and item["bonf_ucb"] <= target_alpha]

    if not passing:
        # Find best empirical point solely for transparent diagnostics (NEVER activate it!)
        nonempty = [d for d in grid_stats if d["m"] > 0]
        best_obs = min(nonempty, key=lambda d: (d["bonf_ucb"], -d["cov"])) if nonempty else None
        obs_msg = (
            f"Best observed grid point tau={best_obs['tau']:.2f} had k={best_obs['k']}/{best_obs['m']} "
            f"(emp_ser={best_obs['emp_ser']:.4f}, single-test UCB={best_obs['raw_ucb']:.4f}, "
            f"Bonferroni UCB={best_obs['bonf_ucb']:.4f} > alpha={target_alpha:.4f})."
            if best_obs
            else "No grid threshold accepted any calibration samples."
        )
        return ConformalConfig(
            target_alpha=target_alpha,
            accept_risk_threshold=-1.0,  # Fail-closed: never fall back to a target-violating threshold
            calibration_n=len(eligible),
            calibration_empirical_ser=0.0,
            calibration_coverage=0.0,
            calibration_method="clopper_pearson_ucb",
            delta=delta,
            grid_size=g_size,
            calibration_docs=n_docs_total,
            calibration_accepted_m=0,
            calibration_errors_k=0,
            field_ucb_uncorrected=round(float(best_obs["raw_ucb"]), 4) if best_obs else 1.0,
            calibration_ucb_ser=round(float(best_obs["bonf_ucb"]), 4) if best_obs else 1.0,
            calibration_accepted_docs=0,
            calibration_error_docs=0,
            doc_level_ucb_uncorrected=1.0 if n_docs_total > 0 else None,
            doc_level_ucb_ser=1.0 if n_docs_total > 0 else None,
            min_required_n=min_req_n,
            calibration_status="TARGET_UNATTAINABLE",
            target_met=False,
            has_formal_guarantee=False,
            calibration_reused=calibration_reused,
            diagnostic_note=(
                f"No fixed-grid threshold satisfied Bonferroni Clopper-Pearson bound "
                f"UCB <= {target_alpha:.4f} at delta={delta:.2f} (delta/G={bonf_delta:.4f}). {obs_msg} "
                f"Fail-closed (accept_risk_threshold=-1.0, escalate all)."
            ),
        )

    # Among grid thresholds meeting field-level Bonferroni UCB <= alpha, select largest tau
    best_item = max(passing, key=lambda item: item["tau"])
    chosen_tau = float(best_item["tau"])
    n_docs, m_docs, k_docs, doc_ucb_raw, doc_ucb_bonf = _compute_doc_level_ucb(
        eligible, chosen_tau, delta=delta, grid_size=g_size
    )
    formal_doc_guarantee = bool(
        (not calibration_reused)
        and (doc_ucb_bonf is not None)
        and (m_docs >= min_req_n)
        and (doc_ucb_bonf <= target_alpha)
    )

    doc_clause = (
        f"; doc-level k={k_docs}/{m_docs} across {n_docs} docs -> "
        f"uncorrected 90% doc UCB={doc_ucb_raw:.4f}, Bonferroni doc UCB={doc_ucb_bonf:.4f}"
        if doc_ucb_bonf is not None
        else ""
    )
    guarantee_clause = (
        " Formal document-level guarantee satisfied."
        if formal_doc_guarantee
        else " Empirical field-level threshold only (NOT a formal 2% real-world SER guarantee due to within-document field correlation and/or calibration reuse)."
    )

    return ConformalConfig(
        target_alpha=target_alpha,
        accept_risk_threshold=round(chosen_tau, 4),
        calibration_n=len(eligible),
        calibration_empirical_ser=round(float(best_item["emp_ser"]), 4),
        calibration_coverage=round(float(best_item["cov"]), 4),
        calibration_method="clopper_pearson_ucb",
        delta=delta,
        grid_size=g_size,
        calibration_docs=n_docs,
        calibration_accepted_m=int(best_item["m"]),
        calibration_errors_k=int(best_item["k"]),
        field_ucb_uncorrected=round(float(best_item["raw_ucb"]), 4),
        calibration_ucb_ser=round(float(best_item["bonf_ucb"]), 4),
        calibration_accepted_docs=m_docs,
        calibration_error_docs=k_docs,
        doc_level_ucb_uncorrected=doc_ucb_raw,
        doc_level_ucb_ser=doc_ucb_bonf,
        min_required_n=min_req_n,
        calibration_status="CALIBRATED",
        target_met=True,
        has_formal_guarantee=formal_doc_guarantee,
        calibration_reused=calibration_reused,
        diagnostic_note=(
            f"Empirical Bonferroni Clopper-Pearson grid selection chose tau={chosen_tau:.4f} "
            f"(G={g_size}, delta={delta:.2f}, delta/G={bonf_delta:.4f}): field k={best_item['k']}/{best_item['m']} "
            f"(emp_ser={best_item['emp_ser']:.4f}, single-test 90% field UCB={best_item['raw_ucb']:.4f}, "
            f"Bonferroni field UCB={best_item['bonf_ucb']:.4f} <= {target_alpha:.4f}{doc_clause})."
            + guarantee_clause
        ),
    )


def decide_field_routing(
    value: Any,
    native_abstained: bool,
    risk_score: float,
    failed_invariants: List[str],
    reread_trace: Optional[ReReadTrace],
    config: ConformalConfig,
    enable_abstention: bool = True,
    enable_gating: bool = True,
    evidence_status: Optional[VisualEvidenceStatus] = None,
    evidence_aware: bool = False,
) -> Decision:
    """Map field verification state to Track 3's exact 3-state routing decision."""
    # 1. Explicit abstention (missing or unreadable field)
    if enable_abstention and (native_abstained or value is None):
        # If an invariant conflict occurred despite null, escalate to human; else abstain cleanly
        if failed_invariants and "INV_PROMPT_INJECTION_GUARD" in failed_invariants:
            return Decision.ESCALATE_REVIEW
        return Decision.ABSTAIN_UNANSWERABLE

    # 2. If gating is disabled (M0/M1 baselines), accept everything non-abstained
    if not enable_gating:
        return Decision.AUTO_ACCEPT

    # 3. Hard block on unresolved high-severity invariant violations (e.g. math mismatch, bad GSTIN, prompt injection)
    if config.hard_block_on_high_invariant_fail and failed_invariants:
        return Decision.ESCALATE_REVIEW

    # 4. Hard block on unresolved multi-view disagreement
    if reread_trace is not None and (not reread_trace.views_agree) and (not reread_trace.self_corrected):
        return Decision.ESCALATE_REVIEW

    # 5. Evidence-aware visual proof gate: NEVER auto-accept values inferred from sibling fields,
    #    arithmetic-only consistency without visual support, or unreadable regions!
    if evidence_aware and evidence_status in (
        VisualEvidenceStatus.INFERRED_FROM_OTHER_FIELDS,
        VisualEvidenceStatus.ARITHMETIC_ONLY_UNVERIFIED,
        VisualEvidenceStatus.UNREADABLE,
    ):
        return Decision.ESCALATE_REVIEW

    # 6. Calibrated risk threshold gate (when accept_risk_threshold < 0, fail-closed escalates all!)
    if risk_score <= config.accept_risk_threshold:
        return Decision.AUTO_ACCEPT
    return Decision.ESCALATE_REVIEW
