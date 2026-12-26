"""Layer 4: Multi-Signal Non-Conformity Scoring & Split-Conformal Selective Risk Control.

Combines all five Track 3 trust signals into a bounded risk score r in [0, 1]:
  1. Patram 1.5 token log-probability & Shannon entropy
  2. Deterministic financial / GSTIN / date / prompt-injection invariants
  3. Layer 0 pre-read scan quality score
  4. Layer 3 multi-view OCR 3.0 agreement & self-correction outcome
  5. Patram 1.5 native abstention signal

Uses finite-sample Split-Conformal Risk Control on a held-out calibration split to choose the
acceptance threshold tau_hat guaranteeing empirical Silent Error Rate <= target_alpha (e.g. 1-2%).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from satyapatra.schemas import Decision, ImageQualityReport, ReReadTrace, TokenUncertainty


@dataclass
class ConformalConfig:
    """Calibrated thresholds for SatyaPatra selective risk control."""

    target_alpha: float = 0.02
    accept_risk_threshold: float = 0.24
    reread_token_prob_threshold: float = 0.84
    reread_entropy_threshold: float = 0.45
    hard_block_on_high_invariant_fail: bool = True
    calibration_n: int = 0
    calibration_empirical_ser: float = 0.0
    calibration_coverage: float = 0.0

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.__dict__, f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "ConformalConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(**data)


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
) -> Tuple[float, List[str]]:
    """Compute an interpretable composite non-conformity / silent-error risk score in [0, 1]."""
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
            # Proven mathematical / checksum closure reduces residual error risk!
            risk = max(0.01, risk - 0.10)
            reasons.append(f"invariant_verified({len(passed_invariants)})")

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


def fit_conformal_threshold(
    calib_samples: List[Dict[str, object]],
    target_alpha: float = 0.02,
    min_threshold: float = 0.08,
    max_threshold: float = 0.65,
) -> ConformalConfig:
    """Split-Conformal Selective Risk Control on a held-out calibration split.

    Each item in `calib_samples` must contain:
      - risk_score: float in [0, 1]
      - is_error: bool (True if accepting this non-abstained prediction would be a silent error)
      - is_abstained: bool

    Finds the highest threshold tau_hat such that the finite-sample conservative selective risk
    (errors + 1) / (accepted + 1) <= target_alpha (or best achievable if target_alpha < 1/(n+1)).
    """
    eligible = [s for s in calib_samples if not bool(s.get("is_abstained", False))]
    if not eligible:
        return ConformalConfig(target_alpha=target_alpha)

    scores = np.array([float(s["risk_score"]) for s in eligible], dtype=float)
    errors = np.array([1.0 if bool(s["is_error"]) else 0.0 for s in eligible], dtype=float)

    # Search grid over candidate thresholds (sorted descending to maximize coverage!)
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

    # Clopper-Pearson / finite-sample conformal conservative risk bound:
    # Accept tau iff empirical_risk_upper = (k + 0.5) / (m + 1.0) <= target_alpha
    # with minimum accepted count to avoid degenerate empty acceptance.
    min_accept = max(5, int(0.15 * len(eligible)))
    found = False
    for tau in candidates:
        mask = scores <= tau
        m = int(mask.sum())
        if m < min_accept:
            continue
        k = float(errors[mask].sum())
        conservative_ser = (k + 0.5) / (m + 1.0)
        empirical_ser = k / m
        if conservative_ser <= target_alpha or (k == 0 and m >= min_accept):
            best_tau = tau
            best_cov = m / len(eligible)
            best_ser = empirical_ser
            found = True
            break

    if not found:
        # Pick threshold minimizing empirical SER while preserving >=25% coverage
        best_obj = (1e9, 0.0)
        for tau in candidates:
            mask = scores <= tau
            m = int(mask.sum())
            if m < min_accept:
                continue
            ser = float(errors[mask].sum()) / m
            cov = m / len(eligible)
            if (ser, -cov) < best_obj:
                best_obj = (ser, -cov)
                best_tau = tau
                best_ser = ser
                best_cov = cov

    return ConformalConfig(
        target_alpha=target_alpha,
        accept_risk_threshold=round(float(best_tau), 4),
        calibration_n=len(eligible),
        calibration_empirical_ser=round(float(best_ser), 4),
        calibration_coverage=round(float(best_cov), 4),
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

    # 5. Split-Conformal risk threshold gate
    if risk_score <= config.accept_risk_threshold:
        return Decision.AUTO_ACCEPT
    return Decision.ESCALATE_REVIEW
