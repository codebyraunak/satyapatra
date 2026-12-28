"""Publication-grade Track 3 visual analytics (Risk-Coverage Curve, Ablation Bar Chart, Category Heatmap)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


_MODE_LABELS = {
    "M0_baseline": "M0: Raw Patram 1.5",
    "M1_native_abstention": "M1: +OCR 3.0 Abstention",
    "M2_token_logprob": "M2: +Token LogProbs",
    "M3_invariants": "M3: +Math/GST Invariants",
    "M4_full_satyapatra": "M4: Legacy Re-Read",
    "M4_improved_reread": "M4+: Improved Re-Read",
    "M5_evidence_aware": "M5: Evidence-Aware",
}

_COLORS = ["#dc2626", "#f59e0b", "#3b82f6", "#8b5cf6", "#059669", "#0d9488", "#1d4ed8"]


def generate_eval_plots(
    ablation_results: Dict[str, Dict[str, Any]],
    output_dir: str | Path,
    title_prefix: str = "SatyaPatra",
) -> List[Path]:
    """Generate 3 crisp, report-ready PNG charts summarizing Track 3 trade-offs."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    modes = [m for m in _MODE_LABELS if m in ablation_results]
    if not modes:
        return saved

    # 1. Risk-Coverage Curve (AURC comparison)
    fig, ax = plt.subplots(figsize=(7.6, 4.8), dpi=180)
    for idx, mode in enumerate(modes):
        res = ablation_results[mode]
        rc = res.get("risk_coverage_curve", {})
        cov = rc.get("coverage", [])
        risk = [r * 100.0 for r in rc.get("risk", [])]
        if cov and risk:
            lw = 2.8 if mode == "M4_full_satyapatra" else 1.8
            ax.plot(
                [c * 100.0 for c in cov],
                risk,
                label=f"{_MODE_LABELS[mode]} (AURC={res['aurc']:.4f})",
                color=_COLORS[idx % len(_COLORS)],
                linewidth=lw,
            )
    ax.axhline(2.0, color="#64748b", linestyle="--", linewidth=1.2, label="Target Risk Budget (α = 2%)")
    ax.set_xlabel("Auto-Accepted Coverage (%)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Silent Error Rate among Accepted (%)", fontsize=11, fontweight="bold")
    ax.set_title(f"{title_prefix}: Risk–Coverage Curve (Lower = Safer)", fontsize=12.5, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="upper left", fontsize=8.8, frameon=True)
    ax.set_xlim(0, 102)
    ax.set_ylim(0, max(25.0, ax.get_ylim()[1]))
    p1 = out / "risk_coverage_curve.png"
    fig.tight_layout()
    fig.savefig(p1)
    plt.close(fig)
    saved.append(p1)

    # 2. 5-Stage Ablation: Silent Error Rate vs. Selective Accuracy & Answerable Coverage
    fig, ax1 = plt.subplots(figsize=(8.2, 4.8), dpi=180)
    x = np.arange(len(modes))
    width = 0.28
    sers = [ablation_results[m]["silent_error_rate"] * 100.0 for m in modes]
    covs = [ablation_results[m]["answerable_coverage"] * 100.0 for m in modes]
    revs = [ablation_results[m]["human_review_share"] * 100.0 for m in modes]

    b1 = ax1.bar(x - width, sers, width, label="Silent Error Rate (%) ↓", color="#dc2626")
    b2 = ax1.bar(x, covs, width, label="Answerable Coverage (%) ↑", color="#059669")
    b3 = ax1.bar(x + width, revs, width, label="Human Review Share (%)", color="#3b82f6")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.2,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels([_MODE_LABELS[m].replace(": ", "\n") for m in modes], fontsize=8.8)
    ax1.set_ylabel("Percentage (%)", fontsize=11, fontweight="bold")
    ax1.set_ylim(0, 122)
    ax1.set_title(f"{title_prefix}: 5-Stage Ablation Study (Silent Errors vs. Coverage)", fontsize=12.5, fontweight="bold")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax1.legend(loc="upper center", ncol=3, fontsize=8.8, frameon=True)
    p2 = out / "ablation_comparison.png"
    fig.tight_layout()
    fig.savefig(p2)
    plt.close(fig)
    saved.append(p2)

    # 3. Stress-Category Silent Error Comparison: Raw Patram (M0) vs Full SatyaPatra (M4)
    if "M0_baseline" in ablation_results and "M4_full_satyapatra" in ablation_results:
        m0_cats = ablation_results["M0_baseline"].get("per_category", {})
        m4_cats = ablation_results["M4_full_satyapatra"].get("per_category", {})
        cats = sorted(set(m0_cats.keys()) & set(m4_cats.keys()))
        if cats:
            fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=180)
            xc = np.arange(len(cats))
            w = 0.36
            m0_v = [m0_cats[c]["silent_error_rate"] * 100.0 for c in cats]
            m4_v = [m4_cats[c]["silent_error_rate"] * 100.0 for c in cats]
            r1 = ax.bar(xc - w / 2, m0_v, w, label="M0: Raw Patram 1.5", color="#ef4444")
            r2 = ax.bar(xc + w / 2, m4_v, w, label="M4: Full SatyaPatra", color="#10b981")
            for bars in (r1, r2):
                for bar in bars:
                    h = bar.get_height()
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        h + 0.8,
                        f"{h:.1f}%",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                        fontweight="bold",
                    )
            ax.set_xticks(xc)
            ax.set_xticklabels([c.replace("_", "\n") for c in cats], fontsize=8.5)
            ax.set_ylabel("Silent Error Rate (%)", fontsize=11, fontweight="bold")
            ax.set_title(
                f"{title_prefix}: Silent Error Rate by Stress Category (M0 Baseline vs. M4 Full)",
                fontsize=12,
                fontweight="bold",
            )
            ax.grid(True, axis="y", linestyle=":", alpha=0.45)
            ax.legend(fontsize=9.5)
            p3 = out / "category_silent_errors.png"
            fig.tight_layout()
            fig.savefig(p3)
            plt.close(fig)
            saved.append(p3)

    return saved
