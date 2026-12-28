# SatyaPatra

Empirical, evidence-aware verification and abstention layer for **BharatGen Patram 1.5 (`bharatgenai/Patram1.5-7B`)** built for Track 3 (*Zero Silent Errors*) of the Patram Innovision Hackathon 2026.

SatyaPatra keeps Patram 1.5 as the sole document reader and wraps it in a multi-signal verification pipeline returning every extracted field with one of three routing decisions and one of five visual-evidence states:
- `AUTO_ACCEPT` — directly visible evidence, passed deterministic checks, risk score $\le \hat{\tau}$
- `ESCALATE_REVIEW` — invariant violation, low visual certainty, arithmetic-only/inferred value without direct visual support, prompt injection, view disagreement, or insufficient calibration data flagged for human review
- `ABSTAIN_UNANSWERABLE` — physically missing or unreadable field; explicitly withheld rather than guessed

## Pipeline Overview

```text
Document Image
  -> Layer 0: Image Quality Gate & Auto-Remediation (blur, skew, lighting, deskew, CLAHE;
              plus local region occlusion/smudge/ink-blot screening)
  -> Layer 1: Patram 1.5 OCR 3.0 Extraction + Per-Field OLMo-3 Token Log-Probs & Entropy
  -> Layer 2: Deterministic Financial, Indian GST (Mod-36 GSTIN, CGST/SGST/IGST,
              Indian Lakhs/Crores words <=10 paise) & Indirect Prompt-Injection Invariants
  -> Layer 2.5: Evidence-Aware Visual Grounding Gate (5-state VisualEvidenceStatus:
                DIRECT_VISIBLE, PARTIAL_VISIBLE, UNREADABLE, INFERRED_FROM_OTHER_FIELDS,
                ARITHMETIC_ONLY_UNVERIFIED — math closure never discounts risk without visual proof)
  -> Layer 3: Selective OCR 3.0 Crop Re-Read (triggered only on flagged fields; bare-scalar
              & CORD-IDR parser; invariant-verified self-correction only)
  -> Layer 4: Empirical Bonferroni Clopper-Pearson Grid Threshold Selection
              (fixed 6-point grid; fail-closed on insufficient/unattainable calibration)
```

## Live `bharatgenai/Patram1.5-7B` Empirical Results

All evaluations replay the **same 260 logged live `bharatgenai/Patram1.5-7B` inference traces** (`float16`, Kaggle `2× Tesla T4`, 31.3 GB VRAM, saved in `results/patram15_traces.jsonl`, target screening $\alpha = 2\%$).
- **No ground-truth leakage:** `assert_split_disjoint` verifies 4-way calibration/test separation (`doc_id`, `image_path`, source index, SHA-256 bytes), and `_inference_safe_context_meta` strips all ground-truth, trap, and unanswerable labels before inference.
- **No formal real-world SER guarantee claimed (`has_formal_guarantee = False`):** All reported Silent Error Rates below are **observed empirical results** on small benchmarks (21 synthetic GST test invoices; 18 real CORD v2 test receipts). Because fields within a document are correlated and the calibration split was reused across `M2–M5` ablations, **we do not claim a formal 2% real-world SER guarantee** (see *Statistical Bounds & Limitations* below).
- **Historical baselines untouched:** Original `M0–M4` artifacts in `results/gst_live/` and `results/cord24_live/` are preserved verbatim alongside the new `M4_improved_reread` and `M5_evidence_aware` evaluations in `results/phase3_evidence_eval/`.

### 1. Historical `M0–M4` Live Baselines (Preserved Verbatim — Legacy Heuristic)

#### `SatyaPatra-GST-Live` (22 calib / 21 held-out synthetic Indian GST invoices = 231 test fields; `results/gst_live/`)
| Stage | Observed SER ↓ | Selective Acc ↑ | Answerable Coverage ↑ | Human Review Share | Abstain F1 ↑ | Trap Catch ↑ | Inj Defense ↑ | AURC ↓ | Calls/Doc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M0_baseline` | **9.09%** | 90.91% | 100.0% | 0.0% | 0.0% | 0.0% | 66.7% | 0.0729 | 1.00 |
| `M1_native_abstention` | **5.88%** | 94.12% | 100.0% | 0.0% | 90.9% | 0.0% | 66.7% | 0.0488 | 1.00 |
| `M2_token_logprob` | **3.76%** | 96.24% | 96.8% | 3.5% | 90.9% | 33.3% | 66.7% | 0.0276 | 1.00 |
| `M3_invariants` | **0.00%** | 100.00% | 92.1% | 9.5% | 90.9% | 100.0% | 100.0% | 0.0038 | 1.00 |
| `M4_full_satyapatra` (legacy) | **0.00%** | 100.00% | 91.2% | 10.4% | 90.9% | 100.0% | 100.0% | 0.0038 | 2.19 |

#### `CORD-v2-Track3-Live` (`naver-clova-ix/cord-v2` official test split: 6 calib / 18 test receipts = 54 field slots; `results/cord24_live/`)
| Stage | Observed SER ↓ | Selective Acc ↑ | Answerable Coverage ↑ | Human Review Share | Abstain F1 ↑ | AURC ↓ | Calls/Doc |
|---|---:|---:|---:|---:|---:|---:|---:|
| `M0_baseline` | **25.93%** | 74.07% | 100.0% | 0.0% | 0.0% | 0.2426 | 1.00 |
| `M1_native_abstention` | **29.55%** | 70.45% | 100.0% | 0.0% | 58.8% | 0.2519 | 1.00 |
| `M2_token_logprob` | **10.53%** | 89.47% | 53.3% | 46.3% | 58.8% | 0.2018 | 1.00 |
| `M3_invariants` | **20.69%** | 79.31% | 70.0% | 27.8% | 58.8% | 0.1718 | 1.00 |
| `M4_full_satyapatra` (legacy) | **22.58%** | 77.42% | 70.0% | 24.1% | 58.8% | 0.1718 | 1.67 |

---

### 2. Upgraded Comparison (`M3` vs. Legacy `M4` vs. `M4_improved_reread` vs. `M5_evidence_aware`)

#### A. Field-Level Empirical Results — `SatyaPatra-GST-Live` (21 synthetic test docs = 231 fields; Bonferroni CP Grid Screening $\alpha=2\%, \delta=0.10, G=6$; `results/phase3_evidence_eval/gst_cp/`)
| Stage | Calib Status | $\hat{\tau}$ | Observed SER (`k/n`) ↓ | Test 1-Sided 95% CP UCB | Test 2-Sided 95% Wilson CI | Answerable Cov ↑ | HumRev ↓ | Abstain F1 ↑ | AURC ↓ | Calls | Verified Corr |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `M2_token_logprob` | `TARGET_UNATTAINABLE` | -1.00 | **0.00%** (`0/0`) | 100.0% | `[0.00, 100.0]%` | 0.0% | 95.7% | 90.9% | 0.0276 | 1.00 | 0 |
| `M3_invariants` | `CALIBRATED` *(empirical)* | 0.45 | **0.00%** (`0/197`) | 1.51% | `[0.00, 1.91]%` | 91.2% | 10.4% | 90.9% | 0.0038 | **1.00** | 0 |
| `M4_full_satyapatra` (legacy) | `CALIBRATED` *(empirical)* | 0.65 | **0.00%** (`0/197`) | 1.51% | `[0.00, 1.91]%` | 91.2% | 10.4% | 90.9% | 0.0038 | 2.19 | 0 |
| `M4_improved_reread` | `CALIBRATED` *(empirical)* | 0.65 | **0.00%** (`0/203`) | 1.46% | `[0.00, 1.86]%` | **94.0%** | **6.9%** | **100.0%** | **0.0016** | 2.19 | **4** (+2 abs) |
| **`M5_evidence_aware`** | `CALIBRATED` *(empirical)* | 0.65 | **0.00%** (`0/200`) | **1.49%** | `[0.00, 1.88]%` | **92.6%** | **8.2%** | **100.0%** | **0.0016** | 2.19 | **4** (+2 abs) |

#### B. Field-Level Empirical Results — Public `CORD-v2-Track3-Live` (6 calib docs = 14 fields; 18 test receipts = 54 fields; `results/phase3_evidence_eval/cord_cp/` & `cord_leg/`)
| Threshold Regime | Stage | Calib Status | $\hat{\tau}$ | Observed SER (`k/n`) ↓ | Test 1-Sided 95% CP UCB | Test 2-Sided 95% Wilson CI | Answerable Cov ↑ | HumRev | Abstain F1 ↑ | AURC ↓ | Calls |
|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| **Bonferroni CP Grid** ($\alpha=2\%, \delta=0.10$) | `M3` / `M4` / `M4+` | **`INSUFFICIENT_DATA`** | -1.00 | **0.00%** (`0/0`) | 100.0% | `[0.00, 100.0]%` | 0.0% | 81.5% | 58.8% | 0.1718 | 1.00–1.67 |
| **Bonferroni CP Grid** ($\alpha=2\%, \delta=0.10$) | **`M5_evidence_aware`** | **`INSUFFICIENT_DATA`** | -1.00 | **0.00%** (`0/0`) | 100.0% | `[0.00, 100.0]%` | 0.0% | 81.5% | 58.8% | **0.1342** | 1.67 |
| *Legacy heuristic (isolating M5 gate)* | `M3_invariants` | `HEURISTIC_UNVERIFIED` | 0.37 | 20.69% (`6/29`) | 36.80% | `[9.85, 38.39]%` | 70.0% | 27.8% | 58.8% | 0.1718 | 1.00 |
| *Legacy heuristic (isolating M5 gate)* | `M4_full_satyapatra` | `HEURISTIC_UNVERIFIED` | 0.65 | 22.58% (`7/31`) | 38.26% | `[11.40, 39.81]%` | 70.0% | 24.1% | 58.8% | 0.1718 | 1.67 |
| *Legacy heuristic (isolating M5 gate)* | `M4_improved_reread` | `HEURISTIC_UNVERIFIED` | 0.37 | 20.69% (`6/29`) | 36.80% | `[9.85, 38.39]%` | 70.0% | 27.8% | 58.8% | 0.1718 | 1.67 |
| *Legacy heuristic (isolating M5 gate)* | **`M5_evidence_aware`** | `HEURISTIC_UNVERIFIED` | 0.08 | **0.00%** (`0/9`) | **28.31%** | `[0.00, 29.91]%` | **30.0%** | **64.8%** | 58.8% | **0.1342** | 1.67 |

#### C. Document-Level Empirical Results (Kept Strictly Separate from Field-Level Counts)
A document routes to `ESCALATE_REVIEW` if *any* field is escalated (including all planted source-error traps and prompt-injection traps).

| Benchmark & Mode | Total Test Docs | Fully Auto-Accepted Docs | Escalated Docs | Abstained Docs | Docs with Any Silent Error | 1-Sided 95% CP UCB (Among Auto-Accepted Docs) | 1-Sided 95% CP UCB (Across All Test Docs) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `SatyaPatra-GST-Live` — **`M5_evidence_aware`** (CP Grid) | 21 | **8** (`38.1%`) | 11 (`52.4%`) | 2 (`9.5%`) | **0** | **31.23%** (`0/8`) | **13.29%** (`0/21`) |
| `CORD-v2-Track3-Live` — **`M5_evidence_aware`** (CP Grid) | 18 | **0** (`0.0%`, fail-closed) | 17 (`94.4%`) | 1 (`5.6%`) | **0** | 100.0% (`0/0`) | 15.33% (`0/18`) |
| `CORD-v2-Track3-Live` — **`M5_evidence_aware`** (Legacy) | 18 | **1** (`5.6%`) | 16 (`88.9%`) | 1 (`5.6%`) | **0** | **95.00%** (`0/1`) | **15.33%** (`0/18`) |

### Live Result Plots (`bharatgenai/Patram1.5-7B`)

![SatyaPatra GST Risk-Coverage Curve](results/gst_live/plots/risk_coverage_curve.png)

![SatyaPatra GST 5-Stage Ablation](results/gst_live/plots/ablation_comparison.png)

![SatyaPatra GST Per-Category Silent Errors](results/gst_live/plots/category_silent_errors.png)

## Exact Statistical Bounds & Why No Formal 2% Real-World Guarantee Is Claimed

1. **Exact Numerator/Denominator Breakdown for `0` Errors in `218` Calibration Fields (`GST M5`):**
   - On the 22-invoice GST calibration split (`230` non-abstained fields), `M5_evidence_aware` at $\hat{\tau} = 0.65$ accepted **`m = 218` fields with `k = 0` errors**:
     - Single-threshold one-sided 90% Clopper-Pearson UCB ($\delta = 0.10$): $1 - 0.10^{1/218} = \mathbf{1.05\%}$.
     - Single-threshold one-sided 95% Clopper-Pearson UCB ($\delta = 0.05$): $1 - 0.05^{1/218} = \mathbf{1.36\%}$.
     - Two-sided 95% Clopper-Pearson upper bound ($\alpha/2 = 0.025$): $1 - 0.025^{1/218} = \mathbf{1.68\%}$.
     - Bonferroni 6-grid one-sided 90% Clopper-Pearson UCB ($\delta / G = 0.10 / 6$): $1 - (0.10/6)^{1/218} = \mathbf{1.86\%}$ (`calibration_ucb_ser`).
   - By contrast, **`1.88%`** is the **held-out test** two-sided 95% Wilson score upper bound on **`0 / 200` auto-accepted test fields** (`M5_evidence_aware`; exact one-sided 95% Clopper-Pearson on `0/200` is `1.49%`, two-sided 95% Clopper-Pearson is `1.83%`).
2. **Why Field-Level Bounds Do Not Give a Formal Guarantee (`has_formal_guarantee = False`):**
   - **Within-document correlation:** Those `218` calibration fields come from only **`22` calibration documents**. At the independent document level (`0 / 22` error docs), the single-threshold 90% Clopper-Pearson UCB is **`9.94%`** (95% UCB: **`12.73%`**) and the 6-grid Bonferroni UCB is **`16.98%`** — far above `2%`.
   - **Calibration reuse:** The 22-document calibration split was evaluated across multiple pipeline variants (`M2–M5`) and inspected during Phase 3 rule design, which invalidates post-selection split-conformal guarantees.
   - **CORD `INSUFFICIENT_DATA`:** CORD's 6 calibration receipts contain only `n = 14` eligible fields (below $m_{\min} = 203$ for $\alpha = 0.02, \delta = 0.10, G = 6$), so `clopper_pearson_ucb` fails closed (`tau = -1.00`).
3. **Proposed 1,047-Document Independent Evaluation (Not Yet Executed):**
   - In [docs/INDEPENDENT_EVALUATION_PROTOCOL.md](docs/INDEPENDENT_EVALUATION_PROTOCOL.md), we audit public dataset licences and specify a strictly **CC-BY-4.0**, single-use calibration/test protocol across **FATURA** (50 independent invoice templates: 250 calib / 250 unseen-template test), full **CORD v2** (100 val / 100 test), and **SROIE** (100 train / 247 test). **This 1,047-document evaluation has not yet been executed on live GPU.**

## Key Findings & Honest Limitations

- **Why Legacy M4 Underperformed M3 (`M4_improved_reread`):** `89 / 107 (83.2%)` live single-field reread responses in `results/patram15_traces.jsonl` were bare JSON scalars (`"21ABCFK1290E1ZW"`, `0`, `"NOT_PRESENT"`) dropped by dict-only JSON parsing. Parsing bare scalars + requiring deterministic Mod-36 invariant improvement recovered **4 real held-out GSTIN errors** (`gst_bilingual_hi_en_06`, `gst_bilingual_hi_en_07`, `gst_clean_en_05`, `gst_source_error_trap_03`) and **2 missing-field GSTIN abstentions** (`gst_missing_fields_07`) with **0 false changes**, while on CORD receipts fixed lower-65% crops yielded **0 recoveries** (`+0.67` calls/doc, `+10.1s`).
- **Evidence-Aware Financial Verification (`M5_evidence_aware`):** Blocks arithmetic risk discounts unless visual evidence is `DIRECT_VISIBLE` and escalates algebraically derivable values with $>1$-bit token uncertainty (`min_tok_p < 0.75` and `entropy > 0.72` nats) or local physical smudge/ink-blot occlusion. On CORD, this cut AURC from `0.1718 → 0.1342` and eliminated all `7` legacy-mode silent errors (`0.00%` observed SER at `30.0%` coverage and `64.8%` human review), while keeping GST at `0.00%` observed SER and `92.6%` coverage.
- **Synthetic Scope & Latency:** GST results come from 21 synthetic invoices generated by one template; unbatched dual-T4 FP16 latency is ~84–102s/doc (requiring `vllm serve` for low-latency production use).

## Setup & Reproduction

```bash
# Core dependencies (CPU replay, tests, Streamlit UI)
pip install -r requirements.txt
pip install --no-build-isolation --no-deps -e .

# GPU dependencies for live Patram 1.5 inference (Kaggle 2xT4 / Colab T4 / 20GB+ GPU)
pip install -r requirements-gpu.txt
export HF_TOKEN="hf_..."
```

```bash
# 1. Run complete automated test suite (39 tests)
pytest -v

# 2. Offline deterministic CPU replay of all stages (M0-M5) with Bonferroni Clopper-Pearson screening
python run_eval.py --mode replay --dataset both --include-v2 --output-dir results/v2_replay

# 3. Offline deterministic CPU replay of historical M0-M4 baselines (legacy heuristic)
python run_eval.py --mode replay --dataset both --calibration-method legacy_heuristic --output-dir results/legacy_check

# 4. Verify an unseen document via CLI (defaults to M5_evidence_aware)
python verify_doc.py --image path/to/invoice.png --mode live --calibration results/phase3_evidence_eval/gst_cp/conformal_calibration.json

# 5. Launch interactive Streamlit auditor (generate local gitignored PNGs once via step 2 or 3 first)
streamlit run app.py
```

## Repository Layout

- `satyapatra/quality_gate.py` — Layer 0 scan quality scoring, deskew/CLAHE remediation, semantic crops, local occlusion screening
- `satyapatra/patram_client.py` — Patram 1.5 HF, vLLM, Replay & Dry-Run backends with OLMo-3 token logprob span alignment
- `satyapatra/invariants.py` & `satyapatra/gst_utils.py` — Indian GST math, Mod-36 GSTIN, Lakhs/Crores words, prompt-injection checks
- `satyapatra/evidence.py` — 5-state visual-evidence classifier separating visual proof from algebraic inference
- `satyapatra/selective_verifier.py` — Selective OCR 3.0 crop re-read with bare-scalar & CORD-IDR recovery
- `satyapatra/conformal.py` — Risk scoring and empirical Bonferroni Clopper-Pearson grid threshold selection (fail-closed)
- `satyapatra/pipeline.py` — Unified orchestrator (`M0–M4` historical baselines + `M4_improved_reread` + `M5_evidence_aware`)
- `satyapatra/eval/` — Field-level & document-level metrics, Clopper-Pearson/Wilson bounds, 4-way split & inference leakage guards
- `docs/INDEPENDENT_EVALUATION_PROTOCOL.md` — Audited public dataset licences and proposed 1,047-document evaluation protocol
- `REPORT.md`, `DEMO_SCRIPT.md`, `SatyaPatra_Track3_Report.pdf` — Technical report, demo script, and 2-page submission PDF
